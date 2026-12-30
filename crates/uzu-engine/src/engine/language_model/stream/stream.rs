use std::{
    iter::{once, repeat_n},
    mem,
    range::Range,
    sync::Arc,
};

use futures::executor::block_on;
use shoji::{traits::backend::chat_token::TokenStreamMetrics, types::session::vision::VisionImage};

use crate::{
    backends::common::{
        Backend, Buffer, BufferRef, CommandBuffer, CommandBufferEncoding, CommandBufferExecutable, Context, CpuBuffer,
        DeviceCapabilities, GlobalBufferCpuGpu, GpuBuffer,
        capture_matcher::{CAPTURE_MATCHER, CaptureMatcherSpan},
        gpu_types::trie::TrieNode as TrieNodeGpu,
        kernel::ContextRingUpdateKernel,
    },
    data_type::DataType,
    encodable_block::{
        batch_topology::BatchTopology,
        decoder::{DecoderEncodeOutput, DecoderError, DecoderPass},
        mixer::attention::ATTENTION_SUFFIX_CAPACITY,
        sampling::SamplingMethod,
        vision::model::VisionEncodeError,
    },
    engine::language_model::{
        LanguageModel,
        grammar::Grammar,
        state::LanguageModelState,
        stream::{LanguageModelInput, LanguageModelStreamError, LanguageModelStreamOptions},
    },
    speculators::{
        dflash_tfm::{DFlashTfmTreeConstructionMethod, ROUTE_WINDOW, SelectorFeedback, TreeDraft, guarded_context},
        dspine2::DSpine2,
    },
    trie,
    utils::{
        size_for_shape::size_for_shape,
        timestamps::{CpuSpan, TimestampSender, record, wait},
    },
};

#[path = "continuation.rs"]
mod continuation;

pub struct LanguageModelStream<'a, B: Backend> {
    submitter: StreamEnqueuer<'a, B>,
    job: Option<GenerationJob<B>>,
    emitting: Option<(ResolvedJob<B>, usize)>,
}

struct StreamEnqueuer<'a, B: Backend> {
    model: &'a LanguageModel<B>,
    model_state: &'a mut LanguageModelState<B>,
    options: LanguageModelStreamOptions,
    allocation_pool: Arc<B::AllocationPool>,
    context_ring: Option<B::GlobalGpuBuffer>,
    metrics: TokenStreamMetrics,
    propose_trie: bool,
    recent_yield: f32,
    use_spine: bool,
    burst: Option<Burst>,
    terminal: bool,
    next_route_check: usize,
    guard_draft: bool,
    long_route: Option<LongRoute>,
    edit_lookup: Option<EditLookup>,
    continuation: Option<continuation::Continuation>,
}

enum GenerationJob<B: Backend> {
    Pending {
        output_norm: Option<B::ScratchBuffer>,
        output_tokens: B::GlobalGpuBuffer,
        batch_dim: BatchTopology<B>,
        input_token_ids: Option<B::GlobalGpuBuffer>,
        trie_cpu: Option<(Vec<TrieNodeGpu>, Vec<u32>)>,
        // Global buffers are not command-buffer scratch. Hold the draft and
        // sampling seeds until the last dependent dispatch has completed.
        tree_draft: Option<TreeDraft<B>>,
        trie_seeds: Option<B::GlobalGpuBuffer>,
        selector_feedback: Option<SelectorFeedback<B>>,
        hidden_features: Box<[B::ScratchBuffer]>,
        capture_span: Option<CaptureMatcherSpan>,
        pendings: Box<[<<B as Backend>::CommandBuffer as CommandBuffer>::Pending]>,
    },
    Resolved(ResolvedJob<B>),
    Invalid,
}

struct ResolvedJob<B: Backend> {
    output_tokens: Box<[u64]>,
    output_norm_buffer: Option<B::ScratchBuffer>,
    output_tokens_buffer: B::GlobalGpuBuffer,
    batch_dim: BatchTopology<B>,
    hidden_features: Box<[B::ScratchBuffer]>,
    accepted_indices_and_input_tokens: Option<(Box<[u32]>, Box<[u64]>)>,
    capture_span: Option<CaptureMatcherSpan>,
}

impl<B: Backend> GenerationJob<B> {
    fn batch_dim(&self) -> &BatchTopology<B> {
        match self {
            Self::Pending {
                batch_dim,
                ..
            } => batch_dim,
            Self::Resolved(resolved) => &resolved.batch_dim,
            Self::Invalid => unreachable!(),
        }
    }

    fn output_tokens_buffer(&self) -> &B::GlobalGpuBuffer {
        match self {
            Self::Pending {
                output_tokens,
                ..
            } => output_tokens,
            Self::Resolved(resolved) => &resolved.output_tokens_buffer,
            Self::Invalid => unreachable!(),
        }
    }

    fn output_norm_buffer(&self) -> Option<&B::ScratchBuffer> {
        match self {
            Self::Pending {
                output_norm,
                ..
            } => output_norm.as_ref(),
            Self::Resolved(resolved) => resolved.output_norm_buffer.as_ref(),
            Self::Invalid => unreachable!(),
        }
    }

    async fn resolve(
        &mut self,
        context: &B::Context,
        grammar: Option<&mut Grammar>,
        timestamps: Option<&TimestampSender>,
    ) -> Result<&ResolvedJob<B>, LanguageModelStreamError<B>> {
        let owned = mem::replace(self, GenerationJob::Invalid);
        let resolved = match owned {
            GenerationJob::Pending {
                output_norm: output_norm_buffer,
                output_tokens: output_tokens_buffer,
                batch_dim,
                input_token_ids,
                trie_cpu,
                tree_draft,
                trie_seeds,
                selector_feedback,
                hidden_features,
                capture_span,
                pendings,
            } => {
                let _span = CpuSpan::start(timestamps, "resolve");
                for pending in pendings {
                    wait(pending, timestamps).await.map_err(LanguageModelStreamError::Backend)?;
                }
                drop(tree_draft);
                drop(trie_seeds);
                let gpu_tokens =
                    context.copyout::<u32>(&output_tokens_buffer).await.map_err(LanguageModelStreamError::Backend)?;

                let mut output_tokens = gpu_tokens.iter().map(|&t| t as u64).collect::<Box<[_]>>();

                let accepted_indices_and_input_tokens = if batch_dim.full_accept() {
                    if let Some(grammar) = grammar {
                        for &token_id in &output_tokens {
                            grammar.accept_token(token_id)?
                        }
                    }
                    None
                } else {
                    let (trie_nodes, input_tokens) = match trie_cpu {
                        Some(copied) => copied,
                        None => {
                            let input_token_ids = input_token_ids.as_ref().expect("trie batch carries token ids");
                            copyout_trie(context, &batch_dim, input_token_ids).await?
                        },
                    };

                    let (accepted_token_indicies, accepted_input_token_ids, accepted_output_token_ids) =
                        trie::accept(&trie_nodes, &output_tokens, &input_tokens, grammar)?;
                    if let Some(feedback) = &selector_feedback {
                        feedback
                            .observe(context, &trie_nodes, &accepted_token_indicies)
                            .await
                            .map_err(LanguageModelStreamError::Backend)?;
                    }

                    output_tokens = accepted_output_token_ids;
                    Some((accepted_token_indicies, accepted_input_token_ids))
                };

                ResolvedJob {
                    output_tokens,
                    output_norm_buffer,
                    output_tokens_buffer,
                    batch_dim,
                    hidden_features,
                    accepted_indices_and_input_tokens,
                    capture_span,
                }
            },
            GenerationJob::Resolved(resolved) => resolved,
            GenerationJob::Invalid => unreachable!(),
        };

        *self = GenerationJob::Resolved(resolved);
        let GenerationJob::Resolved(resolved) = &*self else {
            unreachable!()
        };

        Ok(resolved)
    }
}

impl<B: Backend> ResolvedJob<B> {
    /// Returns row index and id
    fn last_output_token(&self) -> (usize, u32) {
        match self.accepted_indices_and_input_tokens.as_ref() {
            Some((accepted_indices, _)) => {
                (*accepted_indices.last().unwrap() as usize, *self.output_tokens.last().unwrap() as u32)
            },
            None => (0, self.output_tokens[0] as u32),
        }
    }
}

/// Plans chunk sizes for a text segment when on-disk n-gram embeddings are present.
/// GPU prefill (~125 us/tok) is ~2.2x slower than NVMe n-gram reads (~55 us/tok at QD=64), so a
/// geometric ramp hides each subsequent chunk's SSD fetch behind the preceding chunk's GPU pass
/// while exposing only the small first chunk's read latency.
fn plan_ngram_prefill_chunks(
    total: usize,
    max_batch: usize,
) -> Vec<usize> {
    const MIN_SPLIT: usize = 512;
    const TWO_CHUNK_MAX: usize = 1600;
    const FIRST_CHUNK: usize = 256;

    if total <= MIN_SPLIT.min(max_batch) {
        return vec![total];
    }
    if total <= TWO_CHUNK_MAX.min(max_batch + max_batch * 2 / 5) {
        let second = (total * 5 / 7).min(max_batch);
        return vec![total - second, second];
    }

    let mut chunks = Vec::new();
    let mut remaining = total;
    let mut target = FIRST_CHUNK.min(max_batch);
    while remaining > 0 {
        let next_cap = (target * 11 / 5).min(max_batch);
        let take = if remaining <= target {
            remaining
        } else if remaining <= target + next_cap {
            let second = (remaining * 11 / 16).min(max_batch);
            remaining - second
        } else if remaining <= max_batch * 2 && next_cap >= max_batch {
            remaining / 2
        } else {
            target
        };
        chunks.push(take);
        remaining -= take;
        target = (take * 11 / 5).min(max_batch);
    }
    chunks
}

fn prefill_token_chunks(
    tokens: &[u64],
    max_batch: usize,
    use_ngram_ramp: bool,
) -> Vec<&[u64]> {
    if tokens.is_empty() {
        return Vec::new();
    }
    if !use_ngram_ramp {
        return tokens.rchunks(max_batch).rev().collect();
    }
    let mut offset = 0;
    plan_ngram_prefill_chunks(tokens.len(), max_batch)
        .into_iter()
        .map(|size| {
            let chunk = &tokens[offset..offset + size];
            offset += size;
            chunk
        })
        .collect()
}

impl<'a, B: Backend> StreamEnqueuer<'a, B> {
    fn new(
        model: &'a LanguageModel<B>,
        model_state: &'a mut LanguageModelState<B>,
        options: LanguageModelStreamOptions,
    ) -> Result<Self, LanguageModelStreamError<B>> {
        let allocation_pool = model.engine.context.create_allocation_pool();

        let context_ring = if let Some(suffix_repetition_length) = options.sampling_method.suffix_repetition_length() {
            let mut context_ring = model
                .engine
                .context
                .create_buffer_cpu_gpu(size_for_shape(&[2 + suffix_repetition_length], DataType::U32))
                .map_err(LanguageModelStreamError::Backend)?;

            let state_tokens_range = Range::from(
                model_state.tokens.len().saturating_sub(suffix_repetition_length as usize)..model_state.tokens.len(),
            );

            context_ring.copyin(
                &once(0) // offset
                    .chain(once(state_tokens_range.iter().len() as u64)) // length
                    .chain(model_state.tokens[state_tokens_range].iter().copied()) // tokens
                    .chain(repeat_n(0, suffix_repetition_length as usize - state_tokens_range.iter().len())) // pad if not full
                    .map(|x| x as u32)
                    .collect::<Box<[_]>>(),
            );

            Some(context_ring.handoff().map_err(LanguageModelStreamError::Backend)?)
        } else {
            None
        };

        let metrics = TokenStreamMetrics::default();

        Ok(StreamEnqueuer {
            model,
            model_state,
            options,
            allocation_pool,
            context_ring,
            metrics,
            propose_trie: true,
            recent_yield: 4.0,
            use_spine: model.spine.is_some(),
            burst: (std::env::var("UZU_ELASTIC_WEAVER").as_deref() == Ok("1")
                && model.terminal.is_some()
                && model.draft(true).is_some_and(|w| w.supports_long_weaver()))
            .then(|| Burst {
                quick: std::env::var("UZU_QUICK_BURST").as_deref() == Ok("1"),
                ..Burst::default()
            }),
            terminal: false,
            next_route_check: 0,
            guard_draft: false,
            long_route: None,
            edit_lookup: (std::env::var("UZU_EDIT_LOOKUP").as_deref() == Ok("1")).then(EditLookup::default),
            continuation: (std::env::var("UZU_EDIT_LOOKUP").as_deref() == Ok("adaptive"))
                .then(continuation::Continuation::default),
        })
    }

    fn start_recording(
        &self,
        name: &str,
    ) -> Result<<B::CommandBuffer as CommandBuffer>::Encoding, LanguageModelStreamError<B>> {
        let command_buffer = self
            .model
            .engine
            .context
            .create_command_buffer(Some(name), Some(self.allocation_pool.clone()))
            .map_err(LanguageModelStreamError::Backend)?;
        Ok(record(command_buffer, self.options.timestamps.as_ref()))
    }

    async fn resolve_take(
        &mut self,
        mut job: GenerationJob<B>,
    ) -> Result<ResolvedJob<B>, LanguageModelStreamError<B>> {
        job.resolve(&self.model.engine.context, self.options.grammar.as_mut(), self.options.timestamps.as_ref())
            .await?;
        let GenerationJob::Resolved(resolved) = job else {
            unreachable!()
        };

        Ok(resolved)
    }

    pub fn prefill(
        &mut self,
        input: &[LanguageModelInput<'_>],
    ) -> Result<GenerationJob<B>, LanguageModelStreamError<B>> {
        let _capture_span = CAPTURE_MATCHER.capture::<B>(&self.model.engine.context, "prefill")?;
        let _span = CpuSpan::start(self.options.timestamps.as_ref(), "prefill");

        // NOTE: this is required for attention correctness (hardcoded suffix
        // capacity). This is really bad design, attention should be rewritten to
        // allow on-demand suffix length
        let batch_size = ATTENTION_SUFFIX_CAPACITY as usize;
        let use_ngram_ramp = self.model.decoder.has_ngram_embeddings();

        let mut total_input_length = 0;
        let mut max_batch_length = 0;
        let mut number_of_batches = 0;
        for &part in input {
            match part {
                LanguageModelInput::Tokens(tokens) => {
                    total_input_length += tokens.len();
                    for chunk in prefill_token_chunks(tokens, batch_size, use_ngram_ramp) {
                        max_batch_length = max_batch_length.max(chunk.len());
                        number_of_batches += 1;
                    }
                },
                LanguageModelInput::Image {
                    image,
                    ..
                } => {
                    let vision = self.model.vision_model.as_ref().ok_or(VisionEncodeError::<B>::NoVisionEncoder)?;
                    let part_length = vision.image_token_count(image).map_err(VisionEncodeError::<B>::from)?;
                    total_input_length += part_length;
                    max_batch_length = max_batch_length.max(part_length.min(batch_size));
                    number_of_batches += part_length.div_ceil(batch_size);
                },
            }
        }

        if total_input_length == 0 {
            return Err(LanguageModelStreamError::NoSeedToken);
        }

        let mut command_buffer = self.start_recording("prefill")?;
        self.model_state.restore_prefix(&mut command_buffer);

        if self.model_state.max_context_length.is_some_and(|limit| {
            self.model_state.transformer_state.context_length() as usize + total_input_length > limit as usize
        }) {
            return Err(LanguageModelStreamError::ContextOverflow);
        }

        let mut prefill_parts = input.iter().copied().filter(|part| !matches!(part, LanguageModelInput::Tokens([])));
        let Some(LanguageModelInput::Tokens(last_tokens)) = prefill_parts.next_back() else {
            return Err(VisionEncodeError::<B>::ImageAtEnd.into());
        };

        if self.model.spine.is_some()
            && let Some(s) = self.model_state.speculator_state.as_mut()
        {
            s.enable_idle_batching();
            // QSA starts its sparse window at 2K. Below it the compact
            // drafter is cheaper on ordinary chat and short reasoning.
            self.use_spine = self.model_state.transformer_state.context_length() as usize + total_input_length >= 2048;
            // A session starting beyond the compact window can never rewind
            // below its first prefix. Avoid building a cache it won't consult.
            if self.use_spine && self.model_state.transformer_state.context_length() == 0 {
                self.model_state.speculator_state = None;
            }
        }
        if self.model.terminal.is_some() || (self.model.spine.is_some() && !self.use_spine) {
            // Look at the latest turn, not a stale command schema at the start of a long chat.
            let tail = &last_tokens[last_tokens.len().saturating_sub(ROUTE_WINDOW)..];
            let ids = tail.iter().map(|&id| id as u32).collect::<Vec<_>>();
            // Count cached tokens too. On long requests, avoid text routing on
            // a partial prompt: C22 pins Weaver; C23 starts there and measures yield.
            self.guard_draft = self.model.spine.is_none()
                && guarded_context(self.model_state.transformer_state.context_length() as usize + total_input_length);
            if self.guard_draft
                && std::env::var("UZU_LONG_HYBRID").as_deref() == Ok("1")
                && let (Some(start), Some(role), Some(end)) = (
                    self.model.tokenizer.token_to_id("<|im_start|>"),
                    self.model.tokenizer.token_to_id("assistant"),
                    self.model.tokenizer.token_to_id("<|im_end|>"),
                )
                && has_assistant_turn(
                    self.model_state.tokens.iter().chain(last_tokens.iter()).copied(),
                    u64::from(start),
                    u64::from(role),
                    u64::from(end),
                )
            {
                self.long_route = Some(LongRoute::default());
                self.model_state.speculator_state.as_mut().unwrap().enable_idle_batching();
                self.model_state.terminal_state.as_mut().unwrap().enable_idle_batching();
            }
            self.terminal = self.guard_draft
                || self.model.tokenizer.decode(&ids, false).is_ok_and(|text| structured_commands(&text));
            if self.model.spine.is_some() && self.terminal {
                self.use_spine = true;
            }
            self.next_route_check = self.model_state.tokens.len() + total_input_length + 48;
            trace_route(self.terminal);
        }
        // Only the last nonempty text chunk supplies logits for sampling.
        let mut last_chunks = prefill_token_chunks(last_tokens, batch_size, use_ngram_ramp);
        let mut final_chunk = last_chunks.pop().expect("last_tokens is non-empty");
        let prefill_end = self.model_state.transformer_state.context_length() + total_input_length as u32;
        // Preserve an aligned prefix before the final part of a long text
        // prompt. Leave a real suffix to run even on a verbatim retry.
        let checkpoint = if prefill_end >= 4096
            && (self.model.terminal.is_some() || self.model.spine.is_some())
            && self.model_state.tokens.len() == self.model_state.transformer_state.context_length() as usize
            && matches!(input, [LanguageModelInput::Tokens(_)])
            && std::env::var("UZU_PREFIX_CHECKPOINT").as_deref() == Ok("1")
        {
            let tail = 64 + (prefill_end as usize % 64);
            if final_chunk.len() >= tail + 128 {
                let (prefix, suffix) = final_chunk.split_at(final_chunk.len() - tail);
                last_chunks.push(prefix);
                final_chunk = suffix;
                Some(prefill_end - tail as u32)
            } else {
                None
            }
        } else {
            None
        };
        let new_context_length = prefill_end - final_chunk.len() as u32;
        self.model_state
            .transformer_state
            .prepare(new_context_length, max_batch_length as u32)
            .map_err(LanguageModelStreamError::Backend)?;

        let mut pendings = Vec::with_capacity(number_of_batches);

        command_buffer.debug_point(&format!(
            "prefill at context {}, suffix {} ({} batches)",
            self.model_state.transformer_state.context_length(),
            total_input_length,
            number_of_batches
        ));

        let prefix_steps = prefill_parts
            .flat_map(|part| match part {
                LanguageModelInput::Tokens(tokens) => prefill_token_chunks(tokens, batch_size, use_ngram_ramp)
                    .into_iter()
                    .map(LanguageModelInput::Tokens)
                    .collect::<Vec<_>>(),
                image => vec![image],
            })
            .chain(last_chunks.into_iter().map(LanguageModelInput::Tokens));

        for step in prefix_steps {
            match step {
                LanguageModelInput::Tokens(chunk) => {
                    Self::prefill_tokens(
                        self.model,
                        self.model_state,
                        &self.options,
                        self.context_ring.as_mut(),
                        &self.allocation_pool,
                        chunk,
                        false,
                        // The draft's entire sliding window must be valid at
                        // the saved position, not just at the end of the turn.
                        checkpoint.unwrap_or(prefill_end),
                        &mut command_buffer,
                        &mut pendings,
                    )?;
                    if checkpoint == Some(self.model_state.transformer_state.context_length()) {
                        self.model_state.save_prefix(&mut command_buffer);
                    }
                    pendings.push(command_buffer.end_encoding().submit());
                    command_buffer = self.start_recording("prefill")?;
                },
                LanguageModelInput::Image {
                    image,
                    pad_token_id,
                } => Self::prefill_image(
                    self.model,
                    self.model_state,
                    &self.options,
                    image,
                    pad_token_id,
                    prefill_end,
                    &mut command_buffer,
                )?,
            }
        }

        if self.model.decoder.prefill_cache_skips_trailing_layers() && final_chunk.len() > 1 {
            let (prefix, last) = final_chunk.split_at(final_chunk.len() - 1);
            Self::prefill_tokens(
                self.model,
                self.model_state,
                &self.options,
                self.context_ring.as_mut(),
                &self.allocation_pool,
                prefix,
                false,
                prefill_end,
                &mut command_buffer,
                &mut pendings,
            )?;
            pendings.push(command_buffer.end_encoding().submit());
            command_buffer = self.start_recording("prefill")?;
            final_chunk = last;
        }

        let (decoder_output, token_ids) = Self::prefill_tokens(
            self.model,
            self.model_state,
            &self.options,
            self.context_ring.as_mut(),
            &self.allocation_pool,
            final_chunk,
            true,
            prefill_end,
            &mut command_buffer,
            &mut pendings,
        )?;
        let batch_dim = BatchTopology::flat(final_chunk.len() as u32);
        let logits = decoder_output.logits.unwrap();

        let seeds = if matches!(self.options.sampling_method, SamplingMethod::Stochastic { .. }) {
            Some(
                command_buffer
                    .allocate_constant_from_slice(&[self
                        .model_state
                        .prng
                        .derive(self.model_state.tokens.len() as u64 - 1)])
                    .map_err(LanguageModelStreamError::Backend)?,
            )
        } else {
            None
        };

        let banned_tokens = self.model.generation_config().banned_tokens.as_deref().unwrap_or_default();
        let bitmask = if self.options.grammar.is_some() || !banned_tokens.is_empty() {
            let mut bitmask = command_buffer
                .allocate_constant(
                    self.model.vocab_size.div_ceil(DataType::U32.size_in_bits()) * DataType::U32.size_in_bytes(),
                )
                .map_err(LanguageModelStreamError::Backend)?;

            let constrained =
                self.options.grammar.as_mut().is_some_and(|grammar| grammar.next_bitmask(bitmask.as_slice_mut()));
            if !constrained {
                bitmask.as_slice_mut().fill(u32::MAX);
            }
            ban_tokens(bitmask.as_slice_mut(), banned_tokens, self.model.vocab_size);
            (constrained || !banned_tokens.is_empty()).then_some(bitmask)
        } else {
            None
        };

        let output_norm = decoder_output.final_hidden.filter(|_| self.model.drafting());
        let sampled_row = batch_dim.size() - 1;
        let output_token = self
            .model
            .sampling
            .encode(
                &logits,
                seeds.as_ref(),
                bitmask.as_ref(),
                self.context_ring.as_ref(),
                Some(&token_ids),
                &batch_dim,
                (sampled_row..sampled_row + 1).into(),
                &self.options.sampling_method,
                &mut command_buffer,
            )
            .map_err(LanguageModelStreamError::Backend)?;

        if let Some(suffix_repetition_length) = self.options.sampling_method.suffix_repetition_length() {
            self.model.context_ring_update.encode(
                &token_ids,
                self.context_ring.as_mut().unwrap(),
                suffix_repetition_length,
                batch_dim.size(),
                &mut command_buffer,
            );
        }

        drop(seeds);
        drop(bitmask);
        drop(token_ids);

        self.metrics.num_prefill_forward_passes += 1;
        self.metrics.num_tokens_prefilled += total_input_length;
        self.metrics.num_tokens_proposed += 1;

        pendings.push(command_buffer.end_encoding().submit());

        Ok(GenerationJob::Pending {
            output_norm,
            output_tokens: output_token,
            batch_dim,
            input_token_ids: None,
            trie_cpu: None,
            tree_draft: None,
            trie_seeds: None,
            selector_feedback: None,
            hidden_features: decoder_output.hidden_features,
            capture_span: None,
            pendings: pendings.into_boxed_slice(),
        })
    }

    /// `target_accept_len`: length of the path emitted from the last verifier.
    pub async fn get_and_queue_pass(
        &mut self,
        mut last_job: GenerationJob<B>,
        target_accept_len: Option<usize>,
    ) -> Result<(ResolvedJob<B>, GenerationJob<B>), LanguageModelStreamError<B>> {
        let mut capture_span = CAPTURE_MATCHER
            .capture::<B>(&self.model.engine.context, &format!("decode:{}", self.metrics.num_decode_forward_passes))?;

        let queue_span = CpuSpan::start(self.options.timestamps.as_ref(), "queue pass");
        let round = self.metrics.num_decode_forward_passes;
        let mut command_buffer = self.start_recording(&format!("decode {round}"))?;
        let mut pendings = Vec::new();

        // Speculator pass
        let deferred_accept = target_accept_len.filter(|_| !self.use_spine);
        let context_length = self.model_state.transformer_state.context_length() + deferred_accept.unwrap_or(0) as u32;
        let mut cpu_token = None;
        let mut trie_cpu = None;
        let mut tree_draft = None;
        let remaining = self.model_state.max_context_length.map(|max| max - context_length);
        if let Some(route) = &mut self.long_route {
            self.terminal = route.observe(target_accept_len);
        }
        // Inspect only committed text, not rejected proposals or future sampling noise.
        if (self.model.terminal.is_some() || (self.model.spine.is_some() && !self.use_spine))
            && !self.guard_draft
            && self.model_state.tokens.len() >= self.next_route_check
        {
            let history = &self.model_state.tokens;
            let ids = history[history.len().saturating_sub(64)..].iter().map(|&id| id as u32).collect::<Vec<_>>();
            if let Ok(text) = self.model.tokenizer.decode(&ids, false) {
                let next = output_route(self.terminal, &text);
                if next != self.terminal {
                    self.terminal = next;
                    self.recent_yield = 4.0;
                    trace_route(next);
                }
            }
            self.next_route_check = history.len() + 48;
        }
        // A saturated seven-token forecast can temporarily hand off to
        // Weaver's 16-row tree, without letting copies pin that route.
        let long = self
            .burst
            .as_mut()
            .is_some_and(|burst| burst.observe(target_accept_len, self.terminal) && remaining.is_none_or(|n| n >= 16));
        let use_terminal = self.model.terminal.is_some() && self.terminal;
        if let Some(primary) = self.model_state.speculator_state.as_mut() {
            primary.idle = use_terminal || self.use_spine;
        }
        if let Some(secondary) = self.model_state.terminal_state.as_mut() {
            secondary.idle = !use_terminal;
        }
        let mut speculation = self
            .model
            .draft(use_terminal)
            .filter(|_| self.propose_trie && !self.use_spine)
            .and_then(|spec| spec.make_shape(remaining).map(|shape| (spec, shape)));
        let spine = self
            .model
            .spine
            .as_deref()
            .filter(|_| self.use_spine && self.propose_trie && remaining.is_none_or(|n| n >= 16));
        let capacity = if spine.is_some() {
            crate::backends::common::kernel::delta_net_tree_verify::tree_capacity::<B>()
        } else {
            speculation.as_ref().map_or(0, |(_, shape)| shape.lookup_capacity::<B>())
        };
        // Only after emission does the CPU history end at the new root. A copied span is a proposal,
        // never a prefill: the target still samples and accepts a prefix of this trie as usual.
        let chain_buffers = |tokens: &[u32]| -> Result<_, LanguageModelStreamError<B>> {
            let budget = tokens.len() as u32;
            let context = &*self.model.engine.context;
            let nodes = (0..budget)
                .map(|i| TrieNodeGpu {
                    trie_start: i,
                    trie_end: budget - 1,
                    height: i,
                    parent: i as i32 - 1,
                })
                .collect::<Vec<_>>();
            let batch = BatchTopology::trie(upload::<B>(context, &nodes)?, budget, true);
            let ids = upload::<B>(context, tokens)?;
            let seeds = if matches!(self.options.sampling_method, SamplingMethod::Stochastic { .. }) {
                let root = context_length;
                let seeds = (0..budget)
                    .map(|i| self.model_state.prng.derive(u64::from(root) + u64::from(i)))
                    .collect::<Vec<_>>();
                Some(upload::<B>(context, &seeds)?)
            } else {
                None
            };
            Ok((batch, ids, seeds, nodes))
        };
        let (mut batch_dim, mut token_ids, mut trie_seeds, selector_feedback, mut speculator_pendings) =
            if target_accept_len.is_some()
                && capacity > 0
                && let budget = lookup_width(capacity, target_accept_len, remaining)
                && budget > 0
                && remaining.is_none_or(|n| n >= budget)
                && let Some(tokens) = (match self.continuation.as_mut() {
                    Some(cursor) => cursor.propose(&self.model_state.tokens, budget as usize, self.model.vocab_size),
                    None => lookup_chain(
                        &self.model_state.tokens,
                        budget as usize,
                        self.model.vocab_size,
                        self.edit_lookup.as_mut(),
                    ),
                })
                .or_else(|| {
                    static SHARED_SPANS: std::sync::LazyLock<bool> =
                        std::sync::LazyLock::new(|| std::env::var("UZU_SHARED_SPANS").as_deref() == Ok("1"));
                    if (self.long_route.is_some() || (*SHARED_SPANS && !self.terminal)) && budget >= 8 {
                        match self.continuation.as_mut() {
                            Some(cursor) => cursor.consensus(&self.model_state.tokens, self.model.vocab_size),
                            None => consensus_chain(&self.model_state.tokens, self.model.vocab_size),
                        }
                    } else {
                        None
                    }
                })
            {
                let (batch, ids, seeds, nodes) = chain_buffers(&tokens)?;
                trie_cpu = Some((nodes, tokens));
                (batch, ids, seeds, None, None)
            } else if speculation.is_some() || spine.is_some() {
                if let Some((_, shape)) = &mut speculation {
                    if self.guard_draft
                        && let DFlashTfmTreeConstructionMethod::Weaver {
                            rounds,
                            expand_per_round,
                            ..
                        } = &mut shape.construction_method
                    {
                        *rounds = 7;
                        *expand_per_round = 4;
                    } else if self.long_route.is_some()
                        && shape.tree_budget == 8
                        && matches!(shape.construction_method, DFlashTfmTreeConstructionMethod::Selector { .. })
                    {
                        // Leave the draft readout intact and reduce only the verifier's work.
                        shape.tree_budget = 5;
                        shape.max_tree_depth = shape.max_tree_depth.min(shape.tree_budget);
                    } else if long
                        && let DFlashTfmTreeConstructionMethod::Weaver {
                            rounds,
                            expand_per_round,
                            ..
                        } = &mut shape.construction_method
                    {
                        shape.tree_budget = 16;
                        shape.max_tree_depth = 16;
                        shape.dflash_depth_override = Some(16);
                        *rounds = 15;
                        *expand_per_round = 3;
                    }
                }
                if let Some(accepted) = target_accept_len {
                    self.recent_yield += (accepted as f32 - self.recent_yield) / 16.0;
                }
                let last_batch_dim = last_job.batch_dim();

                let (target_output_norm, target_output_token) = if last_batch_dim.full_accept() {
                    let norm_buffer = last_job.output_norm_buffer().unwrap();
                    let token_buffer = last_job.output_tokens_buffer();
                    (norm_buffer.subrange(..), token_buffer.subrange(..))
                } else {
                    // TODO(perf): CPU-bubble: for `accepted_indices`, to find where the root of the
                    // speculator should be (technically this is always resolved by having to wait for
                    // what tokens where emitted, so the actual bubble is in `generate`)
                    let resolved = last_job
                        .resolve(
                            &self.model.engine.context,
                            self.options.grammar.as_mut(),
                            self.options.timestamps.as_ref(),
                        )
                        .await?;
                    let batch_dim = &resolved.batch_dim;
                    let norm_buffer = resolved.output_norm_buffer.as_ref().unwrap();
                    let token_buffer = &resolved.output_tokens_buffer;

                    let (accepted_indices, _) = resolved.accepted_indices_and_input_tokens.as_ref().unwrap();
                    cpu_token = Some(resolved.last_output_token().1);

                    let row = (*accepted_indices.last().unwrap()) as usize;
                    let norm_row_bytes = norm_buffer.size() / batch_dim.size() as usize;
                    let token_word_bytes = DataType::U32.size_in_bytes();
                    (
                        norm_buffer.subrange(row * norm_row_bytes..(row + 1) * norm_row_bytes),
                        token_buffer.subrange(row * token_word_bytes..(row + 1) * token_word_bytes),
                    )
                };

                if let Some(spine) = spine {
                    debug_assert_eq!(context_length, self.model_state.transformer_state.context_length());
                    let proposal = spine.propose(
                        &mut self.model_state.transformer_state,
                        self.model_state.spine.as_ref().unwrap(),
                        target_output_norm,
                        target_output_token,
                        self.model.decoder.embedding(),
                        &self.options.sampling_method,
                        &self.model_state.prng,
                        &mut command_buffer,
                    )?;
                    let pending = command_buffer.end_encoding().submit();
                    command_buffer = self.start_recording(&format!("decode {round} (forward pass)"))?;
                    (proposal.topology, proposal.token_ids, proposal.seeds, None, Some([Some(pending), None]))
                } else {
                    let (speculator, mut shape) = speculation.unwrap();
                    let mut draft = speculator.encode_draft(
                        if use_terminal {
                            self.model_state.terminal_state.as_mut().unwrap()
                        } else {
                            self.model_state.speculator_state.as_mut().unwrap()
                        },
                        target_output_token,
                        self.model.decoder.embedding(),
                        &shape,
                        &mut command_buffer,
                    )?;

                    let draft_pending = command_buffer.end_encoding().submit();
                    command_buffer = self.start_recording(&format!("decode {round} (tree)"))?;

                    shape.adapt_to_yield(self.recent_yield);
                    // For the compact route, a low-probability extra branch costs
                    // more in expert reads than it saves in accepted tokens.
                    if self.model.spine.is_some()
                        && let DFlashTfmTreeConstructionMethod::Selector {
                            noise_gain,
                            noise_decay,
                            noise_cap,
                            sampled_transition_gain,
                            sampled_min_path,
                            ..
                        } = &mut shape.construction_method
                        && let SamplingMethod::Stochastic {
                            temperature,
                            top_k,
                            top_p,
                            ..
                        } = self.options.sampling_method
                        && top_k.is_none_or(|k| k >= 8)
                        && top_p.is_none_or(|p| p >= 0.75)
                        && temperature.is_none_or(|t| (0.4..=1.25).contains(&t))
                    {
                        *noise_gain = 0.87;
                        *noise_decay = 0.15;
                        *noise_cap = Some(4.);
                        *sampled_transition_gain = 0.8;
                        *sampled_min_path = 0.12;
                    }
                    let proposal = speculator.propose_tree(
                        &mut draft,
                        target_output_norm,
                        target_output_token,
                        self.model.decoder.embedding(),
                        shape,
                        &self.options.sampling_method,
                        &self.model_state.prng,
                        &mut command_buffer,
                    )?;

                    tree_draft = Some(draft);
                    let trie_pending = command_buffer.end_encoding().submit();
                    command_buffer = self.start_recording(&format!("decode {round} (forward pass)"))?;

                    (
                        proposal.topology,
                        proposal.token_ids,
                        proposal.seeds,
                        proposal.feedback,
                        Some([Some(draft_pending), Some(trie_pending)]),
                    )
                }
            } else {
                let batch_dim = BatchTopology::flat(1);
                let context = command_buffer.context();
                let token_word_bytes = DataType::U32.size_in_bytes();
                let mut token_ids = context
                    .create_buffer_gpu(batch_dim.size() as usize * token_word_bytes)
                    .map_err(LanguageModelStreamError::Backend)?;

                let token_range = if last_job.batch_dim().full_accept() {
                    0..token_word_bytes
                } else {
                    // Technically a CPU-bubble, but only hit at the end of context window.
                    let resolved = last_job
                        .resolve(
                            &self.model.engine.context,
                            self.options.grammar.as_mut(),
                            self.options.timestamps.as_ref(),
                        )
                        .await?;
                    let (row, token) = resolved.last_output_token();
                    cpu_token = Some(token);
                    row * token_word_bytes..(row + 1) * token_word_bytes
                };

                command_buffer.encode_copy(last_job.output_tokens_buffer().subrange(token_range), &mut token_ids);

                (batch_dim, token_ids, None, None, None)
            };

        if let (Some(accept_len), GenerationJob::Resolved(resolved)) = (deferred_accept, &last_job) {
            let accepted_indices = &resolved.accepted_indices_and_input_tokens.as_ref().unwrap().0[..accept_len];
            self.model_state
                .transformer_state
                .encode_accept(&resolved.batch_dim, accepted_indices, &mut command_buffer)
                .map_err(LanguageModelStreamError::Backend)?;
        }

        // A fully populated path can nominate a continuation *after* its
        // neural horizon. Reuse the readback required by on-disk n-grams.
        let mut graft = false;
        let early = spine.is_some()
            && batch_dim.size() == 8
            && capacity >= 16
            && remaining.is_none_or(|n| n >= 16)
            && target_accept_len.is_some()
            && self.model.decoder.has_ngram_embeddings()
            && speculator_pendings.is_some();
        if early {
            let context = &*self.model.engine.context;
            let span = CpuSpan::start(self.options.timestamps.as_ref(), "wait for path");
            for pending in speculator_pendings.take().into_iter().flatten().flatten() {
                wait(pending, self.options.timestamps.as_ref()).await.map_err(LanguageModelStreamError::Backend)?;
            }
            drop(span);
            let (mut nodes, mut tokens) = copyout_trie(context, &batch_dim, &token_ids).await?;
            if append_continuation(&self.model_state.tokens, &nodes, &mut tokens, self.model.vocab_size) {
                (batch_dim, token_ids, trie_seeds, nodes) = chain_buffers(&tokens)?;
                graft = true;
            } else {
                let real = nodes.iter().position(|node| node.trie_start == u32::MAX).unwrap_or(nodes.len());
                // Only drop padding. Five rows trigger a smaller verifier
                // tier without changing depth seeds or any candidate edge.
                if (1..=5).contains(&real) && nodes[0].trie_end + 1 == real as u32 {
                    nodes.truncate(5);
                    tokens.truncate(5);
                    batch_dim = BatchTopology::trie(upload::<B>(context, &nodes)?, 5, false);
                    token_ids = upload::<B>(context, &tokens)?;
                }
            }
            trie_cpu = Some((nodes, tokens));
        }
        // Main (verifier) forward pass
        if *TRACE_SPINE {
            let route = if graft {
                "graft"
            } else if !early && trie_cpu.is_some() {
                "copy"
            } else if spine.is_some() {
                "spine"
            } else if use_terminal {
                "weaver"
            } else {
                "inco"
            };
            eprintln!("proto30 {round} {route} {} {context_length}", batch_dim.size());
        }
        command_buffer.debug_point(&format!(
            "decode round {} at context {} suffix {}",
            self.metrics.num_decode_forward_passes,
            context_length,
            batch_dim.size()
        ));

        self.model_state
            .transformer_state
            .prepare(context_length, batch_dim.size())
            .map_err(LanguageModelStreamError::Backend)?;

        let begin_read = |state: &mut _, nodes: &[TrieNodeGpu], tokens: &[u32], ahead| {
            // trim padding rows
            let real = nodes.iter().position(|node| node.trie_start == u32::MAX).unwrap_or(nodes.len());
            if *TRACE_SPINE {
                let depth = nodes[..real].iter().map(|node| node.height).max().unwrap_or_default();
                eprintln!("usage30 {real} {depth}");
            }
            let parents = nodes[..real].iter().map(|node| node.parent).collect::<Box<[_]>>();
            let _read_span = CpuSpan::start(self.options.timestamps.as_ref(), "start n-gram read");
            self.model.decoder.start_ngram_read(state, &tokens[..real], Some(&parents), ahead)
        };
        let mut ngram_read = None;
        if early && let Some((nodes, tokens)) = &trie_cpu {
            ngram_read = Some(begin_read(&mut self.model_state.transformer_state, nodes, tokens, None));
        }
        let encode_span = CpuSpan::start(self.options.timestamps.as_ref(), "encode layers");
        let mut pass = self.model.decoder.begin(
            &token_ids,
            &batch_dim,
            Some((0..batch_dim.size()).into()),
            &mut command_buffer,
        )?;

        // The layers before the n-gram get their own command buffer, so they run during
        // the read, but we can still *encode* the rest while we're fetching rows.
        if self.model.decoder.has_pre_ngram_steps() {
            pass = self.model.decoder.encode_pre_ngram(
                pass,
                &batch_dim,
                &mut self.model_state.transformer_state,
                &mut command_buffer,
            )?;
            pendings.push(command_buffer.end_encoding().submit());
            command_buffer = self.start_recording(&format!("decode {round} (n-gram layers)"))?;
        }
        // Recording all 40 layers before starting disk I/O can starve the GPU.
        // Record through step 7 during speculation, then 8 more steps during I/O.
        // No buffer reading n-gram rows may be submitted until they're filled.
        enum Progress<B: Backend> {
            Staged(DecoderPass<B>),
            Complete(DecoderEncodeOutput<B>),
        }
        static PIPELINE: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| std::env::var("UZU_PIPELINED_NGRAM").as_deref() == Ok("1"));
        let progress = if *PIPELINE && self.model.decoder.supports_ngram_pipeline() {
            Progress::Staged(self.model.decoder.encode_until(
                pass,
                8,
                &batch_dim,
                &mut self.model_state.transformer_state,
                &mut command_buffer,
            )?)
        } else {
            Progress::Complete(self.model.decoder.finish(
                pass,
                &batch_dim,
                &mut self.model_state.transformer_state,
                &mut command_buffer,
            )?)
        };
        drop(encode_span);

        let mut ngram_ahead = None;
        if self.model.decoder.has_ngram_embeddings()
            && let Some([Some(draft_pending), trie_pending]) = speculator_pendings.take()
        {
            let wait_span = CpuSpan::start(self.options.timestamps.as_ref(), "wait for speculator");
            wait(draft_pending, self.options.timestamps.as_ref()).await.map_err(LanguageModelStreamError::Backend)?;
            // Read the guessed nodes' rows while the tree is built.
            if let (Some(root), Some(draft)) = (cpu_token, &tree_draft)
                && let Some((tokens, parents)) = draft
                    .guess(&self.model.engine.context, root, batch_dim.size() as usize)
                    .await
                    .map_err(LanguageModelStreamError::Backend)?
            {
                ngram_ahead = Some(self.model.decoder.start_ngram_read(
                    &mut self.model_state.transformer_state,
                    &tokens,
                    Some(&parents),
                    None,
                ));
            }
            if let Some(trie_pending) = trie_pending {
                wait(trie_pending, self.options.timestamps.as_ref())
                    .await
                    .map_err(LanguageModelStreamError::Backend)?;
            }
            drop(wait_span);

            let _copyout_span = CpuSpan::start(self.options.timestamps.as_ref(), "copyout trie");
            trie_cpu = Some(copyout_trie(&*self.model.engine.context, &batch_dim, &token_ids).await?);
        }

        if self.model.decoder.has_ngram_embeddings() && ngram_read.is_none() {
            if let Some((nodes, tokens)) = &trie_cpu {
                ngram_read = Some(begin_read(&mut self.model_state.transformer_state, nodes, tokens, ngram_ahead));
            } else {
                let token = match cpu_token {
                    Some(token) => token,
                    None => {
                        last_job
                            .resolve(
                                &self.model.engine.context,
                                self.options.grammar.as_mut(),
                                self.options.timestamps.as_ref(),
                            )
                            .await?
                            .last_output_token()
                            .1
                    },
                };
                let _read_span = CpuSpan::start(self.options.timestamps.as_ref(), "start n-gram read");
                ngram_read = Some(self.model.decoder.start_ngram_read(
                    &mut self.model_state.transformer_state,
                    &[token],
                    None,
                    None,
                ));
            }
        }

        let progress = match progress {
            Progress::Staged(pass) => Progress::Staged(self.model.decoder.encode_until(
                pass,
                16,
                &batch_dim,
                &mut self.model_state.transformer_state,
                &mut command_buffer,
            )?),
            complete => complete,
        };
        if let Some(read) = ngram_read {
            let _wait_span = CpuSpan::start(self.options.timestamps.as_ref(), "wait for n-gram rows");
            self.model
                .decoder
                .finish_ngram_read(&mut self.model_state.transformer_state, read)
                .map_err(LanguageModelStreamError::NGramEmbeddingRead)?;
        }

        let mut decoder_output = match progress {
            Progress::Complete(output) => output,
            Progress::Staged(pass) => {
                pendings.push(command_buffer.end_encoding().submit());
                command_buffer = self.start_recording(&format!("decode {round} (tail)"))?;
                self.model.decoder.finish(
                    pass,
                    &batch_dim,
                    &mut self.model_state.transformer_state,
                    &mut command_buffer,
                )?
            },
        };
        if self.options.grammar.is_some() {
            pendings.push(command_buffer.end_encoding().submit());
            command_buffer = self.start_recording(&format!("decode {round} (sample and accept)"))?;

            // Not a CPU-bubble, forward pass is overlapped.
            last_job
                .resolve(&self.model.engine.context, self.options.grammar.as_mut(), self.options.timestamps.as_ref())
                .await?;
        }

        let banned_tokens = self.model.generation_config().banned_tokens.as_deref().unwrap_or_default();
        let bitmask = if self.options.grammar.is_some() || !banned_tokens.is_empty() {
            let mut bitmask = command_buffer
                .allocate_constant(
                    self.model.vocab_size.div_ceil(DataType::U32.size_in_bits())
                        * DataType::U32.size_in_bytes()
                        * batch_dim.size() as usize,
                )
                .map_err(LanguageModelStreamError::Backend)?;

            let was_filled = if let Some(grammar) = self.options.grammar.as_mut() {
                if batch_dim.nodes().is_some() {
                    if trie_cpu.is_none()
                        && let Some(speculator_pendings) = speculator_pendings.take()
                    {
                        let wait_span = CpuSpan::start(self.options.timestamps.as_ref(), "wait for speculator");
                        for pending in speculator_pendings.into_iter().flatten() {
                            wait(pending, self.options.timestamps.as_ref())
                                .await
                                .map_err(LanguageModelStreamError::Backend)?;
                        }
                        drop(wait_span);

                        let _copyout_span = CpuSpan::start(self.options.timestamps.as_ref(), "copyout trie");
                        trie_cpu = Some(copyout_trie(&*self.model.engine.context, &batch_dim, &token_ids).await?);
                    }
                    let (trie_nodes, trie_tokens) = trie_cpu.as_ref().unwrap();
                    let trie_tokens = trie_tokens.iter().map(|&t| t as u64).collect::<Box<[_]>>();

                    trie::fill_bitmasks(
                        trie_nodes,
                        &trie_tokens,
                        bitmask.as_slice_mut(),
                        self.model.vocab_size,
                        grammar,
                    )
                } else {
                    grammar.next_bitmask(bitmask.as_slice_mut())
                }
            } else {
                false
            };
            if !was_filled {
                bitmask.as_slice_mut().fill(u32::MAX);
            }
            ban_tokens(bitmask.as_slice_mut(), banned_tokens, self.model.vocab_size);
            (was_filled || !banned_tokens.is_empty()).then_some(bitmask)
        } else {
            None
        };

        pendings.extend(speculator_pendings.into_iter().flatten().flatten());

        let flat_seed =
            if trie_seeds.is_none() && matches!(self.options.sampling_method, SamplingMethod::Stochastic { .. }) {
                Some(
                    command_buffer
                        .allocate_constant_from_slice(&[self.model_state.prng.derive(context_length as u64)])
                        .map_err(LanguageModelStreamError::Backend)?,
                )
            } else {
                None
            };

        let seeds = trie_seeds
            .as_ref()
            .map(|seeds| seeds as &dyn GpuBuffer<Backend = B>)
            .or_else(|| flat_seed.as_ref().map(|seed| seed as &dyn GpuBuffer<Backend = B>));

        let output_tokens = self
            .model
            .sampling
            .encode(
                &decoder_output.logits.unwrap(),
                seeds,
                bitmask.as_ref(),
                self.context_ring.as_ref(),
                Some(&token_ids),
                &batch_dim,
                (0..batch_dim.size()).into(),
                &self.options.sampling_method,
                &mut command_buffer,
            )
            .map_err(LanguageModelStreamError::Backend)?;

        drop(bitmask);

        // new job and statistics
        self.metrics.num_decode_forward_passes += 1;
        self.metrics.num_tokens_proposed += batch_dim.size() as usize;

        if batch_dim.full_accept() {
            self.model_state
                .transformer_state
                .encode_accept(&batch_dim, &(0..batch_dim.size()).collect::<Box<[u32]>>(), &mut command_buffer)
                .map_err(LanguageModelStreamError::Backend)?;

            if self.model.drafting() {
                Self::accept_drafts(
                    self.model,
                    self.model_state,
                    &mut decoder_output.hidden_features,
                    &(0..batch_dim.size()).collect::<Box<[u32]>>(),
                    None,
                    &mut command_buffer,
                )?;
            }

            if let Some(suffix_repetition_length) = self.options.sampling_method.suffix_repetition_length() {
                self.model.context_ring_update.encode(
                    &token_ids,
                    self.context_ring.as_mut().unwrap(),
                    suffix_repetition_length,
                    batch_dim.size(),
                    &mut command_buffer,
                );
            }
        }

        drop(flat_seed);

        pendings.push(command_buffer.end_encoding().submit());
        drop(queue_span);

        if batch_dim.full_accept() {
            capture_span.take();
        }

        let new_job = GenerationJob::Pending {
            output_norm: decoder_output.final_hidden.filter(|_| self.model.drafting()),
            output_tokens,
            batch_dim,
            input_token_ids: Some(token_ids),
            trie_cpu,
            tree_draft,
            trie_seeds,
            selector_feedback,
            hidden_features: decoder_output.hidden_features,
            capture_span,
            pendings: pendings.into_boxed_slice(),
        };

        // Return results
        // NOTE: not a CPU bubble. The next job has already been scheduled.
        let resolved_job = self.resolve_take(last_job).await?;

        Ok((resolved_job, new_job))
    }

    fn encode_accept(
        &mut self,
        resolved: &mut ResolvedJob<B>,
        accept_len: usize,
        target: bool,
    ) -> Result<Option<<<B as Backend>::CommandBuffer as CommandBuffer>::Pending>, LanguageModelStreamError<B>> {
        let batch_dim = &resolved.batch_dim;

        if batch_dim.full_accept() {
            return Ok(None);
        }

        let mut command_buffer = self.start_recording("accept")?;

        let (accepted_token_indices, accepted_input_token_ids) =
            resolved.accepted_indices_and_input_tokens.as_ref().unwrap();
        let accepted_token_indices = &accepted_token_indices[..accept_len];
        let accepted_input_token_ids = &accepted_input_token_ids[..accept_len];

        if target {
            self.model_state
                .transformer_state
                .encode_accept(batch_dim, accepted_token_indices, &mut command_buffer)
                .map_err(LanguageModelStreamError::Backend)?;
        }

        Self::accept_drafts(
            self.model,
            self.model_state,
            &mut resolved.hidden_features,
            accepted_token_indices,
            None,
            &mut command_buffer,
        )?;

        if let Some(suffix_repetition_length) = self.options.sampling_method.suffix_repetition_length() {
            // TODO: This can be provided by a `verify_trie` kernel.
            let accepted_input_token_ids_const = command_buffer
                .allocate_constant_from_slice(
                    &accepted_input_token_ids.iter().map(|token_id| *token_id as u32).collect::<Box<[u32]>>(),
                )
                .map_err(LanguageModelStreamError::Backend)?;

            self.model.context_ring_update.encode(
                &accepted_input_token_ids_const,
                self.context_ring.as_mut().unwrap(),
                suffix_repetition_length,
                accepted_token_indices.len() as u32,
                &mut command_buffer,
            );
            drop(accepted_input_token_ids_const);
        }

        let pending = command_buffer.end_encoding().submit();
        resolved.capture_span.take();

        Ok(Some(pending))
    }

    fn prefill_tokens(
        model: &LanguageModel<B>,
        model_state: &mut LanguageModelState<B>,
        options: &LanguageModelStreamOptions,
        context_ring: Option<&mut B::GlobalGpuBuffer>,
        allocation_pool: &Arc<B::AllocationPool>,
        tokens: &[u64],
        sample: bool,
        prefill_end: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
        pendings: &mut Vec<<B::CommandBuffer as CommandBuffer>::Pending>,
    ) -> Result<(DecoderEncodeOutput<B>, B::ConstantBuffer), LanguageModelStreamError<B>> {
        let row_count = tokens.len() as u32;
        let tokens_u32 = tokens.iter().map(|&id| id as u32).collect::<Box<[_]>>();

        let encode_span = CpuSpan::start(options.timestamps.as_ref(), "encode layers");
        let mut token_ids =
            command_buffer.allocate_constant_from_slice(&tokens_u32).map_err(LanguageModelStreamError::Backend)?;
        let batch_dim = BatchTopology::flat(row_count);
        let output_range = sample.then(|| (row_count - 1..row_count).into());
        let mut pass = model.decoder.begin(&token_ids, &batch_dim, output_range, command_buffer)?;

        // Overlap first layer (this is mostly for chunk 0, later chunks are overllaped with entire earlier chunks)
        if model.decoder.has_pre_ngram_steps() {
            pass =
                model.decoder.encode_pre_ngram(pass, &batch_dim, &mut model_state.transformer_state, command_buffer)?;
            let next = model
                .engine
                .context
                .create_command_buffer(Some("prefill (n-gram layers)"), Some(allocation_pool.clone()))
                .map_err(LanguageModelStreamError::Backend)?;
            let next = record(next, options.timestamps.as_ref());
            drop(token_ids);
            pendings.push(mem::replace(command_buffer, next).end_encoding().submit());
            token_ids =
                command_buffer.allocate_constant_from_slice(&tokens_u32).map_err(LanguageModelStreamError::Backend)?;
        }
        drop(encode_span);

        let ngram_read = model.decoder.has_ngram_embeddings().then(|| {
            let _read_span = CpuSpan::start(options.timestamps.as_ref(), "start n-gram read");
            model.decoder.start_ngram_read(&mut model_state.transformer_state, &tokens_u32, None, None)
        });

        let encode_span = CpuSpan::start(options.timestamps.as_ref(), "encode layers");
        let mut output = model.decoder.finish(pass, &batch_dim, &mut model_state.transformer_state, command_buffer)?;
        drop(encode_span);

        if let Some(read) = ngram_read {
            let _wait_span = CpuSpan::start(options.timestamps.as_ref(), "wait for n-gram rows");
            model
                .decoder
                .finish_ngram_read(&mut model_state.transformer_state, read)
                .map_err(LanguageModelStreamError::NGramEmbeddingRead)?;
        }

        Self::accept_prefill(model, model_state, &batch_dim, &mut output.hidden_features, prefill_end, command_buffer)?;
        model_state.tokens.extend_from_slice(tokens);

        if !sample && let Some(length) = options.sampling_method.suffix_repetition_length() {
            model.context_ring_update.encode(&token_ids, context_ring.unwrap(), length, row_count, command_buffer);
        }

        Ok((output, token_ids))
    }

    fn prefill_image(
        model: &LanguageModel<B>,
        model_state: &mut LanguageModelState<B>,
        options: &LanguageModelStreamOptions,
        image: &VisionImage,
        pad_token_id: u64,
        prefill_end: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), LanguageModelStreamError<B>> {
        let vision_model = model.vision_model.as_ref().ok_or(VisionEncodeError::<B>::NoVisionEncoder)?;

        let encode_span = CpuSpan::start(options.timestamps.as_ref(), "vision encode");
        let image = vision_model.encode(image, command_buffer)?;
        drop(encode_span);

        let row_count = image.grid.cell_count();
        let row_size = image.embeddings.size() / row_count as usize;
        for start in (0..row_count).step_by(ATTENTION_SUFFIX_CAPACITY as usize) {
            let length = (row_count - start).min(ATTENTION_SUFFIX_CAPACITY);

            if model.decoder.has_ngram_embeddings() {
                let pads = vec![pad_token_id as u32; length as usize];
                model
                    .decoder
                    .prepare_ngram_rows(&mut model_state.transformer_state, &pads, None)
                    .map_err(LanguageModelStreamError::NGramEmbeddingRead)?;
            }

            let encode_span = CpuSpan::start(options.timestamps.as_ref(), "encode layers");
            let mut embedded = command_buffer
                .allocate_scratch(length as usize * row_size)
                .map_err(LanguageModelStreamError::Backend)?;
            command_buffer.encode_copy(
                image.embeddings.subrange(start as usize * row_size..(start + length) as usize * row_size),
                &mut embedded,
            );
            let batch_dim = BatchTopology::image(image.grid, start..start + length);
            let mut output = model
                .decoder
                .transformer()
                .encode(
                    embedded,
                    None::<&B::ScratchBuffer>,
                    &batch_dim,
                    None,
                    Some(&mut model_state.transformer_state),
                    command_buffer,
                )
                .map_err(DecoderError::from)?;
            drop(encode_span);

            Self::accept_prefill(
                model,
                model_state,
                &batch_dim,
                &mut output.hidden_features,
                prefill_end,
                command_buffer,
            )?;
        }
        Ok(())
    }

    fn accept_prefill(
        model: &LanguageModel<B>,
        model_state: &mut LanguageModelState<B>,
        batch_dim: &BatchTopology<B>,
        hidden_features: &mut [B::ScratchBuffer],
        prefill_end: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), LanguageModelStreamError<B>> {
        let rows = (0..batch_dim.size()).collect::<Box<[_]>>();
        model_state
            .transformer_state
            .encode_accept(batch_dim, &rows, command_buffer)
            .map_err(LanguageModelStreamError::Backend)?;
        Self::accept_drafts(model, model_state, hidden_features, &rows, Some(prefill_end), command_buffer)
    }

    fn accept_drafts(
        model: &LanguageModel<B>,
        state: &mut LanguageModelState<B>,
        features: &mut [B::ScratchBuffer],
        rows: &[u32],
        end: Option<u32>,
        cb: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), LanguageModelStreamError<B>> {
        if let Some(spine) = state.spine.as_mut() {
            spine.accept(features, rows, cb).map_err(LanguageModelStreamError::Backend)?;
            // Compact draft uses the first four and the sixth tap.
            // Reorder handles, not their contents, around its gather.
            if let (Some(primary), Some(draft_state)) = (&model.speculator, &mut state.speculator_state) {
                features.swap(4, 5);
                let result = primary.encode_accept(draft_state, &features[..5], rows, end, cb);
                features.swap(4, 5);
                result?;
            }
            return Ok(());
        }
        let Some(primary) = &model.speculator else {
            return Ok(());
        };
        let primary_state = state.speculator_state.as_mut().unwrap();
        if let Some(terminal) = &model.terminal {
            let (a, b) = features.split_at(features.len() / 2);
            let other = state.terminal_state.as_mut().unwrap();
            primary.encode_accept(primary_state, a, rows, end, cb)?;
            terminal.encode_accept(other, b, rows, end, cb)?;
            assert_eq!(primary_state.context_length(), other.context_length());
        } else {
            primary.encode_accept(primary_state, features, rows, end, cb)?;
        }
        Ok(())
    }
}

fn upload<B: Backend>(
    context: &B::Context,
    data: &[impl bytemuck::Pod],
) -> Result<B::GlobalGpuBuffer, LanguageModelStreamError<B>> {
    let mut buffer = context.create_buffer_cpu_gpu(size_of_val(data)).map_err(LanguageModelStreamError::Backend)?;
    buffer.copyin(data);
    buffer.handoff().map_err(LanguageModelStreamError::Backend)
}

// Only a completed assistant turn counts. A long file followed by the open
// generation header is a single request, not an agent history.
fn has_assistant_turn(
    tokens: impl Iterator<Item = u64>,
    start: u64,
    assistant: u64,
    end: u64,
) -> bool {
    let mut header = false;
    let mut in_assistant = false;
    for id in tokens {
        if in_assistant && id == end {
            return true;
        }
        if header {
            in_assistant = id == assistant;
        }
        header = id == start;
    }
    false
}

/// Start on Weaver. Below three tokens per pass, prefer the cheaper selector;
/// require sustained recovery before paying for an eight-row verifier again.
#[derive(Default)]
struct LongRoute {
    demand: i32,
    compact: bool,
}

impl LongRoute {
    fn observe(
        &mut self,
        accepted: Option<usize>,
    ) -> bool {
        if let Some(n) = accepted {
            // Cap isolated long copies so they cannot pin the next phase.
            self.demand = (self.demand + n.min(6) as i32 - 3).clamp(-6, 6);
            self.compact = self.demand <= -3 || (self.compact && self.demand < 3);
        }
        !self.compact
    }
}

static TRACE_SPINE: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var("UZU_SPINE_TRACE").as_deref() == Ok("1"));

fn trace_route(terminal: bool) {
    if std::env::var_os("UZU_DRAFT_TRACE").is_some() {
        eprintln!(
            "draft-route: {}",
            if terminal {
                "terminal"
            } else {
                "primary"
            }
        );
    }
}

// Detect saturation of the eight-node tree. Hysteresis avoids paying the
// deeper draft cost on isolated easy tokens in otherwise uncertain text.
#[derive(Default)]
struct Burst {
    quick: bool,
    score: i32,
    active: bool,
}

impl Burst {
    fn observe(
        &mut self,
        accepted: Option<usize>,
        terminal: bool,
    ) -> bool {
        // On entering the structured route, try a deep pass immediately.
        // Retain the current depth at four or five tokens to avoid oscillation.
        if self.quick {
            self.active = terminal
                && match accepted {
                    None => true,
                    Some(n) if n >= 6 => true,
                    Some(n) if n <= 3 => false,
                    _ => self.active,
                };
        } else if !terminal {
            *self = Self::default();
        } else if let Some(n) = accepted {
            self.score = (self.score + n.min(8) as i32 - 5).clamp(0, 6);
            self.active = self.score >= 3 || (self.active && self.score > 0);
        }
        self.active
    }
}

fn output_route(
    current: bool,
    text: &str,
) -> bool {
    // An entire short command block and the start of a source file can fit in one check.
    let command = text.rfind("\"commands\":").max(text.rfind("\"command\":"));
    let source = text.rfind("```").max(text.rfind("</tool_call>"));
    match command.cmp(&source) {
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Equal => current,
    }
}

fn structured_commands(text: &str) -> bool {
    let text = text.to_ascii_lowercase();
    let latest = text.rsplit("<|im_start|>user").next().unwrap_or(&text);
    latest.contains("json")
        && (text.contains("\"commands\"")
            || text.contains("\"command\"")
            || (text.contains("commands") && (text.contains("terminal") || text.contains("shell"))))
}

/// A cursor into a previously matched span, local to this generation. Only emitted
/// tokens can move the cursor or teach a substitution, never rejected trie rows.
#[derive(Default)]
struct EditLookup {
    cursor: Option<(usize, usize)>,
    edit: Option<(Vec<u64>, Vec<u64>, bool)>,
}

impl EditLookup {
    fn resume(
        &mut self,
        history: &[u64],
        end: usize,
    ) -> Option<usize> {
        let (source, emitted) = self.cursor?;
        let distance = history.len().checked_sub(emitted)?;
        if distance > 40 {
            self.cursor = None;
            self.edit = None;
            return None;
        }
        // An eight-token suffix is only meaningful near the projected continuation
        // of a long match. Don't guess between ambiguous nearby alignments.
        let expected = source + distance;
        let suffix = &history[history.len() - 8..];
        let mut hits = (expected.saturating_sub(8).max(source + 1)..=(expected + 8).min(end))
            .filter(|&i| &history[i - 8..i] == suffix);
        let next = hits.next()?;
        if hits.next().is_some() {
            return None;
        }
        let old = &history[source..next];
        let new = &history[emitted..];
        if old != new {
            let prefix = old.iter().zip(new).take_while(|(a, b)| a == b).count();
            let old = &old[prefix..];
            let new = &new[prefix..];
            let tail = old.iter().rev().zip(new.iter().rev()).take_while(|(a, b)| a == b).count();
            let old = &old[..old.len() - tail];
            let new = &new[..new.len() - tail];
            if (1..=8).contains(&old.len()) && (1..=8).contains(&new.len()) {
                match &mut self.edit {
                    Some((from, to, confirmed)) if from == old && to == new => *confirmed = true,
                    _ => self.edit = Some((old.to_vec(), new.to_vec(), false)),
                }
            } else {
                self.edit = None;
            }
        }
        Some(next)
    }
}

// Check candidate starts in blocks so LLVM can vectorize the common miss.
// Only a full token comparison can select a continuation.
fn latest_match(
    past: &[u64],
    suffix: &[u64],
) -> Option<usize> {
    let (&last, prefix) = suffix.split_last()?;
    let mut end = past.len().checked_sub(prefix.len())?;
    let tails = &past[prefix.len()..];
    while end >= 16 {
        let base = end - 16;
        let mut hit = false;
        for (&first, &tail) in past[base..end].iter().zip(&tails[base..end]) {
            hit |= (first == suffix[0]) & (tail == last);
        }
        if hit {
            for i in (base..end).rev() {
                if past[i] == suffix[0] && past[i..].starts_with(suffix) {
                    return Some(i);
                }
            }
        }
        end = base;
    }
    (0..end).rev().find(|&i| past[i] == suffix[0] && past[i..].starts_with(suffix))
}

// Pay for 32 verification rows only after the target confirmed a long span.
fn lookup_width(
    capacity: u32,
    accepted: Option<usize>,
    remaining: Option<u32>,
) -> u32 {
    if accepted.is_some_and(|len| len >= 14) && remaining.is_none_or(|n| n >= 32) {
        capacity
    } else {
        capacity.min(16)
    }
}

// A short suffix alone is ambiguous. Ask two disjoint prior spans for
// the same continuation before bypassing the neural proposal.
fn consensus_chain(
    history: &[u64],
    vocab: usize,
) -> Option<Vec<u32>> {
    shared_chain(history, vocab, 5, 7, latest_match).or_else(|| shared_chain(history, vocab, 3, 4, latest_match))
}

fn shared_chain(
    history: &[u64],
    vocab: usize,
    matched: usize,
    extra: usize,
    mut find: impl FnMut(&[u64], &[u64]) -> Option<usize>,
) -> Option<Vec<u32>> {
    let (past, suffix) = history.split_at(history.len().checked_sub(matched)?);
    let first = find(&past[..past.len().checked_sub(extra)?], suffix)?;
    let second = find(&past[..first.checked_sub(extra)?], suffix)?;
    let span = |i: usize| &past[i + matched - 1..i + matched + extra];
    let chain = span(first);
    if chain != span(second) {
        return None;
    }
    chain.iter().map(|&id| (id < vocab as u64).then_some(id as u32)).collect()
}

/// Include the sampled root, and never copy from the matching suffix itself.
fn lookup_chain(
    history: &[u64],
    budget: usize,
    vocab_size: usize,
    mut edits: Option<&mut EditLookup>,
) -> Option<Vec<u32>> {
    const MATCH: usize = 32;
    let (past, suffix) = history.split_at(history.len().checked_sub(MATCH)?);
    let end = past.len().checked_sub(budget.checked_sub(1)?)?;
    let resumed = edits.as_deref_mut().and_then(|state| state.resume(history, end));
    let next = resumed.or_else(|| latest_match(&past[..end], suffix).map(|start| start + MATCH))?;
    let valid = |&id: &u64| (id < vocab_size as u64).then_some(id as u32);
    if let Some(state) = edits {
        if resumed.is_none() {
            state.edit = None;
        }
        state.cursor = Some((next, history.len()));
        if let Some((from, to, true)) = &state.edit {
            let mut tokens = Vec::with_capacity(budget);
            tokens.push(valid(&past[next - 1])?);
            let mut rest = &past[next..];
            while tokens.len() < budget {
                if let Some(after) = rest.strip_prefix(from.as_slice()) {
                    for id in to.iter().take(budget - tokens.len()) {
                        tokens.push(valid(id)?);
                    }
                    rest = after;
                } else {
                    let (id, after) = rest.split_first()?;
                    tokens.push(valid(id)?);
                    rest = after;
                }
            }
            return Some(tokens);
        }
    }
    past[next - 1..next - 1 + budget].iter().map(valid).collect()
}

// Never trade a neural child for a copy. Extend only a complete single
// branch and search before the sampled root. The verifier still has to
// sample and accept every edge, including the new ones.
fn append_continuation(
    history: &[u64],
    nodes: &[TrieNodeGpu],
    tokens: &mut Vec<u32>,
    vocab: usize,
) -> bool {
    const MIN_MATCH: usize = 6;
    let Some((&root, past)) = history.split_last() else {
        return false;
    };
    if tokens.len() != 8
        || nodes.len() != 8
        || u64::from(tokens[0]) != root
        || past.len() < MIN_MATCH + 8
        || !nodes.iter().enumerate().all(|(i, n)| {
            n.height == i as u32 && n.parent == i as i32 - 1 && n.trie_start == i as u32 && n.trie_end == 7
        })
    {
        return false;
    }
    let mut best = MIN_MATCH - 1;
    let mut next = None;
    for end in (MIN_MATCH..=past.len() - 8).rev() {
        if past[end - 1] != u64::from(tokens[7]) {
            continue;
        }
        let mut matches = 1;
        while matches < end.min(32) {
            let want = if matches < 8 {
                u64::from(tokens[7 - matches])
            } else {
                past[past.len() - (matches - 7)]
            };
            if past[end - 1 - matches] != want {
                break;
            }
            matches += 1;
        }
        if matches > best {
            next = Some(end);
            best = matches;
            if best == 32 {
                break;
            }
        }
    }
    let Some(next) = next else {
        return false;
    };
    let span = &past[next..next + 8];
    if span.iter().any(|&t| t >= vocab as u64) {
        return false;
    }
    tokens.extend(span.iter().map(|&t| t as u32));
    true
}

async fn copyout_trie<B: Backend>(
    context: &B::Context,
    batch_dim: &BatchTopology<B>,
    token_ids: &B::GlobalGpuBuffer,
) -> Result<(Vec<TrieNodeGpu>, Vec<u32>), LanguageModelStreamError<B>> {
    let nodes = context
        .copyout::<TrieNodeGpu>(batch_dim.nodes().expect("trie batch carries trie nodes"))
        .await
        .map_err(LanguageModelStreamError::Backend)?;
    let tokens = context.copyout::<u32>(token_ids).await.map_err(LanguageModelStreamError::Backend)?;
    Ok((nodes, tokens))
}

impl<'a, B: Backend> LanguageModelStream<'a, B> {
    pub fn new(
        model: &'a LanguageModel<B>,
        input: &[LanguageModelInput<'_>],
        model_state: &'a mut LanguageModelState<B>,
        options: LanguageModelStreamOptions,
    ) -> Result<Self, LanguageModelStreamError<B>> {
        let mut submitter = StreamEnqueuer::new(model, model_state, options)?;
        let job = submitter.prefill(input)?;

        Ok(Self {
            submitter,
            emitting: None,
            job: Some(job),
        })
    }

    pub fn closed(&self) -> bool {
        self.job.is_none() && self.emitting.is_none()
    }

    fn emit_token(&mut self) -> Option<u64> {
        let (resolved, i) = self.emitting.as_mut()?;
        if *i >= resolved.output_tokens.len() {
            return None;
        }

        let token = resolved.output_tokens[*i];
        *i += 1;

        self.submitter.model_state.tokens.push(token);
        self.submitter.metrics.num_tokens_accepted += 1;
        self.submitter.metrics.num_tokens_returned += 1;
        Some(token)
    }

    pub async fn generate(&mut self) -> Result<Option<u64>, LanguageModelStreamError<B>> {
        if let Some(token) = self.emit_token() {
            return Ok(Some(token));
        }

        if let Some(job) = self.job.take() {
            let context_full = self.submitter.model_state.max_context_length.is_some_and(|max_context_length| {
                self.submitter.model_state.transformer_state.context_length() >= max_context_length
            });

            if job.batch_dim().full_accept() && !context_full {
                let (last_job, new_job) = self.submitter.get_and_queue_pass(job, None).await?;
                self.job = Some(new_job);
                self.emitting = Some((last_job, 0));
            } else {
                let resolved = self.submitter.resolve_take(job).await?;
                self.emitting = Some((resolved, 0))
            }
        } else if let Some((mut queued, emitted_len)) = self.emitting.take() {
            let target_accept_len = (!queued.batch_dim.full_accept()).then_some(emitted_len);
            let context_full = self.submitter.model_state.max_context_length.is_some_and(|max_context_length| {
                self.submitter.model_state.transformer_state.context_length() + target_accept_len.unwrap_or(0) as u32
                    >= max_context_length
            });

            // The spine reads the committed state. Run the commit on the GPU
            // while encoding that proposal, not in the proposal's command buffer.
            if self.submitter.model.spine.is_some() && self.submitter.terminal {
                self.submitter.use_spine = true;
            }
            let commit_now = context_full || self.submitter.use_spine;
            let tic = (*TRACE_SPINE).then(std::time::Instant::now);
            let accept_pending = self.submitter.encode_accept(&mut queued, emitted_len, commit_now)?;

            let queued_pass = if !context_full {
                Some(self.submitter.get_and_queue_pass(GenerationJob::Resolved(queued), target_accept_len).await?)
            } else {
                None
            };

            // NOTE: not a CPU bubble. The next pass has already been queued behind the accept.
            if let Some(pending) = accept_pending {
                let _span = CpuSpan::start(self.submitter.options.timestamps.as_ref(), "wait for accept");
                wait(pending, self.submitter.options.timestamps.as_ref())
                    .await
                    .map_err(LanguageModelStreamError::Backend)?;
            }

            // Important to keep `last_resolved` alive
            if let Some((last_resolved, new_job)) = queued_pass {
                let resolved_new = self.submitter.resolve_take(new_job).await?;
                if let Some(tic) = tic {
                    eprintln!("done30 {} {}", resolved_new.output_tokens.len(), tic.elapsed().as_micros());
                }
                drop(last_resolved);
                self.emitting = Some((resolved_new, 0))
            } else {
                assert!(self.emit_token().is_none());
            }
        }

        Ok(self.emit_token())
    }

    pub fn metrics(&self) -> &TokenStreamMetrics {
        &self.submitter.metrics
    }

    pub async fn close(&mut self) -> Result<(), LanguageModelStreamError<B>> {
        if let Some((mut last_resolved, emitted_len)) = self.emitting.take() {
            let output_len = last_resolved.output_tokens.len();
            let accept_len = output_len.min(emitted_len + 1);
            let accept_pending = self.submitter.encode_accept(&mut last_resolved, accept_len, true)?;
            if let Some(pending) = accept_pending {
                wait(pending, self.submitter.options.timestamps.as_ref())
                    .await
                    .map_err(LanguageModelStreamError::Backend)?;
            }

            let context_full = self.submitter.model_state.max_context_length.is_some_and(|max_context_length| {
                self.submitter.model_state.transformer_state.context_length() >= max_context_length
            });

            // Make sure last token is accepted.
            if emitted_len == output_len && !context_full {
                // Important to keep `prev_resolved` alive
                let (prev_resolved, next_job) = match self.job.take() {
                    Some(job) => (None, job),
                    None => {
                        self.submitter.propose_trie = false;
                        let queued =
                            self.submitter.get_and_queue_pass(GenerationJob::Resolved(last_resolved), None).await;
                        self.submitter.propose_trie = true;
                        let (prev_resolved, next_job) = queued?;
                        (Some(prev_resolved), next_job)
                    },
                };
                let mut next_resolved = self.submitter.resolve_take(next_job).await?;
                drop(prev_resolved);
                let accept_pending = self.submitter.encode_accept(&mut next_resolved, 1, true)?;
                if let Some(pending) = accept_pending {
                    wait(pending, self.submitter.options.timestamps.as_ref())
                        .await
                        .map_err(LanguageModelStreamError::Backend)?;
                }
            }
        };

        if let Some(job) = self.job.take() {
            self.submitter.resolve_take(job).await?;
        }

        Ok(())
    }
}

impl<'a, B: Backend> Drop for LanguageModelStream<'a, B> {
    fn drop(&mut self) {
        if !self.closed()
            && self
                .submitter
                .model
                .engine
                .context
                .device_capabilities()
                .contains(DeviceCapabilities::GLOBAL_BUFFERS_CPU_ACCESSIBLE)
        {
            let _ = block_on(self.close());
        }
    }
}

/// Disallow `banned_tokens` in every row of `bitmasks`, in which a set bit allows a token.
fn ban_tokens(
    bitmasks: &mut [u32],
    banned_tokens: &[u64],
    vocab_size: usize,
) {
    if banned_tokens.is_empty() {
        return;
    }
    for bitmask in bitmasks.chunks_exact_mut(vocab_size.div_ceil(u32::BITS as usize)) {
        for &token in banned_tokens.iter().filter(|&&token| (token as usize) < vocab_size) {
            bitmask[token as usize / u32::BITS as usize] &= !(1 << (token as usize % u32::BITS as usize));
        }
    }
}

#[cfg(test)]
#[path = "../../../../unit/engine/language_model/stream/ban_tokens_test.rs"]
mod ban_tokens_test;

#[cfg(test)]
#[path = "../../../../unit/engine/language_model/stream/lookup_test.rs"]
mod lookup_test;
