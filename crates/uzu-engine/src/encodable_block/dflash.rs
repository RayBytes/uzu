use std::{any::Any, range::Range, sync::Arc};

use derive_more::Debug;
use thiserror::Error;

use crate::{
    backends::common::{
        Backend, Buffer, BufferMut, BufferRef, CommandBuffer, CommandBufferEncoding, Context, Kernels,
        gpu_types::embedding::EmbeddingTableKind,
        kernel::{GatherDraftFeaturesKernel, InputEmbeddingLookupKernel},
    },
    config::{
        dflash::DFlashDraftConfig,
        residual::{AnyResidualConfig, additive::AdditiveResidualConfig},
        token_mixer::AnyTokenMixerConfig,
    },
    data_type::DataType,
    encodable_block::{
        batch_topology::BatchTopology,
        embedding::{Embedding, EmbeddingError},
        embedding_table_disk::SharedFiles,
        linear::{InputRhtParameters, Linear, LinearBlockError, LinearEncodeError},
        mixer::{
            MixerState,
            attention::{ATTENTION_SUFFIX_CAPACITY, Attention, AttentionNewError, AttentionState},
        },
        mlp::MlpBlockNewError,
        normalization::{Normalization, NormalizationNewError, ShortcutMode},
        residual::ResidualStream,
        transformer_layer::{TransformerLayer, TransformerLayerError},
    },
    safetensors::ParameterTree,
    utils::{maybe_mut::MaybeMut, size_for_shape::size_for_shape},
};

pub struct DFlashState<B: Backend> {
    pending: Option<B::GlobalGpuBuffer>,
    pending_rows: u32,
    batch_limit: u32,
    pub(crate) idle: bool,
    layer_states: Box<[Box<dyn MixerState<B>>]>,
    context_length: u32,
    context_capacity: u32,
}

impl<B: Backend> DFlashState<B> {
    pub(crate) fn copy_prefix(
        &mut self,
        copy: &mut crate::encodable_block::prefix::PrefixCopy<'_, B>,
    ) -> bool {
        if copy.restoring() {
            self.pending_rows = 0;
            self.idle = false;
            self.context_length = copy.len();
        }
        self.pending_rows == 0
            && self.context_length == copy.len()
            && self.layer_states.iter_mut().all(|state| copy.mixer(state.as_mut()))
    }

    /// Only the inactive cache may defer projections. Switching back to it
    /// flushes queued rows before draft attention can read them.
    pub(crate) fn enable_idle_batching(&mut self) {
        if self.batch_limit == 0 {
            self.batch_limit = 64.min(ATTENTION_SUFFIX_CAPACITY);
        }
    }

    pub fn context_length(&self) -> u32 {
        // Logical positions include accepted rows whose KV projection is deferred.
        self.context_length + self.pending_rows
    }
}

pub struct DFlash<B: Backend> {
    target_feature_projection: Box<dyn Linear<B>>,
    accepted_feature_lookup: <B::Kernels as Kernels>::InputEmbeddingLookupKernel,
    direct_gather: Option<<B::Kernels as Kernels>::GatherDraftFeaturesKernel>,
    trim_prefix: bool,
    projected_feature_norm: Normalization<B>,
    state_kv_projection: Box<dyn Linear<B>>,
    layer_kv_dim: u32,
    layers: Box<[TransformerLayer<B>]>,
    attention_window: Option<u32>,
    output_norm: Normalization<B>,
    model_dim: u32,
    max_context_length: u32,
    block_size: u32,
    mask_token_id: u32,
    vocab_size: u32,
    target_layer_count: u32,
    data_type: DataType,
}

pub struct DFlashOutput<B: Backend> {
    pub draft_hidden: B::ScratchBuffer,
    /// `[lookahead rows, logit_columns]`: the whole vocabulary, or the readout's first stored rows.
    pub logits: B::ScratchBuffer,
    pub logit_columns: u32,
}

#[derive(Debug, Error)]
pub enum DFlashNewError<B: Backend> {
    #[error("Linear error: {0}")]
    Linear(#[from] LinearBlockError<B>),
    #[error("Normalization error: {0}")]
    Normalization(#[from] NormalizationNewError<B>),
    #[error("MLP error: {0}")]
    Mlp(#[from] MlpBlockNewError<B>),
    #[error("Attention error: {0}")]
    Attention(#[from] AttentionNewError<B>),
    #[error("Transformer layer error: {0}")]
    TransformerLayer(#[from] TransformerLayerError<B>),
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Invalid DFlash config: {0}")]
    InvalidConfig(&'static str),
    #[error("DFlash draft layer {layer_index} has a stateful stream op, which DFlash doesn't support")]
    StatefulStreamOp {
        layer_index: u32,
    },
}

#[derive(Debug, Error)]
pub enum DFlashEncodeError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Linear error: {0}")]
    Linear(#[from] LinearEncodeError<B>),
    #[error("Transformer layer error: {0}")]
    TransformerLayer(#[from] TransformerLayerError<B>),
    #[error("Embedding error: {0}")]
    Embedding(#[from] EmbeddingError<B>),
}

impl<B: Backend> DFlash<B> {
    pub async fn new(
        data_type: DataType,
        config: &DFlashDraftConfig,
        readout_input_hadamard_factors: Option<Arc<B::GlobalGpuBuffer>>,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, DFlashNewError<B>> {
        let mask_token_id = config.mask_token_id as u32;
        assert!(config.block_size <= ATTENTION_SUFFIX_CAPACITY, "DFlash block_size exceeds attention suffix capacity");
        let target_layer_count = config.target_layer_ids.len() as u32;
        if target_layer_count == 0 {
            return Err(DFlashNewError::InvalidConfig("at least one target layer is required"));
        }
        let layer_kv_dim = Self::draft_kv_width(config)?;
        // A draft layer without a sliding window reads every row.
        let attention_window =
            config.layer_configs.iter().try_fold(0, |window, layer| match &layer.mixer.body_config {
                AnyTokenMixerConfig::AttentionConfig(attention) => {
                    attention.sliding_window_size.map(|size| window.max(size))
                },
                _ => None,
            });
        let num_layers = config.layer_configs.len() as u32;
        let target_feature_projection = <dyn Linear<B>>::new(
            config.model_dim * target_layer_count,
            config.model_dim,
            data_type,
            false,
            &parameter_tree.subtree("context_projection"),
            context,
        )
        .await?;
        let projected_feature_norm = Normalization::new(
            config.model_dim,
            data_type,
            data_type,
            None,
            ShortcutMode::None,
            &config.context_norm_config,
            &parameter_tree.subtree("context_norm"),
            context,
        )
        .await?;
        let layers_tree = parameter_tree.subtree("layers");
        let state_kv_projection = <dyn Linear<B>>::new(
            config.model_dim,
            num_layers * layer_kv_dim,
            data_type,
            false,
            &parameter_tree.subtree("state_kv_projection"),
            context,
        )
        .await?;
        // DFlash draft models are hard-coded with an additive residual.
        let residual_config = AnyResidualConfig::AdditiveResidualConfig(AdditiveResidualConfig::default());
        let mut layers = Vec::with_capacity(num_layers as usize);
        let mut files = SharedFiles::default();
        for (layer_config, index) in config.layer_configs.iter().zip(0u32..) {
            let layer = TransformerLayer::new(
                config.model_dim,
                config.hidden_dim,
                num_layers,
                index,
                data_type,
                layer_config,
                &residual_config,
                &layers_tree.subtree(&index.to_string()),
                &mut files,
                context,
            )
            .await?;
            if layer.has_ngram_embeddings() {
                return Err(DFlashNewError::StatefulStreamOp {
                    layer_index: index,
                });
            }
            layers.push(layer);
        }
        let output_norm = Normalization::new(
            config.model_dim,
            data_type,
            data_type,
            readout_input_hadamard_factors.map(InputRhtParameters::h32),
            ShortcutMode::None,
            &config.output_norm_config,
            &parameter_tree.subtree("output_norm"),
            context,
        )
        .await?;

        let accepted_feature_lookup = <B::Kernels as Kernels>::InputEmbeddingLookupKernel::new(
            context,
            data_type,
            EmbeddingTableKind::Dense,
            None,
            None,
            None,
            0,
            false,
            true,
        )
        .map_err(DFlashNewError::Backend)?;

        let direct_gather = (target_layer_count == 5
            && B::NAME == "metal"
            && size_for_shape(&[config.model_dim], data_type).is_multiple_of(16)
            && std::env::var("UZU_PACK_CAPTURE").as_deref() == Ok("1"))
        .then(|| <B::Kernels as Kernels>::GatherDraftFeaturesKernel::new(context))
        .transpose()
        .map_err(DFlashNewError::Backend)?;
        Ok(Self {
            target_feature_projection,
            accepted_feature_lookup,
            direct_gather,
            trim_prefix: std::env::var("UZU_DRAFT_TAIL").as_deref() == Ok("1"),
            projected_feature_norm,
            state_kv_projection,
            layer_kv_dim,
            layers: layers.into_boxed_slice(),
            attention_window,
            output_norm,
            model_dim: config.model_dim,
            max_context_length: *config.rope_config.max_sequence_length(),
            block_size: config.block_size,
            mask_token_id,
            vocab_size: config.vocab_size,
            target_layer_count,
            data_type,
        })
    }

    fn draft_kv_width(config: &DFlashDraftConfig) -> Result<u32, DFlashNewError<B>> {
        let mut kv_width = None;
        for layer in &config.layer_configs {
            let AnyTokenMixerConfig::AttentionConfig(attention) = &layer.mixer.body_config else {
                return Err(DFlashNewError::InvalidConfig("draft layers must use attention mixers"));
            };
            let width = 2 * attention.num_groups * attention.head_dim;
            let expected_width = *kv_width.get_or_insert(width);
            if attention.is_kv_sharing || layer.kv_source_layer_index.is_some() || width != expected_width {
                return Err(DFlashNewError::InvalidConfig("draft layers must own KV caches of the same width"));
            }
            if layer.rope_config.as_ref() != Some(&config.rope_config) {
                return Err(DFlashNewError::InvalidConfig("draft layers must use the draft RoPE config"));
            }
        }
        kv_width.ok_or(DFlashNewError::InvalidConfig("at least one draft layer is required"))
    }

    pub fn vocab_size(&self) -> u32 {
        self.vocab_size
    }

    pub fn block_size(&self) -> u32 {
        self.block_size
    }

    pub fn max_context_length(&self) -> u32 {
        self.max_context_length
    }

    pub fn empty_state(
        &self,
        context_capacity: u32,
        context: &B::Context,
    ) -> Result<DFlashState<B>, B::Error> {
        assert!(context_capacity <= self.max_context_length, "DFlash state capacity exceeds configured RoPE capacity");
        let layer_states = self
            .layers
            .iter()
            .map(|layer| layer.mixer.create_empty_state(Some(context_capacity), context))
            .collect::<Result<Box<[_]>, B::Error>>()?;
        Ok(DFlashState {
            pending: None,
            pending_rows: 0,
            idle: false,
            batch_limit: std::env::var("UZU_IDLE_BATCH")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(0)
                .min(128)
                .min(ATTENTION_SUFFIX_CAPACITY),
            layer_states,
            context_length: 0,
            context_capacity,
        })
    }

    /// `prefill_end` is the context length at the end of the prefill that these rows belong to, if any.
    pub fn encode_accept(
        &self,
        target_features: &[B::ScratchBuffer],
        accepted_indices: &[u32],
        prefill_end: Option<u32>,
        state: &mut DFlashState<B>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), DFlashEncodeError<B>> {
        if accepted_indices.is_empty() {
            return Ok(());
        }

        let command_buffer = &mut *command_buffer.debug_group("dflash accept");

        let num_tokens = accepted_indices.len() as u32;
        let context_length = state.context_length() + num_tokens;
        assert!(context_length <= state.context_capacity, "DFlash state capacity exceeded");
        assert!(context_length <= self.max_context_length, "DFlash context exceeds configured RoPE capacity");
        let defer = state.idle && prefill_end.is_none() && num_tokens < state.batch_limit;
        if !defer || state.pending_rows + num_tokens > state.batch_limit {
            self.flush_pending(state, command_buffer)?;
        }

        // A prefill chunk can straddle the left edge of the draft's final
        // sliding window. Advance position for its dead prefix, but never
        // project or gather those rows. Verification always keeps all rows.
        let skip = prefill_end.zip(self.attention_window).map_or(0, |(end, window)| {
            let dead = end.saturating_sub(window).saturating_sub(state.context_length()).min(num_tokens);
            if self.trim_prefix || dead == num_tokens {
                dead
            } else {
                0
            }
        });
        if skip != 0 {
            for mixer_state in state.layer_states.iter_mut() {
                (mixer_state.as_mut() as &mut dyn Any)
                    .downcast_mut::<AttentionState<B>>()
                    .expect("DFlash draft layer states must be attention states")
                    .skip(skip);
            }
            state.context_length += skip;
            if skip == num_tokens {
                return Ok(());
            }
        }
        let accepted_indices = &accepted_indices[skip as usize..];
        let num_tokens = num_tokens - skip;

        let packed_features = self
            .gather_accepted_features(target_features, accepted_indices, command_buffer)
            .map_err(DFlashEncodeError::Backend)?;
        if defer {
            let stride = size_for_shape(&[self.model_dim, self.target_layer_count], self.data_type);
            if state.pending.is_none() {
                state.pending = Some(
                    command_buffer
                        .context()
                        .create_buffer_gpu(stride * state.batch_limit as usize)
                        .map_err(DFlashEncodeError::Backend)?,
                );
            }
            let start = stride * state.pending_rows as usize;
            let end = start + stride * num_tokens as usize;
            command_buffer.encode_copy(&packed_features, state.pending.as_mut().unwrap().subrange_mut(start..end));
            state.pending_rows += num_tokens;
            return Ok(());
        }
        self.append_features(packed_features, num_tokens, state, command_buffer)
    }

    fn flush_pending(
        &self,
        state: &mut DFlashState<B>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), DFlashEncodeError<B>> {
        let rows = state.pending_rows;
        if rows == 0 {
            return Ok(());
        }
        let bytes = size_for_shape(&[rows, self.model_dim, self.target_layer_count], self.data_type);
        let mut packed = command_buffer.allocate_scratch(bytes).map_err(DFlashEncodeError::Backend)?;
        command_buffer.encode_copy(state.pending.as_ref().unwrap().subrange(..bytes), &mut packed);
        self.append_features(packed, rows, state, command_buffer)?;
        state.pending_rows = 0;
        Ok(())
    }

    fn append_features(
        &self,
        packed_features: B::ScratchBuffer,
        num_tokens: u32,
        state: &mut DFlashState<B>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), DFlashEncodeError<B>> {
        let context_length = state.context_length + num_tokens;
        let projected_features = self.target_feature_projection.encode(packed_features, num_tokens, command_buffer)?;
        let normalized_features = self
            .projected_feature_norm
            .encode(&projected_features, 0, num_tokens, None::<&mut B::ScratchBuffer>, command_buffer)
            .map_err(DFlashEncodeError::Backend)?;
        let projected_kv = self.state_kv_projection.encode(normalized_features, num_tokens, command_buffer)?;

        // Map every cache before advancing any layer's accepted prefix.
        for mixer_state in state.layer_states.iter_mut() {
            mixer_state.prepare(state.context_length, num_tokens).map_err(DFlashEncodeError::Backend)?;
        }
        let layer_kv_bytes = size_for_shape(&[self.layer_kv_dim], self.data_type);
        let kv_row_stride = self.layers.len() as u32 * self.layer_kv_dim;
        for (layer_index, (layer, mixer_state)) in self.layers.iter().zip(state.layer_states.iter_mut()).enumerate() {
            let attention = (layer.mixer.as_ref() as &dyn Any)
                .downcast_ref::<Attention<B>>()
                .expect("DFlash draft layers must use attention mixers");
            let attention_state = (mixer_state.as_mut() as &mut dyn Any)
                .downcast_mut::<AttentionState<B>>()
                .expect("DFlash draft layer states must be attention states");
            attention
                .append_projected_kv(
                    (&projected_kv).subrange(layer_index * layer_kv_bytes..),
                    kv_row_stride,
                    num_tokens,
                    attention_state,
                    command_buffer,
                )
                .map_err(DFlashEncodeError::Backend)?;
        }

        state.context_length = context_length;
        Ok(())
    }

    fn gather_accepted_features(
        &self,
        target_features: &[B::ScratchBuffer],
        accepted_indices: &[u32],
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, B::Error> {
        let layer_count = self.target_layer_count;
        assert_eq!(target_features.len(), layer_count as usize, "incorrect number of captured layers");
        let layer_bytes = target_features[0].size();
        let row_bytes = size_for_shape(&[self.model_dim], self.data_type);
        assert_eq!(layer_bytes % row_bytes, 0, "captured layer has a partial feature row");
        let rows_per_layer = (layer_bytes / row_bytes) as u32;

        if let Some(kernel) = &self.direct_gather {
            let [a, b, c, d, e] = target_features else {
                unreachable!()
            };
            assert!(target_features.iter().all(|v| v.size() == layer_bytes));
            assert!(accepted_indices.iter().all(|&i| i < rows_per_layer));
            let rows = command_buffer.allocate_constant_from_slice(accepted_indices)?;
            let count = accepted_indices.len() as u32 * layer_count;
            let mut packed = command_buffer.allocate_scratch_for_shape(&[count, self.model_dim], self.data_type)?;
            kernel.encode(a, b, c, d, e, &rows, &mut packed, (row_bytes / 16) as u32, count, command_buffer);
            return Ok(packed);
        }

        // Treat the layer-major captures as a dense table and gather in [accepted token, layer] order.
        let mut stacked_features = command_buffer.allocate_scratch(target_features.len() * layer_bytes)?;
        for (layer_index, features) in target_features.iter().enumerate() {
            assert_eq!(features.size(), layer_bytes, "captured layers differ in row count");
            let start = layer_index * layer_bytes;
            command_buffer.encode_copy(features, stacked_features.subrange_mut(start..start + layer_bytes));
        }
        let gather_rows = accepted_indices.len() as u32 * layer_count;
        let mut row_ids = Vec::with_capacity(gather_rows as usize);
        for &row in accepted_indices {
            assert!(row < rows_per_layer, "accepted index out of feature bounds");
            row_ids.extend((0..layer_count).map(|layer| layer * rows_per_layer + row));
        }
        let row_ids = command_buffer.allocate_constant_from_slice(&row_ids)?;
        let mut packed_features =
            command_buffer.allocate_scratch_for_shape(&[gather_rows, self.model_dim], self.data_type)?;
        let no_buffer = None::<&B::GlobalGpuBuffer>;
        self.accepted_feature_lookup.encode(
            &row_ids,
            no_buffer,
            &stacked_features,
            no_buffer,
            no_buffer,
            no_buffer,
            no_buffer,
            no_buffer,
            no_buffer,
            no_buffer,
            &mut packed_features,
            gather_rows,
            layer_count * rows_per_layer,
            0,
            0,
            self.model_dim,
            1.0,
            command_buffer,
        );
        Ok(packed_features)
    }

    pub fn encode_draft(
        &self,
        target_embedding: &Embedding<B>,
        target_output_token: impl BufferRef<Backend = B>,
        batch_size: u32,
        readout_rows: Option<u32>,
        state: &mut DFlashState<B>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<DFlashOutput<B>, DFlashEncodeError<B>> {
        let command_buffer = &mut *command_buffer.debug_group("dflash draft");
        self.flush_pending(state, command_buffer)?;

        assert!(batch_size >= 2 && batch_size <= self.block_size, "batch size exceeds DFlash block size");
        assert!(
            state.context_length + batch_size <= self.max_context_length,
            "DFlash block positions exceed configured RoPE capacity"
        );

        let word_bytes = DataType::U32.size_in_bytes();
        assert_eq!(target_output_token.size(), word_bytes, "target output token must be a single u32");
        let mut token_ids = command_buffer
            .allocate_constant_from_slice(&vec![self.mask_token_id; batch_size as usize])
            .map_err(DFlashEncodeError::Backend)?;
        command_buffer.encode_copy(target_output_token, token_ids.subrange_mut(..word_bytes));

        let token_embeddings = target_embedding.encode_lookup(&token_ids, batch_size, command_buffer)?;

        let batch_topology = BatchTopology::flat(batch_size);

        let mut stream = ResidualStream::Single(token_embeddings);
        for (layer_index, (layer, mixer_state)) in self.layers.iter().zip(state.layer_states.iter_mut()).enumerate() {
            let command_buffer = &mut *command_buffer.debug_group(&format!("layer {layer_index}"));
            mixer_state.prepare(state.context_length, batch_size).map_err(DFlashEncodeError::Backend)?;
            stream = layer.encode(
                stream,
                None::<&B::ScratchBuffer>,
                &batch_topology,
                Some((MaybeMut::Mut(mixer_state.as_mut()), None)),
                command_buffer,
            )?;
        }

        let stream = stream.into_single().unwrap();

        let draft_hidden = self
            .output_norm
            .encode(&stream, 0, batch_size, None::<&mut B::ScratchBuffer>, command_buffer)
            .map_err(DFlashEncodeError::Backend)?;

        let row_bytes = size_for_shape(&[target_embedding.model_dim()], DataType::BF16);
        let lookahead_rows = Range::from(row_bytes..batch_size as usize * row_bytes);
        let mut lookahead_hidden =
            command_buffer.allocate_scratch(lookahead_rows.iter().len()).map_err(DFlashEncodeError::Backend)?;
        command_buffer.encode_copy(draft_hidden.subrange(lookahead_rows), &mut lookahead_hidden);
        // A draft that proposes from the readout's first stored rows reads only those (`readout_rows`).
        let (logits, logit_columns) = match readout_rows {
            Some(rows) => (
                target_embedding.encode_readout_physical_prefix(
                    &lookahead_hidden,
                    batch_size - 1,
                    rows,
                    command_buffer,
                )?,
                rows,
            ),
            None => (
                target_embedding.encode_readout(
                    &lookahead_hidden,
                    batch_size - 1,
                    self.vocab_size,
                    None::<&B::ScratchBuffer>,
                    false,
                    command_buffer,
                )?,
                self.vocab_size,
            ),
        };

        Ok(DFlashOutput {
            draft_hidden,
            logits,
            logit_columns,
        })
    }
}
