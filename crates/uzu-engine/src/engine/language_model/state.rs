use derive_more::Debug;
use thiserror::Error;

use crate::{
    backends::common::{Backend, CommandBuffer, CommandBufferEncoding, Context},
    encodable_block::{dflash::DFlashState, prefix::PrefixCopy, sampling::PRng, transformer::TransformerState},
    engine::language_model::LanguageModel,
};

struct Checkpoint<B: Backend> {
    data: B::GlobalGpuBuffer,
    size: usize,
    position: usize,
    pending: bool,
}

pub struct LanguageModelState<B: Backend> {
    prefix: Option<Checkpoint<B>>,
    pub(super) tokens: Vec<u64>,
    pub(super) prng: PRng,
    pub(super) transformer_state: TransformerState<B>,
    pub(super) speculator_state: Option<DFlashState<B>>,
    pub(super) spine: Option<crate::speculators::dspine2::History<B>>,
    pub(super) terminal_state: Option<DFlashState<B>>,
    pub(super) max_context_length: Option<u32>,
}

impl<B: Backend> LanguageModelState<B> {
    /// Rewind only on an exact token prefix in the same session. A fresh
    /// suffix is required: neither sampled output nor logits are cached.
    pub fn rewind_prefix(
        &mut self,
        prompt: &[u64],
    ) -> Option<usize> {
        let prefix = self.prefix.as_mut()?;
        let n = prefix.position;
        if prompt.len() <= n || !prompt.starts_with(self.tokens.get(..n)?) {
            return None;
        }
        // Stream initialization needs the shortened history (for repetition
        // penalties); the GPU restore runs on the next prefill command buffer.
        self.tokens.truncate(n);
        prefix.pending = true;
        Some(n)
    }

    pub(super) fn restore_prefix(
        &mut self,
        cb: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) {
        if let Some(saved) = self.prefix.as_mut().filter(|p| p.pending) {
            let mut copy = PrefixCopy::restore(&self.tokens, &saved.data, cb);
            assert!(copy.visit(
                &mut self.transformer_state,
                self.speculator_state.as_mut(),
                self.terminal_state.as_mut()
            ));
            if let Some(spine) = self.spine.as_mut() {
                copy.buffer(&mut spine.rows);
            }
            assert_eq!(copy.bytes(), saved.size);
            saved.pending = false;
        }
    }

    pub(super) fn save_prefix(
        &mut self,
        cb: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) {
        // Planning before the first copy excludes unsupported state and large
        // windows. Don't fail a generation for an optional cache allocation.
        let mut plan = PrefixCopy::measure(&self.tokens);
        if !plan.visit(&mut self.transformer_state, self.speculator_state.as_mut(), self.terminal_state.as_mut()) {
            return;
        }
        if let Some(spine) = self.spine.as_mut() {
            plan.buffer(&mut spine.rows);
        }
        let size = plan.bytes();
        if !(1..=128 * 1024 * 1024).contains(&size) {
            return;
        }
        if self.prefix.is_none() {
            let Ok(data) = cb.context().create_buffer_gpu(size) else {
                return;
            };
            self.prefix = Some(Checkpoint {
                data,
                size,
                position: 0,
                pending: false,
            });
        }
        let saved = self.prefix.as_mut().unwrap();
        if saved.size != size {
            return;
        }
        let mut copy = PrefixCopy::save(&self.tokens, &mut saved.data, cb);
        assert!(copy.visit(&mut self.transformer_state, self.speculator_state.as_mut(), self.terminal_state.as_mut()));
        if let Some(spine) = self.spine.as_mut() {
            copy.buffer(&mut spine.rows);
        }
        assert_eq!(copy.bytes(), size);
        saved.position = self.tokens.len();
    }

    pub fn tokens(&self) -> &[u64] {
        &self.tokens
    }

    pub fn set_sampling_seed(
        &mut self,
        sampling_seed: u64,
    ) {
        self.prng = PRng::new(sampling_seed);
    }
}

#[derive(Debug, Error)]
pub enum LanguageModelCreateEmptyStateError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Requested context length {requested} exceeds the model limit of {limit}")]
    ContextLengthExceeded {
        requested: u32,
        limit: u32,
    },
}

impl<B: Backend> LanguageModel<B> {
    pub fn create_empty_state(
        &self,
        requested_context_length: Option<u32>,
        sampling_seed: u64,
    ) -> Result<LanguageModelState<B>, LanguageModelCreateEmptyStateError<B>> {
        let model_limit = self.max_context_length();
        if let (Some(requested), Some(limit)) = (requested_context_length, model_limit)
            && requested > limit
        {
            return Err(LanguageModelCreateEmptyStateError::ContextLengthExceeded {
                requested,
                limit,
            });
        }

        let max_context_length = if self.drafting() {
            requested_context_length.or(model_limit)
        } else {
            requested_context_length
        };
        let tokens = Vec::new();

        let prng = PRng::new(sampling_seed);

        let transformer_state = self
            .decoder
            .create_empty_state(max_context_length, &self.engine.context)
            .map_err(LanguageModelCreateEmptyStateError::Backend)?;
        #[cfg(backend = "metal")]
        let transformer_state = {
            let mut state = transformer_state;
            if self.spine.is_some() {
                use crate::encodable_block::mixer::attention::AttentionState;
                for layer in [23, 27, 31, 35, 39] {
                    let attention = state.spine_mixer::<AttentionState<B>>(layer);
                    attention.indexer.as_mut().unwrap().keep_draft_blocks = true;
                }
            }
            state
        };

        let speculator_state = self
            .speculator
            .as_ref()
            .zip(max_context_length)
            .map(|(speculator, capacity)| speculator.empty_state(capacity))
            .transpose()
            .map_err(LanguageModelCreateEmptyStateError::Backend)?;

        let terminal_state = self
            .terminal
            .as_ref()
            .zip(max_context_length)
            .map(|(spec, capacity)| spec.empty_state(capacity))
            .transpose()
            .map_err(LanguageModelCreateEmptyStateError::Backend)?;
        Ok(LanguageModelState {
            prefix: None,
            spine: self
                .spine
                .as_ref()
                .map(|_| crate::speculators::dspine2::History::new(&*self.engine.context))
                .transpose()
                .map_err(LanguageModelCreateEmptyStateError::Backend)?,
            tokens,
            prng,
            transformer_state,
            speculator_state,
            terminal_state,
            max_context_length,
        })
    }
}

#[cfg(all(test, backend = "metal"))]
#[path = "../../../unit/engine/language_model/prefix_test.rs"]
mod prefix_test;
