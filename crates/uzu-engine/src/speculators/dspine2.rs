//! DSpine2-b8 v2 consumes the committed target state. The only private
//! history is the last five auxiliary inputs and two three-row boundaries.

use std::path::Path;

use super::dflash_tfm::{DFlashSpeculatorLoadError, DFlashTreeError, TreeProposal};
use crate::{
    backends::common::{Backend, BufferMut, BufferRef, CommandBuffer, CommandBufferEncoding, Context},
    config::dflash::TargetHiddenReduction,
    encodable_block::{
        embedding::Embedding,
        sampling::{PRng, SamplingMethod},
        transformer::{HiddenFeatureCapture, TransformerState},
    },
};

const ROW: usize = 2048 * 2;

/// Only specialize the opted-in hybrid's sampled pipelines. Read once at
/// construction, never in the per-token path. Single-route modes are for A/Bs.
pub(crate) fn c31_enabled(route: &str) -> bool {
    std::env::var_os("UZU_DSPINE2").is_some()
        && std::env::var("UZU_SPINE_INCO").as_deref() == Ok("1")
        && std::env::var("UZU_C31_TREE").is_ok_and(|mode| mode == "both" || mode == route)
}

pub(crate) fn capture() -> HiddenFeatureCapture<'static> {
    // Captures name the PREVIOUS step; the mixer inputs are 20,24,28,32,34,36,38.
    HiddenFeatureCapture {
        layer_indices: &[19, 23, 27, 31, 33, 35, 37],
        reduction: TargetHiddenReduction::NextLayerMix,
    }
}

pub struct History<B: Backend> {
    pub(crate) rows: B::GlobalGpuBuffer,
    initialized: bool,
}

impl<B: Backend> History<B> {
    pub(crate) fn new(context: &B::Context) -> Result<Self, B::Error> {
        Ok(Self {
            rows: context.create_buffer_gpu(11 * ROW)?,
            initialized: false,
        })
    }

    pub(crate) fn accept(
        &mut self,
        features: &[B::ScratchBuffer],
        indices: &[u32],
        cb: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), B::Error> {
        let Some(&last) = indices.last() else {
            return Ok(());
        };
        assert_eq!(features.len(), 7);
        let offset = last as usize * ROW;
        for (dest, src) in [0, 1, 2, 3, 5].into_iter().enumerate() {
            cb.encode_copy(
                features[src].subrange(offset..offset + ROW),
                self.rows.subrange_mut(dest * ROW..(dest + 1) * ROW),
            );
        }
        let n = indices.len().min(3);
        for (dest, src) in [(5, 4), (8, 6)] {
            let start = dest * ROW;
            if n < 3 {
                let keep = (3 - n) * ROW;
                // The two rows can overlap. Never issue an overlapping Metal copy.
                let mut saved = cb.allocate_scratch(keep)?;
                if !self.initialized {
                    cb.encode_fill(&mut saved, 0);
                } else {
                    cb.encode_copy(self.rows.subrange(start + n * ROW..start + 3 * ROW), &mut saved);
                }
                cb.encode_copy(&saved, self.rows.subrange_mut(start..start + keep));
            }
            for (j, &i) in indices.iter().rev().take(3).enumerate() {
                let off = i as usize * ROW;
                let to = start + (2 - j) * ROW;
                cb.encode_copy(features[src].subrange(off..off + ROW), self.rows.subrange_mut(to..to + ROW));
            }
        }
        self.initialized = true;
        Ok(())
    }
}

pub trait DSpine2<B: Backend>: Send + Sync + Sized {
    fn load(
        path: &Path,
        embedding: &Embedding<B>,
        context: &B::Context,
    ) -> impl Future<Output = Result<Self, DFlashSpeculatorLoadError<B>>> + Send;

    fn propose(
        &self,
        state: &mut TransformerState<B>,
        history: &History<B>,
        hidden: impl BufferRef<Backend = B>,
        root: impl BufferRef<Backend = B>,
        embedding: &Embedding<B>,
        sampling: &SamplingMethod,
        rng: &PRng,
        cb: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<TreeProposal<B>, DFlashTreeError<B>>;
}

impl<B: Backend> DSpine2<B> for () {
    async fn load(
        _: &Path,
        _: &Embedding<B>,
        _: &B::Context,
    ) -> Result<Self, DFlashSpeculatorLoadError<B>> {
        Err(DFlashSpeculatorLoadError::DSpine2("DSpine2 requires Metal".to_owned()))
    }

    fn propose(
        &self,
        _: &mut TransformerState<B>,
        _: &History<B>,
        _: impl BufferRef<Backend = B>,
        _: impl BufferRef<Backend = B>,
        _: &Embedding<B>,
        _: &SamplingMethod,
        _: &PRng,
        _: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<TreeProposal<B>, DFlashTreeError<B>> {
        unreachable!()
    }
}
