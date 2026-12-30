//! In-memory checkpoint of the mutable part of a single text prefix.
//! The same traversal sizes, saves, and restores one contiguous GPU buffer.
//! Full attention keys/values are append-only, so they never need copying.

use std::any::Any;

use super::mixer::{MixerState, attention::AttentionState, delta_net::DeltaNetState};
use crate::backends::common::{Backend, Buffer, BufferMut, BufferRef, CommandBuffer, CommandBufferEncoding, GpuBuffer};

type Encoding<B> = <<B as Backend>::CommandBuffer as CommandBuffer>::Encoding;

enum Direction<'a, B: Backend> {
    Size,
    Save(&'a mut B::GlobalGpuBuffer, &'a mut Encoding<B>),
    Restore(&'a B::GlobalGpuBuffer, &'a mut Encoding<B>),
}

pub(crate) struct PrefixCopy<'a, B: Backend> {
    pub(crate) tokens: &'a [u64],
    direction: Direction<'a, B>,
    offset: usize,
}

impl<'a, B: Backend> PrefixCopy<'a, B> {
    pub(crate) fn measure(tokens: &'a [u64]) -> Self {
        Self {
            tokens,
            direction: Direction::Size,
            offset: 0,
        }
    }

    pub(crate) fn save(
        tokens: &'a [u64],
        buf: &'a mut B::GlobalGpuBuffer,
        cb: &'a mut Encoding<B>,
    ) -> Self {
        Self {
            tokens,
            direction: Direction::Save(buf, cb),
            offset: 0,
        }
    }

    pub(crate) fn restore(
        tokens: &'a [u64],
        buf: &'a B::GlobalGpuBuffer,
        cb: &'a mut Encoding<B>,
    ) -> Self {
        Self {
            tokens,
            direction: Direction::Restore(buf, cb),
            offset: 0,
        }
    }

    pub(crate) fn restoring(&self) -> bool {
        matches!(self.direction, Direction::Restore(..))
    }

    pub(crate) fn len(&self) -> u32 {
        self.tokens.len() as u32
    }

    pub(crate) fn bytes(&self) -> usize {
        self.offset
    }

    pub(crate) fn buffer(
        &mut self,
        buf: &mut B::GlobalGpuBuffer,
    ) {
        let n = Buffer::size(&*buf);
        self.rows(buf, n);
    }

    pub(crate) fn rows(
        &mut self,
        buf: &mut dyn GpuBuffer<Backend = B>,
        size: usize,
    ) {
        let offset = self.offset.next_multiple_of(256);
        self.offset = offset + size;
        match &mut self.direction {
            Direction::Size => (),
            Direction::Save(dst, cb) => {
                cb.encode_copy((&*buf).subrange(..size), (&mut **dst).subrange_mut(offset..self.offset))
            },
            Direction::Restore(src, cb) => {
                cb.encode_copy((*src).subrange(offset..self.offset), buf.subrange_mut(..size))
            },
        }
    }

    pub(crate) fn visit(
        &mut self,
        target: &mut super::transformer::TransformerState<B>,
        draft: Option<&mut super::dflash::DFlashState<B>>,
        secondary: Option<&mut super::dflash::DFlashState<B>>,
    ) -> bool {
        target.copy_prefix(self)
            && draft.is_none_or(|s| s.copy_prefix(self))
            && secondary.is_none_or(|s| s.copy_prefix(self))
    }

    pub(crate) fn mixer(
        &mut self,
        state: &mut dyn MixerState<B>,
    ) -> bool {
        let state = state as &mut dyn Any;
        if let Some(s) = state.downcast_mut::<DeltaNetState<B>>() {
            s.copy_prefix(self)
        } else if let Some(s) = state.downcast_mut::<AttentionState<B>>() {
            s.copy_prefix(self)
        } else {
            // Never restore a partially supported decoder.
            false
        }
    }
}
