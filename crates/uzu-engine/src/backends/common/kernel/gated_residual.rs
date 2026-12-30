use crate::backends::common::{
    Backend, BufferMut, BufferRef,
    gpu_types::gated_residual::{GatedResidualReadWeights, GatedResidualWeightsFormat},
};

pub struct GatedResidualPendingWrite<G, U> {
    pub write_gates: G,
    pub update: U,
}

pub trait GatedResidualReadKernel<B: Backend>: Sized + Send + Sync {
    const AVAILABLE: bool = true;

    fn new(
        context: &B::Context,
        model_dim: u32,
        stream_count: u32,
        low_rank_dim: u32,
        norm_epsilon: f32,
        norm_scale_offset: f32,
        has_write_gate: bool,
        has_output_rht: bool,
        weights_format: GatedResidualWeightsFormat,
    ) -> Result<Self, B::Error>;

    fn prepare_weights(
        &self,
        _down_weights: &mut B::GlobalGpuBuffer,
        _up_weights: &mut B::GlobalGpuBuffer,
        _context: &B::Context,
    ) -> impl Future<Output = Result<(), B::Error>> + Send {
        std::future::ready(Ok(()))
    }

    fn encode(
        &self,
        stream: impl BufferMut<Backend = B>,
        pending_write: Option<GatedResidualPendingWrite<impl BufferRef<Backend = B>, impl BufferRef<Backend = B>>>,
        batch_dim: u32,
        weights: GatedResidualReadWeights<'_, B>,
        output: &mut B::ScratchBuffer,
        write_gates: Option<&mut B::ScratchBuffer>,
        command_buffer: &mut <B::CommandBuffer as crate::backends::common::CommandBuffer>::Encoding,
    ) -> Result<(), B::Error>;
}

#[cfg(any(backend = "vulkan", backend = "webgpu"))]
impl<B: Backend> GatedResidualReadKernel<B> for super::Unsupported<B> {
    const AVAILABLE: bool = false;

    fn new(
        _: &B::Context, _: u32, _: u32, _: u32, _: f32, _: f32, _: bool, _: bool,
        _: GatedResidualWeightsFormat,
    ) -> Result<Self, B::Error> {
        unreachable!()
    }

    fn encode(
        &self,
        _: impl BufferMut<Backend = B>,
        _: Option<GatedResidualPendingWrite<impl BufferRef<Backend = B>, impl BufferRef<Backend = B>>>,
        _: u32,
        _: GatedResidualReadWeights<'_, B>,
        _: &mut B::ScratchBuffer,
        _: Option<&mut B::ScratchBuffer>,
        _: &mut <B::CommandBuffer as crate::backends::common::CommandBuffer>::Encoding,
    ) -> Result<(), B::Error> {
        match self.never {}
    }
}
