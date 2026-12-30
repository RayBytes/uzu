use crate::backends::{
    common::{
        Kernels, gpu_types::hadamard_order::HADAMARD_TRANSFORM_BLOCK_SIZE, kernel::tree_verify_blocks::TreeVerifyBlocks,
    },
    metal::{
        Metal,
        buffer::MetalBufferExt,
        gpu_types::{
            gemm::{
                gemm_tiling_output_elements, gemm_tiling_simdgroups_per_column, gemm_tiling_simdgroups_per_k,
                gemm_tiling_simdgroups_per_row,
            },
            matmul::{INTERLEAVED_ROWS_RELAYOUT_THREADS, MXU_TILED_PREPARE_THREADS},
        },
    },
};

const METAL_SIMD_SIZE: u32 = 32;

const _: () = {
    assert!(HADAMARD_TRANSFORM_BLOCK_SIZE == METAL_SIMD_SIZE);
};

mod attention;
mod dspine2;

// The DSpine2 profiles opt into the measured Mirai-M verifier schedule.
// Keep other launchers, including the C29 control, on their original kernels.
fn spine_verifier() -> bool {
    static ENABLED: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("UZU_SPINE_VERIFY").as_deref() == Ok("1"));
    *ENABLED
}
mod gated_residual;
pub mod gdn;
mod indexer;
pub mod matmul;
mod moe;
mod radix_top_k_small;

include!(concat!(env!("OUT_DIR"), "/metal.rs"));

pub struct MetalKernels;

impl Kernels for MetalKernels {
    type Backend = Metal;

    autogen_kernels!();
    type AttentionKernel = attention::AttentionMetalKernel;
    type IndexerKernel = indexer::IndexerMetalKernel;
    type DeltaNetChunkedPrefill = gdn::chunked::MetalDeltaNetChunkedPrefill;
    type DeltaNetTreeVerify = TreeVerifyBlocks<Metal>;
    type MatmulKernel = matmul::MatmulMetalKernel;
    type GatedResidualReadKernel = gated_residual::MetalGatedResidualReadKernel;
    type MoeKernel = moe::MetalMoeKernel;
    type RadixTopKSmall = radix_top_k_small::MetalRadixTopKSmall;
    type DSpine2 = dspine2::MetalDSpine2;
}

#[cfg(test)]
#[path = "../../../../unit/backends/metal/kernel/moe_bench.rs"]
mod moe_bench;
