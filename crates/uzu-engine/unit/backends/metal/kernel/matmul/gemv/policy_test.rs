use uzu_engine_macros::uzu_test;

use super::GemvTile;
use crate::{
    backends::{common::kernel::matmul::MatmulShape, metal::gpu_types::gemm::GemmBLayout},
    tests::matmul::quantized_matmul_shape as shape,
};

#[uzu_test]
fn residual_injection_keeps_k_partition() {
    let tile = super::fp_tile(8, 4, 8192, true, false, true);
    assert_eq!((tile.input_row_tile, tile.output_row_tile(), tile.k_split), (1, 1, 8));
    for (m, n, k) in [(8, 4, 1024), (8, 256, 8192), (16, 4, 8192)] {
        assert_eq!(super::fp_tile(m, n, k, true, false, true).input_row_tile, 4);
    }
}

#[uzu_test]
fn residual_injection_matches_batched_gemv() {
    compare_injection(false);
}

#[uzu_test]
#[ignore]
fn measure_residual_injection() {
    compare_injection(true);
}

fn compare_injection(timing: bool) {
    use futures::executor::block_on;
    use half::bf16;

    use super::super::kernel::{GemvKernel, GemvSpecialization};
    use crate::{
        backends::{
            common::{
                Backend, CommandBufferCompleted, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending,
                Context,
                kernel::matmul::{MatmulA, MatmulArguments, MatmulB, MatmulDOps, MatmulGather, MatmulOutput},
            },
            metal::{Metal, context::MetalContext},
        },
        data_type::DataType::BF16,
        tests::helpers::{buffer_to_vec, create_buffer, create_buffer_with_data},
    };
    let context = block_on(MetalContext::new()).unwrap();
    let mut kernel = GemvKernel::new(BF16, BF16, BF16);
    let mut rng = 17_u32;
    let mut data = |len| {
        (0..len)
            .map(|_| {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                bf16::from_f32((rng as i32) as f32 / i32::MAX as f32)
            })
            .collect::<Vec<_>>()
    };
    let a = create_buffer_with_data::<Metal, bf16>(&context, &data(8 * 8192));
    let b = create_buffer_with_data::<Metal, bf16>(&context, &data(4 * 8192));
    let old = super::fp_tile(8, 4, 8192, true, false, false);
    assert_eq!((old.input_row_tile, old.output_row_tile(), old.k_split), (4, 4, 8));
    let new = super::fp_tile(8, 4, 8192, true, false, true);
    let mut times = [Vec::new(), Vec::new()];
    let mut expected = None;
    let reps = if timing {
        128
    } else {
        1
    };
    for step in 0..if timing {
        44
    } else {
        2
    } {
        let arm = usize::from(matches!(step % 4, 1 | 2));
        let mut out = create_buffer::<Metal, bf16>(&context, 32);
        let mut cb = context.create_command_buffer(None, None).unwrap();
        cb.encode_fill(&mut out, 0);
        for _ in 0..reps {
            let args = MatmulArguments::<Metal, _, _, _, _> {
                a: MatmulA::full_precision(&a),
                b: MatmulB::full_precision(&b),
                b_leading_dimension: None,
                b_transpose: true,
                output: MatmulOutput::new(&mut out, MatmulDOps::none()),
                gather: None::<MatmulGather<&<Metal as Backend>::GlobalGpuBuffer>>,
                m: 8,
                n: 4,
                k: 8192,
            };
            let spec = GemvSpecialization::select_tile(
                &MatmulShape::from_arguments(&args),
                GemmBLayout::RowMajor,
                [old, new][arm],
            )
            .unwrap();
            kernel.encode(args, spec, &mut cb).unwrap();
        }
        let done = block_on(cb.end_encoding().submit().wait_until_completed()).unwrap();
        let values = buffer_to_vec::<Metal, u16>(&context, &out);
        assert!(values.iter().any(|&v| v != 0));
        assert_eq!(expected.get_or_insert_with(|| values.clone()), &values);
        if step >= 4 {
            times[arm].push(done.gpu_execution_time().unwrap().as_secs_f64() * 1e6 / f64::from(reps));
        }
    }
    if timing {
        let [a, b] = times.map(|mut v| {
            v.sort_by(f64::total_cmp);
            (v[9] + v[10]) * 0.5
        });
        eprintln!("Injection median us {a:.2} -> {b:.2}");
    }
}

#[uzu_test]
fn gathered_group_major_is_a_gemv_route() {
    // Gathered readout has no GEMM implementation, so group-major gathered rows must stay on GEMV.
    let mut shape: MatmulShape = shape(1, 8192, 4096, 4, 32);
    shape.gathered = true;
    let tile = GemvTile::quantized(8, 4, 1, 32, 2);
    assert!(super::super::kernel::GemvSpecialization::select_tile(&shape, GemmBLayout::RowMajor, tile).is_some());
}
