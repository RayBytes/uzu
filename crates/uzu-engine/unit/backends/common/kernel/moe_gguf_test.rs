use half::f16;

use super::*;
use crate::backends::metal::Metal;

// Encode deterministic matrices rather than testing a second implementation
// of the loader. Keep the original floats for an independent SwiGLU reference.
fn matrix(
    rng: &mut SmallRng,
    n: usize,
    bits: u32,
) -> (Vec<u8>, Vec<f32>) {
    let mut packed = Vec::new();
    let mut plain = Vec::new();
    let mut put = |v| plain.push(f16::from_f32(v).to_f32());
    for _ in 0..n / 256 {
        if bits == 8 {
            for _ in 0..8 {
                let d = 1.0 / 2048.0;
                packed.extend(f16::from_f32(d).to_le_bytes());
                for _ in 0..32 {
                    let q = rng.random::<i8>();
                    packed.push(q as u8);
                    put(q as f32 * d);
                }
            }
        } else if bits == 5 {
            let mut b = [0u8; 176];
            let d = 1.0 / 8192.0;
            b[0..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
            b[2..4].copy_from_slice(&f16::from_f32(d * 16.0).to_le_bytes());
            for g in 0..8 {
                let s: u8 = rng.random_range(1..63);
                let m: u8 = s + 1;
                if g < 4 {
                    b[4 + g] = s;
                    b[8 + g] = m;
                } else {
                    b[g] |= (s / 16) << 6;
                    b[4 + g] |= (m / 16) << 6;
                    b[8 + g] = (s & 15) | (m << 4);
                }
                for j in 0..32 {
                    let q: u8 = rng.random_range(0..32);
                    b[48 + g / 2 * 32 + j] |= (q & 15) << (g % 2 * 4);
                    b[16 + j] |= (q >> 4) << g;
                    put(d * (s as f32 * q as f32 - 16.0 * m as f32));
                }
            }
            packed.extend(b);
        } else {
            let mut b = [0u8; 210];
            let d = -1.0 / 32768.0;
            b[208..].copy_from_slice(&f16::from_f32(d).to_le_bytes());
            for g in 0..16 {
                let scale = rng.random::<i8>();
                b[192 + g] = scale as u8;
                for j in g * 16..g * 16 + 16 {
                    let q: u8 = rng.random_range(0..64);
                    b[j / 128 * 64 + j % 64] |= (q & 15) << (j / 64 % 2 * 4);
                    b[128 + j / 128 * 32 + j % 32] |= (q >> 4) << (j / 32 % 4 * 2);
                    put(d * scale as f32 * (q as f32 - 32.0));
                }
            }
            packed.extend(b);
        }
    }
    (packed, plain)
}

struct Plain(Vec<f32>, Vec<f32>, Vec<f32>);

fn experts(
    rng: &mut SmallRng,
    n: usize,
    up: u32,
    down: u32,
) -> (ExpertData, Plain) {
    let (up_weights, u) = matrix(rng, n, up);
    let (gate_weights, g) = matrix(rng, n, up);
    let (down_weights, d) = matrix(rng, n, down);
    let params = |scales| ProjectionParameters {
        scales,
        zero_points: None,
        global_scales: None,
    };
    (
        ExpertData {
            up_weights,
            up_params: params(gate_weights),
            down_weights,
            down_params: params(vec![0; 4]),
        },
        Plain(u, g, d),
    )
}

impl Plain {
    fn forward(
        &self,
        expert: usize,
        x: &[f32],
        hidden: usize,
    ) -> Vec<f32> {
        let apply = |weights: &[f32], a: &[f32]| {
            let n = x.len() * hidden;
            weights[expert * n..(expert + 1) * n]
                .chunks_exact(a.len())
                .map(|row| row.iter().zip(a).map(|(w, v)| w * v).sum::<f32>())
                .collect::<Vec<_>>()
        };
        let h = apply(&self.0, x)
            .into_iter()
            .zip(apply(&self.1, x))
            .map(|(u, g)| bf16::from_f32(u * g / (1.0 + (-g).exp())).to_f32())
            .collect::<Vec<_>>();
        apply(&self.2, &h)
    }
}

#[uzu_test]
fn test_gguf_q5_k_m() {
    let context = create_context::<Metal>();
    if !context.supports_mxu {
        return;
    }
    let mut rng = SmallRng::seed_from_u64(3026);
    const M: usize = 512;
    const H: usize = 256;
    for (bits, format) in [(5, MoeExpertFormat::GgufQ5K), (6, MoeExpertFormat::GgufQ6K)] {
        let (routed, r) = experts(&mut rng, M * H * 2, 5, bits);
        let (shared, s) = experts(&mut rng, M * H, 8, 8);
        let mut data = MoeTestData {
            input: Vec::new(),
            router_weights: vec![bf16::ZERO; 2 * M],
            gate: Some(vec![bf16::ZERO; M]),
            router_bias: None,
            expert_bias: None,
            routed,
            shared: Some(shared),
            up_output_signs: vec![1; 2 * H],
            down_input_signs: vec![1; H],
            down_output_signs: vec![1; M],
            input_signs: None,
        };
        data.router_weights[0] = bf16::ONE;
        data.router_weights[M] = -bf16::ONE;
        for batch in [1, 2, 4, 5, 8, 16, 33, 65] {
            let case = MoeCase {
                model_dim: M as u32,
                hidden_dim: H as u32,
                num_shared_experts: 1,
                num_routed_total_experts: 2,
                num_routed_active_experts: 1,
                has_shared_gate: true,
                has_router_bias: false,
                routing_mode: MoeRoutingMode::Softmax,
                weight_scale: 1.0,
                activation: MoeExpertActivation::SWIGLU,
                expert_format: format,
                batch_dim: batch,
                seed: 0,
            };
            data.input = rand_bf16(&mut rng, batch as usize * M, 1.0);
            let actual = run_moe_backend::<Metal>(&context, &case, &data).unwrap().0;
            for (x, got) in data.input.chunks_exact(M).zip(actual.chunks_exact(M)) {
                let x = x.iter().map(|v| v.to_f32()).collect::<Vec<_>>();
                let a = r.forward((x[0] < 0.0) as usize, &x, H);
                let b = s.forward(0, &x, H);
                let (mut err, mut norm) = (0.0f32, 0.0f32);
                for i in 0..M {
                    let want = a[i] + 0.5 * b[i];
                    err += (got[i].to_f32() - want).powi(2);
                    norm += want * want;
                }
                let rel = (err / norm).sqrt();
                assert!(rel < 0.01, "{format:?} batch {batch}: relative L2 error {rel}");
            }
        }
    }
}
