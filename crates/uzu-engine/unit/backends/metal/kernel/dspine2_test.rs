use futures::executor::block_on;
use half::bf16;
use uzu_engine_macros::uzu_test;

use super::*;
use crate::{
    backends::common::{CommandBufferExecutable, CommandBufferPending},
    tests::{helpers::create_buffer_with_data, util::shared_metal_context},
};

#[uzu_test]
fn dspine2_committed_boundary() {
    let c = shared_metal_context();
    let mut cb = c.create_command_buffer(None, None).unwrap();
    let mut history = History::<Metal>::new(&c).unwrap();
    for (pass, indices) in [&[0][..], &[0, 3], &[1, 2, 5, 6], &[4]].into_iter().enumerate() {
        let inputs = (0..7)
            .map(|layer| {
                let mut x = cb.allocate_scratch(8 * ROW).unwrap();
                for row in 0..8 {
                    let v = (pass * 56 + layer * 8 + row + 1) as u8;
                    cb.encode_fill(x.subrange_mut(row * ROW..(row + 1) * ROW), v);
                }
                x
            })
            .collect::<Vec<_>>();
        history.accept(&inputs, indices, &mut cb).unwrap();
        let dst = c.create_buffer_gpu(11 * ROW).unwrap();
        let mut snapshot = dst;
        cb.encode_copy(&history.rows, &mut snapshot);
        block_on(cb.end_encoding().submit().wait_until_completed()).unwrap();
        let rows = block_on(c.copyout::<u8>(&snapshot)).unwrap();
        let expected = [[0, 0, 1], [1, 57, 60], [115, 118, 119], [118, 119, 173]][pass];
        for (offset, layer) in [(5, 4), (8, 6)] {
            for j in 0..3 {
                let value = if expected[j] == 0 {
                    0
                } else {
                    expected[j] + layer * 8
                };
                assert!(rows[(j + offset) * ROW..(j + offset + 1) * ROW].iter().all(|&v| v == value));
            }
        }
        for (j, layer) in [0, 1, 2, 3, 5].into_iter().enumerate() {
            assert_eq!(rows[j * ROW], expected[2] + layer * 8);
        }
        cb = c.create_command_buffer(None, None).unwrap();
    }
}

#[uzu_test]
fn dspine2_scan_matches_recurrence() {
    let c = shared_metal_context();
    for update in [false, true] {
        let scan = SpineGdnScanMetalKernel::new(&c, update).unwrap();
        let state = (0..4096 * 128).map(|i| (i % 41) as f32 * 0.002 - 0.04).collect::<Vec<_>>();
        let stride = if update {
            8192
        } else {
            2048
        };
        let qkv = (0..stride * 7).map(|i| ((i * 19) % 79) as f32 * 0.003 - 0.1).collect::<Vec<_>>();
        let z = (0..4160 * 7).map(|i| bf16::from_f32((i % 5) as f32 * 0.25)).collect::<Vec<_>>();
        let d = (0..64)
            .map(|i| {
                if i < 32 {
                    -0.2f32
                } else {
                    -1.0
                }
            })
            .collect::<Vec<_>>();
        let s = create_buffer_with_data::<Metal, _>(&c, &state);
        let q = create_buffer_with_data::<Metal, _>(&c, &qkv);
        let zab = create_buffer_with_data::<Metal, _>(&c, &z);
        let decay = create_buffer_with_data::<Metal, _>(&c, &d);
        let mut y = c.create_buffer_gpu(4096 * 7 * 4).unwrap();
        let mut cb = c.create_command_buffer(None, None).unwrap();
        scan.encode(&s, &q, &zab, &decay, &mut y, &mut cb);
        block_on(cb.end_encoding().submit().wait_until_completed()).unwrap();
        let out = block_on(c.copyout::<f32>(&y)).unwrap();
        let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f32>();
        for channel in (0..4096).step_by(31) {
            let mut s = state[128 * channel..128 * (channel + 1)].to_vec();
            let head = channel / 128;
            for i in 0..7 {
                let off = i * stride + (head / 2) * 128;
                if update {
                    let k = &qkv[off + 2048..off + 2176];
                    let a = z[i * 4160 + 4096 + head].to_f32() + d[head + 32];
                    let decay = (d[head] * (1.0 + a.exp()).ln()).exp();
                    let beta = 1. / (1. + (-z[i * 4160 + 4128 + head].to_f32()).exp());
                    s.iter_mut().for_each(|v| *v *= decay);
                    let delta = (qkv[i * stride + 4096 + channel] - dot(&s, k)) * beta;
                    s.iter_mut().zip(k).for_each(|(v, kk)| *v += delta * kk);
                }
                let expected = dot(&s, &qkv[off..off + 128]) / 128f32.sqrt();
                assert!((out[i * 4096 + channel] - expected).abs() < 1e-5);
            }
        }
        assert_eq!(&block_on(c.copyout::<f32>(&s)).unwrap()[..], &state[..]);
    }
}

#[uzu_test]
fn dspine2_tree_is_preorder_with_depth_seeds() {
    let c = shared_metal_context();
    let mut cb = c.create_command_buffer(None, None).unwrap();
    let tree = SpineTreeMetalKernel::new(&c, true, false).unwrap();
    let parents = create_buffer_with_data::<Metal, _>(&c, &[7u32, 9, 8, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29]);
    let choices = (0..20u32)
        .flat_map(|i| (0..4u32).flat_map(move |j| [8 + i * 4 + j, (-0.3f32 - (j as f32) * 0.25).to_bits()]))
        .collect::<Vec<_>>();
    let choices = create_buffer_with_data::<Metal, _>(&c, &choices);
    let depths = cb.allocate_constant_from_slice(&[100u64, 101, 102, 103, 104, 105, 106, 107]).unwrap();
    let mut nodes = c.create_buffer_gpu(16 * 16).unwrap();
    let mut tokens = c.create_buffer_gpu(16 * 4).unwrap();
    let mut seeds = c.create_buffer_gpu(16 * 8).unwrap();
    tree.encode(&parents, &choices, &depths, &mut nodes, &mut tokens, Some(&mut seeds), 2, 13, 16, -0.9, 0., &mut cb);
    drop(depths);
    block_on(cb.end_encoding().submit().wait_until_completed()).unwrap();
    let nodes = block_on(c.copyout::<TrieNode>(&nodes)).unwrap();
    let seeds = block_on(c.copyout::<u64>(&seeds)).unwrap();
    let tokens = block_on(c.copyout::<u32>(&tokens)).unwrap();
    let count = (nodes[0].trie_end + 1) as usize;
    assert!((4..16).contains(&count));
    assert_eq!(tokens[0], 7);
    assert_eq!(tokens[1], 8);
    assert_eq!(tokens[2], 16);
    for (i, node) in nodes.iter().enumerate() {
        if i >= count {
            assert_eq!(node.trie_start, u32::MAX);
            assert_eq!(seeds[i], 0);
            continue;
        }
        assert_eq!(node.trie_start, i as u32);
        assert_eq!(seeds[i], 100 + u64::from(node.height));
        if i > 0 {
            assert!((0..i as i32).contains(&node.parent));
            let parent = nodes[node.parent as usize];
            assert!(node.trie_end <= parent.trie_end);
            assert_eq!(node.height, parent.height + 1);
        }
    }
}

#[uzu_test]
fn c31_dspine2_replaces_a_leaf_with_a_shared_token_at_a_different_depth() {
    let c = shared_metal_context();
    let parents =
        create_buffer_with_data::<Metal, _>(&c, &[111u32, 201, 203, 0, 202, 205, 0, 204, 0, 0, 206, 0, 207, 0, 0, 0]);
    let mut choices = [[0u32, (-30f32).to_bits()]; 23 * 4];
    for (row, slot, token, probability) in [
        (0, 0, 201, 0.62f32),
        (0, 1, 203, 0.32),
        (1, 0, 202, 0.46 / 0.62),
        (2, 0, 205, 0.23 / 0.32),
        (4, 0, 204, 0.29 / 0.46),
        (7, 0, 206, 0.18 / 0.29),
        (10, 0, 207, 0.14 / 0.18),
        (5, 0, 204, 0.138 / 0.23),
    ] {
        choices[row * 4 + slot] = [token, probability.ln().to_bits()];
    }
    let choices = create_buffer_with_data::<Metal, _>(&c, choices.as_flattened());
    for enabled in [false, true] {
        let mut cb = c.create_command_buffer(None, None).unwrap();
        let tree = SpineTreeMetalKernel::new(&c, true, enabled).unwrap();
        let depths = cb.allocate_constant_from_slice(&[100u64, 101, 102, 103, 104, 105, 106, 107]).unwrap();
        let mut nodes = c.create_buffer_gpu(8 * 16).unwrap();
        let mut tokens = c.create_buffer_gpu(8 * 4).unwrap();
        let mut seeds = c.create_buffer_gpu(8 * 8).unwrap();
        tree.encode(
            &parents,
            &choices,
            &depths,
            &mut nodes,
            &mut tokens,
            Some(&mut seeds),
            0,
            16,
            8,
            0.105f32.ln(),
            0.,
            &mut cb,
        );
        drop(depths);
        block_on(cb.end_encoding().submit().wait_until_completed()).unwrap();
        let nodes = block_on(c.copyout::<TrieNode>(&nodes)).unwrap();
        let tokens = block_on(c.copyout::<u32>(&tokens)).unwrap();
        let seeds = block_on(c.copyout::<u64>(&seeds)).unwrap();
        if enabled {
            assert_eq!(&tokens[..], &[111, 201, 202, 204, 206, 203, 205, 204]);
            assert_eq!(&seeds[..], &[100, 101, 102, 103, 104, 101, 102, 103]);
            assert_eq!(nodes.iter().map(|r| r.parent).collect::<Vec<_>>(), [-1, 0, 1, 2, 3, 0, 5, 6]);
            assert_eq!(nodes.iter().map(|r| r.trie_end).collect::<Vec<_>>(), [7, 4, 4, 4, 4, 7, 7, 7]);
        } else {
            assert_eq!(&tokens[..], &[111, 201, 202, 204, 206, 207, 203, 205]);
        }
    }
}

#[uzu_test]
fn dspine2_packed_tail_uses_the_selected_parent() {
    let c = shared_metal_context();
    let mut cb = c.create_command_buffer(None, None).unwrap();
    let pick = SpineParentsMetalKernel::new(&c).unwrap();
    let rank = SpineChoicesMetalKernel::new(&c).unwrap();
    let confidence = SpineConfidenceMetalKernel::new(&c).unwrap();
    let tree = SpineTreeMetalKernel::new(&c, false, false).unwrap();
    let ids = create_buffer_with_data::<Metal, _>(&c, &(0..7 * 64u32).collect::<Vec<_>>());
    let vocab = create_buffer_with_data::<Metal, _>(&c, &(4000..4000 + 7 * 64u32).collect::<Vec<_>>());
    let root = create_buffer_with_data::<Metal, _>(&c, &[17u32]);
    let logits = (0..7 * 64).map(|j| -(j % 64) as f32).collect::<Vec<_>>();
    let logits = create_buffer_with_data::<Metal, _>(&c, &logits);
    // Alternate the selected predecessor. Only that conditional, not
    // the marginal or the first conditional, leads to the expected child.
    let widths = [3, 3, 3, 2, 2, 2];
    let mut z = vec![-16f32; 16 * 64];
    let mut expected = vec![17u32];
    let mut start = 1;
    let mut slot = 0;
    for depth in 0..7 {
        let next = if depth == 6 {
            39
        } else {
            widths[depth] - 1
        };
        z[slot * 64 + next] = 4.;
        expected.push(4000 + (depth * 64 + next) as u32);
        if depth < 6 {
            slot = start + next;
            start += widths[depth];
        }
    }
    let z = create_buffer_with_data::<Metal, _>(&c, &z);
    let seeds = cb.allocate_constant_from_slice(&[0u64; 8]).unwrap();
    let mut parents = c.create_buffer_gpu(16 * 4).unwrap();
    let mut choices = c.create_buffer_gpu(23 * 4 * 8).unwrap();
    let mut learned = c.create_buffer_gpu(23 * 4 * 8).unwrap();
    let mut stochastic = c.create_buffer_gpu(23 * 4 * 8).unwrap();
    let mut nodes = c.create_buffer_gpu(8 * 16).unwrap();
    let mut tokens = c.create_buffer_gpu(8 * 4).unwrap();
    pick.encode(&ids, &logits, &vocab, &root, &seeds, &mut parents, 0, 64, 0., &mut cb);
    rank.encode(&ids, &logits, &z, &vocab, &seeds, &mut choices, 0, 64, 16, 0., 0., 4., 1., 1., &mut cb);
    confidence.encode(&ids, &logits, &z, &vocab, &seeds, &mut learned, 0, 16, 0., 0.08, 4.5, 0.78, &mut cb);
    confidence.encode(&ids, &logits, &z, &vocab, &seeds, &mut stochastic, 0, 16, 0.85, 0.08, 4.5, 0.78, &mut cb);
    tree.encode(&parents, &choices, &seeds, &mut nodes, &mut tokens, None::<&mut Global>, 0, 16, 8, -3., 0., &mut cb);
    drop(seeds);
    block_on(cb.end_encoding().submit().wait_until_completed()).unwrap();
    assert_eq!(&block_on(c.copyout::<u32>(&tokens)).unwrap()[..], expected.as_slice());
    let learned = block_on(c.copyout::<u32>(&learned)).unwrap();
    let stochastic = block_on(c.copyout::<u32>(&stochastic)).unwrap();
    // Reference from the PyTorch calibrator, using zero Philox keys.
    // Cover both halves of the 64-wide gather, marginal fallback, and
    // a noisy row where the best unperturbed token is not the winner.
    for (output, row, ids, log_p) in [
        (&learned, 15, [4423, 4386, 4385, 4384], [-1.073486, -5.211464, -5.218062, -5.224616]),
        (&learned, 17, [4064, 4065, 4066, 4067], [-1.843476, -2.147574, -2.532257, -2.998177]),
        (&stochastic, 7, [4195, 4192, 4193, 4194], [-3.206567, -3.238039, -3.949479, -5.578794]),
        (&stochastic, 15, [4423, 4388, 4385, 4386], [-1.009075, -4.804634, -4.821746, -4.967220]),
        (&stochastic, 22, [4385, 4384, 4386, 4387], [-2.335342, -2.520370, -2.762314, -3.379571]),
    ] {
        for i in 0..4 {
            let offset = row * 8 + 2 * i;
            assert_eq!(output[offset], ids[i]);
            let lp = f32::from_bits(output[offset + 1]);
            assert!((lp - log_p[i]).abs() < 0.001, "row {row}, child {i}: {lp}");
        }
    }
    for row in learned.chunks_exact(8) {
        let mut sum = 0.;
        let mut prev = 0.;
        for i in 0..4 {
            assert!((4000..4448).contains(&row[i * 2]));
            assert!((0..i).all(|j| row[i * 2] != row[j * 2]));
            let p = f32::from_bits(row[i * 2 + 1]);
            assert!(p.is_finite() && p <= prev);
            prev = p;
            sum += p.exp();
        }
        assert!(sum > 0. && sum <= 1.00001);
    }
}

#[uzu_test]
fn dspine2_sparse_blocks_do_not_expose_future_rows() {
    let c = shared_metal_context();
    let blocks = SpineBlocksMetalKernel::new(&c).unwrap();
    let picked = (0..384u32).rev().collect::<Vec<_>>();
    let ids = create_buffer_with_data::<Metal, _>(&c, &picked);
    for pos in [2052u32, 2055, 4097, 32766] {
        let mut cb = c.create_command_buffer(None, None).unwrap();
        let stride = 520;
        let mut out = c.create_buffer_gpu(7 * (stride + 4) * 4).unwrap();
        blocks.encode(&ids, &mut out, pos, 384, stride as u32, 512, &mut cb);
        block_on(cb.end_encoding().submit().wait_until_completed()).unwrap();
        let actual = block_on(c.copyout::<u32>(&out)).unwrap();
        for row in 0..7 {
            let end = pos + row as u32 + 1;
            let local = (pos - 512) / 4..end / 4;
            let expected = picked.iter().copied().chain(local).collect::<Vec<_>>();
            let row_ids = &actual[row * stride..(row + 1) * stride];
            assert_eq!(&row_ids[..expected.len()], expected.as_slice());
            assert!(row_ids[expected.len()..].iter().all(|&id| id == u32::MAX));
            let tail = &actual[7 * stride + 4 * row..7 * stride + 4 * (row + 1)];
            assert!(tail.iter().copied().eq(end - 4..end));
        }
    }
}

#[uzu_test]
fn dspine2_reuse_ignores_local_and_rejected_block_ids() {
    let c = shared_metal_context();
    let blocks = SpineBlocksMetalKernel::new(&c).unwrap();
    for w in [32u32, 128, 256, 512] {
        for pos in 4096..4100 {
            let local = (pos - w) / 4;
            let picked = [local - 1, local, 7, pos / 4 + 1, u32::MAX, pos / 4, local + 1, 83];
            let ids = create_buffer_with_data::<Metal, _>(&c, &picked);
            let mut cb = c.create_command_buffer(None, None).unwrap();
            let n = (8 + w / 4 + 2).next_multiple_of(8) as usize;
            let mut out = c.create_buffer_gpu(7 * (n + 4) * 4).unwrap();
            blocks.encode(&ids, &mut out, pos, 8, n as u32, w, &mut cb);
            block_on(cb.end_encoding().submit().wait_until_completed()).unwrap();
            let actual = block_on(c.copyout::<u32>(&out)).unwrap();
            for row in 0..7 {
                let end = pos + row as u32 + 1;
                let valid = actual[row * n..(row + 1) * n].iter().copied().filter(|&v| v != u32::MAX);
                assert!(valid.eq([local - 1, 7, 83].into_iter().chain(local..end / 4)));
                assert!(actual[7 * n + 4 * row..7 * n + 4 * (row + 1)].iter().copied().eq(end - 4..end));
            }
        }
    }
}
