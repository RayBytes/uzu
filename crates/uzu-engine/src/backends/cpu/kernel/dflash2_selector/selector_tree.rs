use half::bf16;
use uzu_engine_macros::kernel;

use super::c31;
use crate::{
    backends::common::gpu_types::trie::TrieNode,
    encodable_block::sampling::{gumbel_float, revidx},
};

fn prng_derive(
    seed: u64,
    index: u64,
) -> u64 {
    let mut hash = seed.wrapping_add(index);
    hash ^= hash >> 33;
    hash = hash.wrapping_mul(0xff51afd7ed558ccd);
    hash ^= hash >> 33;
    hash = hash.wrapping_mul(0xc4ceb9fe1a85ec53);
    hash ^= hash >> 33;
    hash
}

/// Proposal positions with their own calibration intercept (speculators/selector_calibration.rs POSITIONS).
const CALIBRATED_POSITIONS: usize = 15;

struct SelectorChild {
    token: u32,
    /// Its draft log-probability among its parent's candidates.
    draft_logprob: f32,
    /// The log of its calibrated chance that the target accepts it.
    logprob: f32,
}

struct SelectorNode {
    token: u32,
    parent: Option<usize>,
    depth: u32,
    logprob: f32,
    draft_logprob: f32,
    /// The node's candidate children, best first.
    children: Box<[SelectorChild]>,
    next_child: usize,
}

/// The reference of the Metal `DFlash2SelectorTree`: the same lattice scores, best-first growth and preorder trie.
#[kernel(DFlash2SelectorTree)]
pub fn dflash2_selector_tree(
    candidate_ids: *const u32,
    candidate_logits: *const f32,
    selector_hidden: *const bf16,
    predecessor_codebook: *const bf16,
    successor_codebook: *const bf16,
    column_tokens: *const u32,
    root_token: *const u32,
    calibration: *const f32,
    nodes: *mut TrieNode,
    token_ids: *mut u32,
    #[optional(stochastic)] seeds: Option<*mut u64>,
    draft_probs: *mut f32,
    rows: u32,
    top_k: u32,
    rank: u32,
    vocab_size: u32,
    physical_successors: u32,
    budget: u32,
    max_depth: u32,
    max_children: u32,
    depth_params: *const f32,
    blend: f32,
    branch_floor: f32,
    min_log_path: f32,
    repeat_log_path: f32,
    prng_seed: u64,
    root_position: u32,
    #[specialize] stochastic: bool,
    #[specialize] q8: bool,
    #[specialize] rich: bool,
    #[specialize] portfolio: bool,
) {
    let seeds = stochastic.then_some(seeds).flatten();
    let (top_k, rank, budget) = (top_k as usize, rank as usize, budget as usize);
    let children_cap = (max_children as usize).min(top_k);
    let row =
        |pointer: *const bf16, index: usize| unsafe { std::slice::from_raw_parts(pointer.add(index * rank), rank) };
    let packed = |pointer: *const bf16, index: usize| unsafe {
        let start = pointer.add(index * (rank / 2 + 1));
        (std::slice::from_raw_parts(start.cast::<i8>(), rank), (*start.add(rank / 2)).to_f32())
    };

    let calibration = unsafe { std::slice::from_raw_parts(calibration, 1 + CALIBRATED_POSITIONS) };
    let calibrated = |draft_logprob: f32, position: u32| {
        let q = draft_logprob.exp().clamp(1.0e-6, 1.0 - 1.0e-6);
        let z =
            calibration[0] * (q / (1.0 - q)).ln() + calibration[1 + (position as usize).min(CALIBRATED_POSITIONS - 1)];
        // log(sigmoid(z)), stably.
        if z > 0.0 {
            -(1.0 + (-z).exp()).ln()
        } else {
            z - (1.0 + z.exp()).ln()
        }
    };

    let expand = |token: u32, depth: u32| -> Box<[SelectorChild]> {
        if depth + 1 >= max_depth || depth >= rows || children_cap == 0 {
            return Box::new([]);
        }
        let depth_index = depth as usize;
        let hidden = row(selector_hidden, depth_index);
        let context: Box<[f32]> = if q8 {
            let (pred, scale) = packed(predecessor_codebook, token as usize);
            pred.iter().zip(hidden).map(|(&p, h)| f32::from(p) * scale * h.to_f32()).collect()
        } else {
            let pred = row(predecessor_codebook, token as usize);
            pred.iter().zip(hidden).map(|(p, h)| p.to_f32() * h.to_f32()).collect()
        };
        let seed = prng_derive(prng_seed, root_position as u64 + depth as u64);
        let mut clean = [0f32; 32];
        let mut draws = [0f32; 32];
        let scored = (0..top_k)
            .map(|k| {
                let index = depth_index * top_k + k;
                let column = unsafe { *candidate_ids.add(index) };
                let candidate = unsafe { *column_tokens.add(column as usize) };
                let key = if physical_successors != 0 {
                    column
                } else {
                    candidate
                };
                let transition = if q8 {
                    let (succ, scale) = packed(successor_codebook, key as usize);
                    context.iter().zip(succ).map(|(c, &s)| c * f32::from(s)).sum::<f32>() * scale
                } else {
                    let succ = row(successor_codebook, key as usize);
                    context.iter().zip(succ).map(|(c, s)| c * s.to_f32()).sum::<f32>()
                };
                let unary = unsafe { *candidate_logits.add(index) };
                let score = if stochastic {
                    let p = unsafe { std::slice::from_raw_parts(depth_params.add(4 * depth_index), 4) };
                    let raw = gumbel_float(seed, revidx(candidate, vocab_size));
                    if blend > 0.0 {
                        clean[k] = unary + transition;
                        draws[k] = raw;
                    }
                    let draw = raw.max(p[2]).min(p[3]);
                    unary + p[1] * transition + p[0] * draw
                } else {
                    unary + transition
                };
                (candidate, score)
            })
            .collect::<Box<[_]>>();
        let maximum = scored.iter().map(|&(_, score)| score).fold(f32::NEG_INFINITY, f32::max);
        let log_total = maximum + scored.iter().map(|&(_, score)| (score - maximum).exp()).sum::<f32>().ln();
        let mut children = scored
            .iter()
            .map(|&(token, score)| SelectorChild {
                token,
                draft_logprob: score - log_total,
                logprob: score - log_total,
            })
            .collect::<Vec<_>>();
        if blend > 0.0 {
            let width = if rich {
                16
            } else {
                8
            };
            let w = unsafe { std::slice::from_raw_parts(depth_params.add(28), (width + 1) * (width + 1)) };
            let u = unsafe { std::slice::from_raw_parts(candidate_logits.add(depth_index * top_k), 32) };
            let noisy: [f32; 32] = std::array::from_fn(|k| clean[k] + 0.8 * draws[k] / (1. + 0.2 * depth as f32));
            let lse = |a: &[f32], miss: bool| {
                let m = a.iter().copied().fold(
                    if miss {
                        0.
                    } else {
                        f32::NEG_INFINITY
                    },
                    f32::max,
                );
                m + (a.iter().map(|x| (x - m).exp()).sum::<f32>()
                    + if miss {
                        (-m).exp()
                    } else {
                        0.
                    })
                .ln()
            };
            let (c, n) = (lse(&clean, false), lse(&noisy, false));
            let adjacent = |idx: usize, id: u32| {
                let start = idx * top_k;
                let scores = unsafe { std::slice::from_raw_parts(candidate_logits.add(start), top_k) };
                let pos =
                    (0..top_k).find(|&p| unsafe { *column_tokens.add(*candidate_ids.add(start + p) as usize) == id });
                (scores, pos.map_or(f32::NEG_INFINITY, |p| scores[p]))
            };
            let logits: [f32; 32] = std::array::from_fn(|k| {
                let mut x = [0.; 16];
                x[..8].copy_from_slice(&[
                    (u[k] - u[0]) * 0.25,
                    (clean[k] - u[k]) * 0.5,
                    draws[k] * 0.5,
                    (clean[k] - c) * 0.25,
                    (noisy[k] - n) * 0.25,
                    depth as f32 / 6.,
                    f32::from(depth == 0),
                    k as f32 / 31.,
                ]);
                if rich {
                    for (side, index) in [depth_index.checked_sub(1), Some(depth_index + 1)].into_iter().enumerate() {
                        if let Some(idx) = index.filter(|&i| i < rows as usize) {
                            let (other, val) = adjacent(idx, scored[k].0);
                            x[8 + side] = (1. + (val - other[0]) * 0.125).clamp(0., 1.);
                            if side == 0 {
                                x[11] = (adjacent(idx, token).1 - lse(other, false)) * 0.25;
                            }
                        }
                    }
                    x[10] = f32::from(scored[k].0 == token);
                    x[12] = (clean[k] - clean.iter().copied().fold(f32::NEG_INFINITY, f32::max)) * 0.25;
                    x[13] = (noisy[k] - noisy.iter().copied().fold(f32::NEG_INFINITY, f32::max)) * 0.25;
                    x[14] = x[1] - clean.iter().zip(u).map(|(a, b)| a - b).sum::<f32>() / 64.;
                    x[15] = u[0] / 16. - 1.;
                }
                let mut out = w[width * (width + 2)];
                for j in 0..width {
                    let mut h = w[width * width + j];
                    for i in 0..width {
                        h += x[i] * w[width * j + i];
                    }
                    out += h.max(0.) * w[width * (width + 1) + j];
                }
                out
            });
            let total = lse(&logits, true);
            for (child, z) in children.iter_mut().zip(logits) {
                child.logprob = (1. - blend) * calibrated(child.draft_logprob, depth) + blend * (z - total);
            }
        }
        children.sort_by(|a, b| b.logprob.total_cmp(&a.logprob));
        children.truncate(children_cap);
        if blend == 0.0 {
            for child in &mut children {
                child.logprob = calibrated(child.draft_logprob, depth);
            }
        }
        children.into_boxed_slice()
    };

    let root = unsafe { *root_token };
    let mut tree = vec![SelectorNode {
        token: root,
        parent: None,
        depth: 0,
        logprob: 0.0,
        draft_logprob: 0.0,
        children: expand(root, 0),
        next_child: 0,
    }];
    while tree.len() < budget.min(64) {
        let best = tree
            .iter()
            .enumerate()
            .filter_map(|(index, node)| {
                node.children.get(node.next_child).map(|child| (index, node.logprob + child.logprob))
            })
            .fold(None, |best: Option<(usize, f32)>, candidate| match best {
                Some((_, best_logprob)) if candidate.1 <= best_logprob => best,
                _ => Some(candidate),
            });
        let Some((parent, logprob)) = best else {
            break;
        };
        let child = &tree[parent].children[tree[parent].next_child];
        if stochastic
            && tree.len() > 1
            && logprob < min_log_path
            && (logprob < repeat_log_path || !tree.iter().any(|node| node.token == child.token))
        {
            break;
        }
        let (token, draft_logprob) = (child.token, child.draft_logprob);
        tree[parent].next_child += 1;
        let depth = tree[parent].depth + 1;
        tree.push(SelectorNode {
            token,
            parent: Some(parent),
            depth,
            logprob,
            draft_logprob,
            children: expand(token, depth),
            next_child: 0,
        });
    }

    if portfolio
        && stochastic
        && budget == 8
        && rows == 7
        && max_depth == 8
        && top_k == 32
        && children_cap == 4
        && branch_floor == 0.
    {
        let base: Vec<_> = tree
            .iter()
            .map(|r| c31::Row {
                token: r.token,
                parent: r.parent.unwrap_or(0),
                depth: r.depth,
                mass: r.logprob.exp(),
                draft_logp: r.draft_logprob,
            })
            .collect();
        if let Some(plan) = c31::replan(&base, false, |parent, j| {
            let p = &tree[parent];
            let child = p.children.get(p.next_child + j)?;
            Some(c31::Row {
                token: child.token,
                parent,
                depth: p.depth + 1,
                mass: (p.logprob + child.logprob).exp(),
                draft_logp: child.draft_logprob,
            })
        }) {
            tree = plan
                .into_iter()
                .map(|r| SelectorNode {
                    token: r.token,
                    parent: (r.depth != 0).then_some(r.parent),
                    depth: r.depth,
                    logprob: r.mass.ln(),
                    draft_logprob: r.draft_logp,
                    children: Box::new([]),
                    next_child: 0,
                })
                .collect();
        }
    }
    let count = tree.len();
    // Retain the ancestors of valuable descendants even if they fail their own floor.
    let mut subtree_sizes = vec![0usize; count];
    for index in (1..count).rev() {
        if stochastic && branch_floor > 0.0 && index > 1 && subtree_sizes[index] == 0 {
            let node = &tree[index];
            let repeat = tree.iter().enumerate().any(|(i, n)| i != index && n.token == node.token);
            let discount = if node.depth >= 4 || repeat {
                0.45
            } else {
                1.0
            };
            if node.logprob < (branch_floor * discount).ln() {
                continue;
            }
        }
        subtree_sizes[index] += 1;
        let parent = tree[index].parent.expect("only the root has no parent");
        subtree_sizes[parent] += subtree_sizes[index];
    }
    subtree_sizes[0] += 1;
    let mut flat = vec![0usize; count];
    let mut next_free = vec![1usize; count];
    for index in 1..count {
        let parent = tree[index].parent.expect("only the root has no parent");
        flat[index] = next_free[parent];
        next_free[parent] += subtree_sizes[index];
        next_free[index] = flat[index] + 1;
    }
    for (index, node) in tree.iter().enumerate() {
        if subtree_sizes[index] == 0 {
            continue;
        }
        let position = flat[index];
        unsafe {
            *nodes.add(position) = TrieNode {
                trie_start: position as u32,
                trie_end: (position + subtree_sizes[index] - 1) as u32,
                height: node.depth,
                parent: node.parent.map_or(-1, |parent| flat[parent] as i32),
            };
            *token_ids.add(position) = node.token;
            *draft_probs.add(position) = if index == 0 {
                -1.0
            } else {
                node.draft_logprob.exp()
            };
            if let Some(seeds) = seeds {
                *seeds.add(position) = prng_derive(prng_seed, root_position as u64 + node.depth as u64);
            }
        }
    }
    for position in subtree_sizes[0]..budget {
        unsafe {
            *nodes.add(position) = TrieNode {
                trie_start: u32::MAX,
                trie_end: 0,
                height: 0,
                parent: -1,
            };
            *token_ids.add(position) = 0;
            *draft_probs.add(position) = -1.0;
            if let Some(seeds) = seeds {
                *seeds.add(position) = 0;
            }
        }
    }
}
