use half::bf16;
use uzu_engine_macros::kernel;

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
    budget: u32,
    max_depth: u32,
    max_children: u32,
    noise_scale: f32,
    prng_seed: u64,
    root_position: u32,
    #[specialize] stochastic: bool,
) {
    let seeds = stochastic.then_some(seeds).flatten();
    let (top_k, rank, budget) = (top_k as usize, rank as usize, budget as usize);
    let children_cap = (max_children as usize).min(top_k);
    let row =
        |pointer: *const bf16, index: usize| unsafe { std::slice::from_raw_parts(pointer.add(index * rank), rank) };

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
        let predecessor = row(predecessor_codebook, token as usize);
        let hidden = row(selector_hidden, depth_index);
        let context = predecessor.iter().zip(hidden).map(|(p, h)| p.to_f32() * h.to_f32()).collect::<Box<[f32]>>();
        let seed = prng_derive(prng_seed, root_position as u64 + depth as u64);
        let scored = (0..top_k)
            .map(|k| {
                let index = depth_index * top_k + k;
                let candidate = unsafe { *column_tokens.add(*candidate_ids.add(index) as usize) };
                let successor = row(successor_codebook, candidate as usize);
                let transition = context.iter().zip(successor).map(|(c, s)| c * s.to_f32()).sum::<f32>();
                let noise = if stochastic {
                    noise_scale * gumbel_float(seed, revidx(candidate, vocab_size))
                } else {
                    0.0
                };
                (candidate, unsafe { *candidate_logits.add(index) } + transition + noise)
            })
            .collect::<Box<[_]>>();
        let maximum = scored.iter().map(|&(_, score)| score).fold(f32::NEG_INFINITY, f32::max);
        let log_total = maximum + scored.iter().map(|&(_, score)| (score - maximum).exp()).sum::<f32>().ln();
        let mut ranked = scored.iter().map(|&(token, score)| (token, score - log_total)).collect::<Vec<_>>();
        // Stable on ties, so equal scores keep candidate order like the Metal selection sort.
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        ranked.truncate(children_cap);
        ranked
            .into_iter()
            .map(|(token, draft_logprob)| SelectorChild {
                token,
                draft_logprob,
                logprob: calibrated(draft_logprob, depth),
            })
            .collect()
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

    let count = tree.len();
    let mut subtree_sizes = vec![1usize; count];
    for index in (1..count).rev() {
        let parent = tree[index].parent.expect("only the root has no parent");
        subtree_sizes[parent] += subtree_sizes[index];
    }
    let mut flat = vec![0usize; count];
    let mut next_free = vec![1usize; count];
    for index in 1..count {
        let parent = tree[index].parent.expect("only the root has no parent");
        flat[index] = next_free[parent];
        next_free[parent] += subtree_sizes[index];
        next_free[index] = flat[index] + 1;
    }
    for (index, node) in tree.iter().enumerate() {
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
    for position in count..budget {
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
