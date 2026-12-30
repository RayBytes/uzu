use std::mem::size_of;

use futures::executor::block_on;
use half::bf16;
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use uzu_engine_macros::uzu_test;

use crate::{
    backends::common::{
        Backend, CommandBufferEncoding, CommandBufferExecutable, CommandBufferPending, Context, Kernels,
        gpu_types::trie::TrieNode, kernel::DFlash2SelectorTreeKernel,
    },
    encodable_block::sampling::PRng,
    speculators::selector_calibration::PARAMETERS,
    tests::helpers::{buffer_to_vec, create_buffer, create_buffer_with_data, create_context, for_each_backend},
};

const PRNG_SEED: u64 = 0x0bad_5eed_1234_5678;
const ROOT_POSITION: u32 = 40;

/// A selector lattice: per lookahead row, `top_k` candidates best first, and the selector's weights.
struct Lattice {
    vocab_size: u32,
    rank: u32,
    top_k: u32,
    candidate_ids: Vec<u32>,
    candidate_logits: Vec<f32>,
    selector_hidden: Vec<f32>,
    predecessor_codebook: Vec<f32>,
    successor_codebook: Vec<f32>,
    /// The token of each logit column; the identity unless a test permutes it.
    column_tokens: Option<Vec<u32>>,
    physical_successors: bool,
    q8: bool,
}

impl Lattice {
    fn rows(&self) -> u32 {
        self.candidate_ids.len() as u32 / self.top_k
    }
}

struct TreeShape {
    budget: u32,
    max_depth: u32,
    max_children: u32,
    noise_scale: Option<f32>,
    noise_decay: f32,
    noise_cap: f32,
    transition_gain: f32,
    min_path: f32,
    repeat_cost: f32,
    /// The slope, then each proposal position's intercept.
    calibration: [f32; PARAMETERS],
}

/// The calibration under which a child's chance is its draft probability.
const IDENTITY: [f32; PARAMETERS] = {
    let mut calibration = [0.0; PARAMETERS];
    calibration[0] = 1.0;
    calibration
};

/// Preorder nodes, their tokens, their seeds and their draft probabilities.
type Tree = (Vec<TrieNode>, Vec<u32>, Vec<u64>, Vec<f32>);

fn bf16s(values: &[f32]) -> Vec<bf16> {
    values.iter().copied().map(bf16::from_f32).collect()
}

fn run<B: Backend>(
    lattice: &Lattice,
    root: u32,
    shape: &TreeShape,
    params: &[f32],
    branch_floor: f32,
    portfolio: bool,
) -> Tree {
    let context = create_context::<B>();
    let stochastic = shape.noise_scale.is_some();
    let kernel = <<B as Backend>::Kernels as Kernels>::DFlash2SelectorTreeKernel::new(
        &context,
        stochastic,
        lattice.q8,
        params.len() == 317,
        portfolio,
    )
    .expect("kernel");
    let candidate_ids = create_buffer_with_data::<B, u32>(&context, &lattice.candidate_ids);
    let candidate_logits = create_buffer_with_data::<B, f32>(&context, &lattice.candidate_logits);
    let selector_hidden = create_buffer_with_data::<B, bf16>(&context, &bf16s(&lattice.selector_hidden));
    let book = |values: &[f32]| {
        if !lattice.q8 {
            return create_buffer_with_data::<B, bf16>(&context, &bf16s(values));
        }
        let mut bytes = Vec::new();
        for row in values.chunks_exact(lattice.rank as usize) {
            bytes.extend(row.iter().map(|&x| (x * 8.) as i8 as u8));
            bytes.extend(bf16::from_f32(0.125).to_le_bytes());
        }
        create_buffer_with_data::<B, u8>(&context, &bytes)
    };
    let predecessor = book(&lattice.predecessor_codebook);
    let successor = book(&lattice.successor_codebook);
    let column_tokens = lattice.column_tokens.clone().unwrap_or_else(|| (0..lattice.vocab_size).collect());
    let column_tokens = create_buffer_with_data::<B, u32>(&context, &column_tokens);
    let root_token = create_buffer_with_data::<B, u32>(&context, &[root]);
    let calibration = create_buffer_with_data::<B, f32>(&context, &shape.calibration);
    let depth_params = create_buffer_with_data::<B, f32>(&context, params);
    let budget = shape.budget as usize;
    let mut nodes = create_buffer::<B, u32>(&context, budget * size_of::<TrieNode>() / size_of::<u32>());
    let mut token_ids = create_buffer::<B, u32>(&context, budget);
    let mut seeds = stochastic.then(|| create_buffer::<B, u64>(&context, budget));
    let mut draft_probs = create_buffer::<B, f32>(&context, budget);

    let mut command_buffer = context.create_command_buffer(None, None).expect("command buffer");
    kernel.encode(
        &candidate_ids,
        &candidate_logits,
        &selector_hidden,
        &predecessor,
        &successor,
        &column_tokens,
        &root_token,
        &calibration,
        &mut nodes,
        &mut token_ids,
        seeds.as_mut(),
        &mut draft_probs,
        lattice.rows(),
        lattice.top_k,
        lattice.rank,
        lattice.vocab_size,
        u32::from(lattice.physical_successors),
        shape.budget,
        shape.max_depth,
        shape.max_children,
        &depth_params,
        if matches!(params.len(), 109 | 317) {
            0.5
        } else {
            0.0
        },
        branch_floor,
        shape.min_path.ln(),
        (shape.min_path * shape.repeat_cost).ln(),
        PRNG_SEED,
        ROOT_POSITION,
        &mut command_buffer,
    );
    block_on(command_buffer.end_encoding().submit().wait_until_completed()).unwrap();

    let nodes = bytemuck::cast_slice::<u32, TrieNode>(&buffer_to_vec::<B, u32>(&*context, &nodes)).to_vec();
    let token_ids = buffer_to_vec::<B, u32>(&*context, &token_ids);
    let seeds = seeds.map(|seeds| buffer_to_vec::<B, u64>(&*context, &seeds)).unwrap_or_default();
    let draft_probs = buffer_to_vec::<B, f32>(&*context, &draft_probs);
    (nodes, token_ids, seeds, draft_probs)
}

fn on_all_backends(
    lattice: &Lattice,
    root: u32,
    shape: &TreeShape,
) -> Tree {
    let params = (0..lattice.rows())
        .flat_map(|d| {
            [
                shape.noise_scale.unwrap_or(0.) / (1. + shape.noise_decay * d as f32),
                shape.transition_gain,
                -f32::MAX,
                shape.noise_cap,
            ]
        })
        .collect::<Vec<_>>();
    with_depth_params(lattice, root, shape, &params, 0.)
}

fn with_depth_params(
    lattice: &Lattice,
    root: u32,
    shape: &TreeShape,
    params: &[f32],
    branch_floor: f32,
) -> Tree {
    assert!(
        params.len() == 4 * lattice.rows() as usize
            || (matches!(params.len(), 109 | 317) && lattice.rows() == 7 && lattice.top_k == 32)
    );
    let mut trees = Vec::new();
    for_each_backend!(|B| {
        trees.push(run::<B>(lattice, root, shape, params, branch_floor, false));
    });
    let (first, rest) = trees.split_first().expect("at least one backend");
    for other in rest {
        assert_eq!(bytemuck::cast_slice::<_, u32>(&first.0), bytemuck::cast_slice::<_, u32>(&other.0), "nodes differ");
        assert_eq!(first.1, other.1, "token ids differ");
        assert_eq!(first.2, other.2, "seeds differ");
        for (a, b) in first.3.iter().zip(&other.3) {
            assert!((a - b).abs() < 1e-4, "draft probabilities differ: {a} and {b}");
        }
    }
    trees.swap_remove(0)
}

/// A lattice whose candidates are `10 * row + k + 1` with logits `-k`, and whose selector adds nothing.
fn plain_lattice(
    rows: u32,
    top_k: u32,
) -> Lattice {
    let (vocab_size, rank) = (64, 4);
    Lattice {
        vocab_size,
        rank,
        top_k,
        candidate_ids: (0..rows).flat_map(|row| (0..top_k).map(move |k| 10 * row + k + 1)).collect(),
        candidate_logits: (0..rows).flat_map(|_| (0..top_k).map(|k| -(k as f32))).collect(),
        selector_hidden: vec![0.0; (rows * rank) as usize],
        predecessor_codebook: vec![0.0; (vocab_size * rank) as usize],
        successor_codebook: vec![0.0; (vocab_size * rank) as usize],
        column_tokens: None,
        physical_successors: false,
        q8: false,
    }
}

fn assert_well_formed(tree: &Tree) {
    let (nodes, _, _, _) = tree;
    let count = nodes.iter().take_while(|node| node.trie_start != u32::MAX).count();
    for (index, node) in nodes[..count].iter().enumerate() {
        assert_eq!(node.trie_start, index as u32, "preorder index");
        assert!(node.trie_end as usize >= index && (node.trie_end as usize) < count, "subtree end in range");
        if index == 0 {
            assert_eq!((node.parent, node.height), (-1, 0), "root");
        } else {
            let parent = &nodes[node.parent as usize];
            assert!((node.parent as usize) < index, "parent precedes child");
            assert_eq!(node.height, parent.height + 1, "child depth");
            assert!(parent.trie_end >= node.trie_end, "subtree nests in its parent's");
        }
    }
    assert!(nodes[count..].iter().all(|node| node.trie_start == u32::MAX), "padding after the tree");
}

#[uzu_test]
fn c31_compact_reuses_padding_and_preserves_selector_feedback() {
    let mut lattice = plain_lattice(7, 32);
    lattice.candidate_ids = (0..7 * 32).map(|i| 1 + i % 32).collect();
    lattice.candidate_logits.fill(0.);
    lattice.candidate_logits[..32].fill(-30.);
    lattice.candidate_logits[..3].copy_from_slice(&[0.81f32.ln(), 0.10f32.ln(), 0.09f32.ln()]);
    let shape = TreeShape {
        budget: 8,
        max_depth: 8,
        max_children: 4,
        noise_scale: Some(0.),
        noise_decay: 0.,
        noise_cap: 4.,
        transition_gain: 1.,
        min_path: 0.12,
        repeat_cost: 1.,
        calibration: IDENTITY,
    };
    let params = [[0., 1., -f32::MAX, 4.]; 7];
    for_each_backend!(|B| {
        for enabled in [false, true] {
            let tree = run::<B>(&lattice, 42, &shape, params.as_flattened(), 0., enabled);
            assert_well_formed(&tree);
            let (nodes, ids, seeds, probs) = tree;
            let live = if enabled {
                3
            } else {
                2
            };
            assert_eq!(nodes[0].trie_end as usize + 1, live);
            assert_eq!(&ids[..live], &[42, 1, 2][..live]);
            for i in 1..live {
                assert_eq!(nodes[i].parent, 0);
                assert_eq!(seeds[i], PRng::new(PRNG_SEED).derive(u64::from(ROOT_POSITION) + 1));
                assert!((probs[i] - [0., 0.81, 0.10][i]).abs() < 1e-5);
            }
            assert!(seeds[live..].iter().all(|&s| s == 0));
            assert!(probs[live..].iter().all(|&q| q == -1.));
        }
    });
}

#[uzu_test]
fn selector_tree_of_one_child_a_node_is_the_argmax_chain() {
    let lattice = plain_lattice(3, 4);
    let tree = on_all_backends(
        &lattice,
        7,
        &TreeShape {
            budget: 6,
            max_depth: 4,
            max_children: 1,
            noise_scale: None,
            noise_decay: 0.0,
            noise_cap: f32::MAX,
            transition_gain: 1.0,
            min_path: 0.0,
            repeat_cost: 1.0,
            calibration: IDENTITY,
        },
    );
    assert_well_formed(&tree);
    let (nodes, tokens, _, _) = &tree;
    assert_eq!(&tokens[..4], &[7, 1, 11, 21]);
    assert_eq!(nodes.iter().map(|node| node.height).take(4).collect::<Vec<_>>(), [0, 1, 2, 3]);
    assert_eq!(nodes[0].trie_end, 3);
    assert!(nodes[4..].iter().all(|node| node.trie_start == u32::MAX));
}

#[uzu_test]
fn selector_tree_grows_best_first_by_summed_log_probabilities() {
    // Row 0's first two candidates are near-equal and far above the rest, so the second sibling outranks the first
    // candidate's own child, whose row is flat.
    let mut lattice = plain_lattice(2, 4);
    lattice.candidate_logits = vec![0.0, -0.1, -8.0, -8.0, 0.0, 0.0, 0.0, 0.0];
    let tree = on_all_backends(
        &lattice,
        3,
        &TreeShape {
            budget: 3,
            max_depth: 3,
            max_children: 4,
            noise_scale: None,
            noise_decay: 0.0,
            noise_cap: f32::MAX,
            transition_gain: 1.0,
            min_path: 0.0,
            repeat_cost: 1.0,
            calibration: IDENTITY,
        },
    );
    assert_well_formed(&tree);
    let (nodes, tokens, _, _) = &tree;
    assert_eq!(&tokens[..3], &[3, 1, 2]);
    assert_eq!((nodes[1].parent, nodes[2].parent), (0, 0));
}

#[uzu_test]
fn selector_transition_depends_on_the_predecessor() {
    // Row 1's candidates 11 and 12 swap order after predecessor 1 but not after predecessor 2.
    let mut lattice = plain_lattice(2, 2);
    lattice.candidate_logits = vec![0.0, -0.5, 0.0, -1.0];
    let rank = lattice.rank as usize;
    lattice.selector_hidden[rank] = 1.0;
    lattice.predecessor_codebook[rank] = 4.0;
    lattice.successor_codebook[12 * rank] = 1.0;
    let tree = on_all_backends(
        &lattice,
        5,
        &TreeShape {
            budget: 5,
            max_depth: 3,
            max_children: 2,
            noise_scale: None,
            noise_decay: 0.0,
            noise_cap: f32::MAX,
            transition_gain: 1.0,
            min_path: 0.0,
            repeat_cost: 1.0,
            calibration: IDENTITY,
        },
    );
    assert_well_formed(&tree);
    let (nodes, tokens, _, _) = &tree;
    let children_of = |token: u32| {
        let parent = tokens.iter().position(|&t| t == token).expect("node in tree") as i32;
        nodes.iter().zip(tokens).filter(|(node, _)| node.parent == parent).map(|(_, &t)| t).collect::<Vec<_>>()
    };
    // Each predecessor's best child is grown first, so it leads its siblings in preorder.
    assert_eq!(children_of(1).first(), Some(&12));
    assert_eq!(children_of(2).first(), Some(&11));
}

#[uzu_test]
fn stochastic_selector_tree_matches_across_backends_and_seeds_by_depth() {
    let mut rng = SmallRng::seed_from_u64(7);
    let (rows, top_k, rank, vocab_size) = (7u32, 32u32, 32u32, 1000u32);
    let lattice = Lattice {
        vocab_size,
        rank,
        top_k,
        candidate_ids: (0..rows * top_k).map(|_| rng.random_range(0..vocab_size)).collect(),
        // Quarter steps keep sums exact, so float addition order cannot reorder candidates.
        candidate_logits: (0..rows).flat_map(|_| (0..top_k).map(|k| -(k as f32) * 0.75).collect::<Vec<_>>()).collect(),
        selector_hidden: (0..rows * rank).map(|_| rng.random_range(-2..=2) as f32 * 0.5).collect(),
        predecessor_codebook: (0..vocab_size * rank).map(|_| rng.random_range(-2..=2) as f32 * 0.25).collect(),
        successor_codebook: (0..vocab_size * rank).map(|_| rng.random_range(-2..=2) as f32 * 0.25).collect(),
        column_tokens: None,
        physical_successors: false,
        q8: false,
    };
    for (budget, max_children, noise_scale, noise_decay) in
        [(16, 4, None, 0.0), (24, 3, Some(0.7), 0.2), (64, 8, Some(1.0), 0.0)]
    {
        let shape = TreeShape {
            budget,
            max_depth: rows + 1,
            max_children,
            noise_scale,
            noise_decay,
            noise_cap: if noise_decay == 0.0 {
                f32::MAX
            } else {
                4.0
            },
            transition_gain: if noise_decay == 0.0 {
                1.0
            } else {
                0.75
            },
            min_path: 0.0,
            repeat_cost: 1.0,
            calibration: IDENTITY,
        };
        let tree = on_all_backends(&lattice, 999, &shape);
        assert_well_formed(&tree);
        let (nodes, _, seeds, _) = &tree;
        if noise_scale.is_some() {
            let params = [
                [0.65, 0.5, -99., 4.],
                [0.65, 1., -0.5, 6.],
                [0.5, 0.85, 0., 99.],
                [0.5, 0.85, 0., 99.],
                [0.15, 1., -99., 2.],
                [0.15, 1., -99., 2.],
                [0.15, 1., -99., 2.],
            ];
            let tuned = with_depth_params(&lattice, 999, &shape, params.as_flattened(), 0.);
            assert_well_formed(&tuned);
            let mut learned = params.as_flattened().to_vec();
            let weights: [f32; 81] = include!("../../../../src/encodable_block/accept_weights.rs");
            learned.extend(weights);
            let blended = with_depth_params(&lattice, 999, &shape, &learned, 0.);
            assert_well_formed(&blended);
            assert_ne!(blended.1, tuned.1);
            let mut contextual = params.as_flattened().to_vec();
            contextual.extend((0..289).map(|k| ((k * 57 % 89) as f32 - 44.) / 60.));
            let rescored = with_depth_params(&lattice, 999, &shape, &contextual, 0.);
            assert_well_formed(&rescored);
            let compact = TreeShape {
                budget: 5,
                max_depth: 5,
                ..shape
            };
            let small = with_depth_params(&lattice, 999, &compact, &contextual, 0.);
            assert_well_formed(&small);
            assert_eq!(small.0.len(), 5);
            assert_eq!(small.1[1], rescored.1[1]);
            // Reweighting can change probabilities without changing the winning tokens.
            assert!(tuned.3.iter().zip(&tree.3).any(|(a, b)| (a - b).abs() > 1e-4));
            for (node, &seed) in tuned.0.iter().zip(&tuned.2) {
                if node.trie_start != u32::MAX {
                    assert_eq!(seed, PRng::new(PRNG_SEED).derive(ROOT_POSITION as u64 + node.height as u64));
                }
            }
            for (node, &seed) in nodes.iter().zip(seeds) {
                if node.trie_start != u32::MAX {
                    assert_eq!(seed, PRng::new(PRNG_SEED).derive(ROOT_POSITION as u64 + node.height as u64));
                }
            }
        }
    }
}

#[uzu_test]
fn selector_tree_grows_by_calibrated_chances_and_reports_draft_probabilities() {
    // Row 0's best candidate is far ahead, row 1 is flat over 4 candidates. By draft probability the best
    // candidate's child (0.88 * 0.25 = 0.22) outranks row 0's second candidate (0.12); once position 1's intercept
    // makes deeper children unlikely, the second candidate wins.
    let mut lattice = plain_lattice(2, 4);
    lattice.candidate_logits = vec![0.0, -2.0, -8.0, -8.0, 0.0, 0.0, 0.0, 0.0];
    let shape = |calibration| TreeShape {
        budget: 3,
        max_depth: 3,
        max_children: 4,
        noise_scale: None,
        noise_decay: 0.0,
        noise_cap: f32::MAX,
        transition_gain: 1.0,
        min_path: 0.0,
        repeat_cost: 1.0,
        calibration,
    };
    let (nodes, tokens, _, draft_probs) = on_all_backends(&lattice, 9, &shape(IDENTITY));
    assert_eq!((&tokens[..3], nodes[2].height), (&[9, 1, 11][..], 2));
    assert_eq!(draft_probs[0], -1.0);
    assert!((draft_probs[1] - 0.8803).abs() < 1e-3, "{}", draft_probs[1]);
    assert!((draft_probs[2] - 0.25).abs() < 1e-3, "{}", draft_probs[2]);

    let mut calibration = IDENTITY;
    calibration[2] = -6.0;
    let (nodes, tokens, _, _) = on_all_backends(&lattice, 9, &shape(calibration));
    assert_eq!((&tokens[..3], nodes[2].height), (&[9, 1, 2][..], 1));
}

#[uzu_test]
fn selector_tree_names_columns_by_their_tokens() {
    // Columns hold the readout's rows as stored: column c is token 63 - c.
    let mut lattice = plain_lattice(2, 2);
    lattice.column_tokens = Some((0..lattice.vocab_size).rev().collect());
    let (_, tokens, _, _) = on_all_backends(
        &lattice,
        5,
        &TreeShape {
            budget: 3,
            max_depth: 3,
            max_children: 1,
            noise_scale: None,
            noise_decay: 0.0,
            noise_cap: f32::MAX,
            transition_gain: 1.0,
            min_path: 0.0,
            repeat_cost: 1.0,
            calibration: IDENTITY,
        },
    );
    // Rows' best columns are 1 and 11, so the chain is 5, then tokens 62 and 52.
    assert_eq!(&tokens[..3], &[5, 62, 52]);
}

#[uzu_test]
fn compact_selector_keeps_logical_tokens_and_seeds() {
    let mut lattice = plain_lattice(1, 2);
    lattice.column_tokens = Some(vec![0, 61, 52]);
    let rank = lattice.rank as usize;
    lattice.selector_hidden[0] = 1.0;
    lattice.predecessor_codebook[63 * rank] = 1.0;
    lattice.successor_codebook[52 * rank] = 8.0;
    let shape = TreeShape {
        budget: 3,
        max_depth: 2,
        max_children: 2,
        noise_scale: Some(0.4),
        noise_decay: 0.0,
        noise_cap: 4.0,
        transition_gain: 1.0,
        min_path: 0.0,
        repeat_cost: 1.0,
        calibration: IDENTITY,
    };
    let full = on_all_backends(&lattice, 63, &shape);
    lattice.physical_successors = true;
    lattice.successor_codebook = vec![0.0; 3 * rank];
    lattice.successor_codebook[2 * rank] = 8.0;
    let compact = on_all_backends(&lattice, 63, &shape);
    assert_eq!(compact.1, [63, 52, 61]);
    assert_eq!(full.1, compact.1);
    assert_eq!(full.2, compact.2);
    assert_eq!(full.3, compact.3);
    // Two negative bytes must give the same positive transition. The root
    // is intentionally outside the three-entry physical successor table.
    lattice.q8 = true;
    lattice.predecessor_codebook[63 * rank] = -1.0;
    lattice.successor_codebook[2 * rank] = -8.0;
    let packed = on_all_backends(&lattice, 63, &shape);
    assert_eq!(packed.1, compact.1);
    assert_eq!(packed.2, compact.2);
    assert_eq!(packed.3, compact.3);
}

#[uzu_test]
fn sampled_transition_weight_does_not_change_greedy_or_seeds() {
    let mut lattice = plain_lattice(1, 2);
    let rank = lattice.rank as usize;
    lattice.selector_hidden[0] = 1.0;
    lattice.predecessor_codebook[9 * rank] = 1.0;
    lattice.successor_codebook[2 * rank] = 1.25;
    let mut shape = TreeShape {
        budget: 2,
        max_depth: 2,
        max_children: 1,
        noise_scale: Some(0.0),
        noise_decay: 0.2,
        noise_cap: 4.0,
        transition_gain: 1.0,
        min_path: 0.0,
        repeat_cost: 1.0,
        calibration: IDENTITY,
    };
    // The second candidate scores -1 + gain * 1.25 against zero for the first.
    let original = on_all_backends(&lattice, 9, &shape);
    assert_eq!(original.1[1], 2);
    shape.transition_gain = 0.75;
    let tuned = on_all_backends(&lattice, 9, &shape);
    assert_eq!(tuned.1[1], 1);
    assert_eq!(tuned.2, original.2);
    shape.noise_scale = None;
    assert_eq!(on_all_backends(&lattice, 9, &shape).1[1], 2);
}

#[uzu_test]
fn sampled_branch_floor_retains_prefix_and_compacts_siblings() {
    let mut lattice = plain_lattice(3, 4);
    let shape = TreeShape {
        budget: 8,
        max_depth: 4,
        max_children: 4,
        noise_scale: Some(0.),
        noise_decay: 0.,
        noise_cap: 4.,
        transition_gain: 1.,
        min_path: 0.,
        repeat_cost: 1.,
        calibration: IDENTITY,
    };
    let params = [[0., 1., -99., 4.]; 3];
    // Token 21 repeats the root: p^3 = .267 clears .45 * .5. Its parent
    // misses the .5 floor but must survive, while root's second child does not.
    let tree = with_depth_params(&lattice, 21, &shape, params.as_flattened(), 0.5);
    assert_well_formed(&tree);
    assert_eq!(tree.1, [21, 1, 11, 21, 0, 0, 0, 0]);
    assert_eq!(tree.0[0].trie_end, 3);
    assert!(tree.2[4..].iter().all(|&v| v == 0));
    // Keep a later sibling while dropping the lower-value end of the first subtree.
    lattice.candidate_ids[1] = 9;
    let t = with_depth_params(&lattice, 9, &shape, params.as_flattened(), 0.5);
    assert_well_formed(&t);
    // Token 11 occurs under both root children before pruning. Only its
    // higher-probability occurrence clears the discounted threshold.
    assert_eq!(t.1, [9, 1, 11, 9, 0, 0, 0, 0]);
    assert_eq!(t.0[1].trie_end, 2);
    assert_eq!(t.0[3].parent, 0);
}

#[uzu_test]
fn sampled_selector_prunes_by_path_not_local_probability() {
    let lattice = plain_lattice(3, 4);
    let mut shape = TreeShape {
        budget: 8,
        max_depth: 4,
        max_children: 4,
        noise_scale: Some(0.0),
        noise_decay: 0.2,
        noise_cap: 4.0,
        transition_gain: 0.75,
        min_path: 0.35,
        repeat_cost: 1.0,
        calibration: IDENTITY,
    };
    let tree = on_all_backends(&lattice, 9, &shape);
    assert_well_formed(&tree);
    // p = 0.644, p^2 = 0.415, p^3 = 0.267. No sibling reaches 0.35.
    assert_eq!(tree.0[0].trie_end, 2);
    assert_eq!(&tree.1[..3], &[9, 1, 11]);
    assert!(tree.3[3..].iter().all(|p| *p == -1.0));
    assert!(tree.2[3..].iter().all(|seed| *seed == 0));
    shape.repeat_cost = 0.7;
    // The third child (token 21) qualifies only when it repeats the root.
    assert_eq!(on_all_backends(&lattice, 9, &shape).0[0].trie_end, 2);
    let reuse = on_all_backends(&lattice, 21, &shape);
    assert_eq!(reuse.0[0].trie_end, 3);
    assert_eq!(&reuse.1[..4], &[21, 1, 11, 21]);
    shape.repeat_cost = 1.0;
    shape.min_path = 1.0;
    assert_eq!(on_all_backends(&lattice, 9, &shape).0[0].trie_end, 1);
    shape.noise_scale = None;
    assert_eq!(on_all_backends(&lattice, 9, &shape).0[0].trie_end, 7);
}
