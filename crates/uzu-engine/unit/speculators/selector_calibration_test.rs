use rand::{RngExt, SeedableRng, rngs::SmallRng};
use uzu_engine_macros::uzu_test;

use super::{Acceptance, Label, POSITIONS, PRIOR, SelectorCalibration, fit, tree_labels};
use crate::backends::common::gpu_types::trie::TrieNode;

fn node(
    height: u32,
    parent: i32,
) -> TrieNode {
    TrieNode {
        trie_start: 0,
        trie_end: 0,
        height,
        parent,
    }
}

/// Labels drawn from a known model, with features spread like a draft's logits.
fn sample_labels(
    truth: &Acceptance,
    count: usize,
    seed: u64,
) -> Vec<Label> {
    let mut rng = SmallRng::seed_from_u64(seed);
    (0..count)
        .map(|_| {
            let position = rng.random_range(0..4usize);
            let feature = rng.random_range(-4.0f32..4.0);
            let z = truth.slope * feature + truth.intercepts[position];
            let chance = 1.0 / (1.0 + (-z).exp());
            Label {
                position,
                feature,
                accepted: rng.random::<f32>() < chance,
            }
        })
        .collect()
}

#[uzu_test]
fn fit_recovers_the_model_its_labels_were_drawn_from() {
    let mut intercepts = PRIOR.intercepts;
    intercepts[..4].copy_from_slice(&[0.5, -0.2, -1.2, -2.0]);
    let truth = Acceptance {
        slope: 1.3,
        intercepts,
    };
    let fitted = fit(&sample_labels(&truth, 20_000, 1), PRIOR);
    assert!((fitted.slope - truth.slope).abs() < 0.08, "slope {} for {}", fitted.slope, truth.slope);
    for position in 0..4 {
        assert!(
            (fitted.intercepts[position] - truth.intercepts[position]).abs() < 0.15,
            "intercept {position}: {} for {}",
            fitted.intercepts[position],
            truth.intercepts[position]
        );
    }
    // Positions without labels stay at the prior.
    assert_eq!(fitted.intercepts[POSITIONS - 1], PRIOR.intercepts[POSITIONS - 1]);
}

#[uzu_test]
fn fit_without_labels_is_the_prior() {
    assert_eq!(fit(&[], PRIOR), PRIOR);
}

#[uzu_test]
fn tree_labels_label_the_children_of_the_accepted_path() {
    // root(0) -> a(1) -> b(2); root -> c(3); a -> d(4); padding at 5. The target accepted root, a, d.
    let mut nodes = vec![node(0, -1), node(1, 0), node(2, 1), node(1, 0), node(2, 1), node(0, -1)];
    nodes[5].trie_start = u32::MAX;
    let probabilities = [-1.0, 0.6, 0.5, 0.3, 0.4, -1.0];
    let labels = tree_labels(&nodes, &probabilities, &[0, 1, 4]);
    let summary = labels.iter().map(|label| (label.position, label.accepted)).collect::<Vec<_>>();
    // Under the root: a (accepted), c (not). Under a: b (not), d (accepted). Nothing under d.
    assert_eq!(summary, [(0, true), (1, false), (0, false), (1, true)]);
    assert!((labels[0].feature - (0.6f32 / 0.4).ln()).abs() < 1e-5);
}

#[uzu_test]
fn calibration_refits_after_enough_trees() {
    let calibration = SelectorCalibration::default();
    let truth = Acceptance {
        slope: 1.5,
        intercepts: [1.0; POSITIONS],
    };
    let labels = sample_labels(&truth, 64 * 40, 2);
    for (cycle, chunk) in labels.chunks(40).enumerate() {
        assert_eq!(calibration.acceptance(true), PRIOR, "no refit before cycle {cycle}");
        calibration.observe(true, chunk);
    }
    assert_ne!(calibration.acceptance(true), PRIOR, "refit after 64 trees");
    assert_eq!(calibration.acceptance(false), PRIOR, "greedy trees keep their own model");
}
