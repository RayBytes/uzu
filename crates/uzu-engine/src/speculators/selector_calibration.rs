//! The online acceptance model of DFlash2 selector trees, after Splash's `VerifyBudget`.
//!
//! A tree node's chance that the target accepts it where it accepted the node's parent is
//! `logit(p) = slope * logit(q) + intercepts[position]`, for the node's draft probability `q` among its
//! parent's candidates and its proposal position (its depth less one). Each resolved tree labels the nodes
//! under its accepted path with whether the target took them; the model refits to the latest labels every
//! [`REFIT_CYCLES`] trees by damped Newton steps on its maximum a posteriori estimate under [`PRIOR`]. Greedy and
//! stochastic targets accept differently, so each has its own model.

use std::sync::Mutex;

use crate::backends::common::gpu_types::trie::TrieNode;

/// Proposal positions with their own intercept: the deepest a selector tree goes (`SELECTOR_MAX_DEPTH` less one).
pub const POSITIONS: usize = 15;
/// The kernel's calibration operand: the slope, then each position's intercept.
pub const PARAMETERS: usize = 1 + POSITIONS;
const REFIT_CYCLES: u64 = 64;
const LABELS: usize = 4096;
const ITERATIONS: u32 = 16;
// The prior's precision on the slope and on each intercept: about twenty labels' worth each.
const SLOPE_PRECISION: f64 = 50.0;
const INTERCEPT_PRECISION: f64 = 4.0;

/// Splash's fit of measured DFlash targets' trees, the deepest positions taking its last.
const PRIOR: Acceptance = {
    let measured = [0.0, -0.35, -0.8, -0.75, -0.75, -0.85, -0.45];
    let mut intercepts = [-0.45f32; POSITIONS];
    let mut position = 0;
    while position < measured.len() {
        intercepts[position] = measured[position];
        position += 1;
    }
    Acceptance {
        slope: 0.7,
        intercepts,
    }
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Acceptance {
    pub slope: f32,
    pub intercepts: [f32; POSITIONS],
}

impl Acceptance {
    pub fn parameters(&self) -> [f32; PARAMETERS] {
        let mut parameters = [0.0; PARAMETERS];
        parameters[0] = self.slope;
        parameters[1..].copy_from_slice(&self.intercepts);
        parameters
    }

    fn to_f64(self) -> [f64; PARAMETERS] {
        self.parameters().map(f64::from)
    }

    fn from_f64(parameters: [f64; PARAMETERS]) -> Self {
        let mut intercepts = [0.0; POSITIONS];
        for (intercept, &value) in intercepts.iter_mut().zip(&parameters[1..]) {
            *intercept = value as f32;
        }
        Self {
            slope: parameters[0] as f32,
            intercepts,
        }
    }
}

/// A node under an accepted parent: its proposal position, the logit of its draft probability, and whether the
/// target accepted it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Label {
    pub position: usize,
    pub feature: f32,
    pub accepted: bool,
}

fn logit(probability: f64) -> f64 {
    let probability = probability.clamp(1.0e-6, 1.0 - 1.0e-6);
    (probability / (1.0 - probability)).ln()
}

/// The labels of a resolved tree: of each node whose parent is on the accepted path `accepted` (flat indices from
/// the root), whether the target accepted it. `draft_probabilities` holds each node's draft probability by flat
/// index, negative for the root and padding.
pub fn tree_labels(
    nodes: &[TrieNode],
    draft_probabilities: &[f32],
    accepted: &[u32],
) -> Box<[Label]> {
    let on_path = |index: i32| index >= 0 && accepted.contains(&(index as u32));
    nodes
        .iter()
        .zip(draft_probabilities)
        .enumerate()
        .filter(|&(_, (node, &probability))| {
            node.trie_start != u32::MAX && node.height >= 1 && probability > 0.0 && on_path(node.parent)
        })
        .filter_map(|(index, (node, &probability))| {
            let position = node.height as usize - 1;
            (position < POSITIONS).then(|| Label {
                position,
                feature: logit(probability as f64) as f32,
                accepted: accepted.contains(&(index as u32)),
            })
        })
        .collect()
}

fn objective(
    labels: &[Label],
    theta: &[f64; PARAMETERS],
    prior: &[f64; PARAMETERS],
) -> f64 {
    let likelihood: f64 = labels
        .iter()
        .map(|label| {
            let z = theta[0] * label.feature as f64 + theta[1 + label.position];
            // log(1 + e^-margin), the label's negative log-likelihood, stably.
            let margin = if label.accepted {
                z
            } else {
                -z
            };
            if margin > 0.0 {
                (-margin).exp().ln_1p()
            } else {
                -margin + margin.exp().ln_1p()
            }
        })
        .sum();
    let penalty: f64 =
        (0..PARAMETERS).map(|i| 0.5 * prior_precision(i) * (theta[i] - prior[i]) * (theta[i] - prior[i])).sum();
    likelihood + penalty
}

fn prior_precision(parameter: usize) -> f64 {
    if parameter == 0 {
        SLOPE_PRECISION
    } else {
        INTERCEPT_PRECISION
    }
}

/// `x` with `h x = g` for a positive definite `h`, by Gaussian elimination with partial pivoting.
fn solve(
    mut h: [[f64; PARAMETERS]; PARAMETERS],
    mut g: [f64; PARAMETERS],
) -> [f64; PARAMETERS] {
    for column in 0..PARAMETERS {
        let pivot = (column..PARAMETERS).max_by(|&a, &b| h[a][column].abs().total_cmp(&h[b][column].abs())).unwrap();
        h.swap(column, pivot);
        g.swap(column, pivot);
        for row in column + 1..PARAMETERS {
            let factor = h[row][column] / h[column][column];
            for k in column..PARAMETERS {
                h[row][k] -= factor * h[column][k];
            }
            g[row] -= factor * g[column];
        }
    }
    let mut x = [0.0; PARAMETERS];
    for row in (0..PARAMETERS).rev() {
        let sum = g[row] - (row + 1..PARAMETERS).map(|k| h[row][k] * x[k]).sum::<f64>();
        x[row] = sum / h[row][row];
    }
    x
}

/// The maximum a posteriori model of `labels` under [`PRIOR`], by damped Newton steps from `start`.
pub fn fit(
    labels: &[Label],
    start: Acceptance,
) -> Acceptance {
    let prior = PRIOR.to_f64();
    let mut theta = start.to_f64();
    let mut current = objective(labels, &theta, &prior);
    for _ in 0..ITERATIONS {
        let mut gradient = [0.0; PARAMETERS];
        let mut hessian = [[0.0; PARAMETERS]; PARAMETERS];
        for label in labels {
            let b = 1 + label.position;
            let feature = label.feature as f64;
            let p = 1.0 / (1.0 + (-(theta[0] * feature + theta[b])).exp());
            let residual = p - f64::from(u8::from(label.accepted));
            let weight = p * (1.0 - p);
            gradient[0] += residual * feature;
            gradient[b] += residual;
            hessian[0][0] += weight * feature * feature;
            hessian[0][b] += weight * feature;
            hessian[b][0] += weight * feature;
            hessian[b][b] += weight;
        }
        for i in 0..PARAMETERS {
            gradient[i] += prior_precision(i) * (theta[i] - prior[i]);
            hessian[i][i] += prior_precision(i);
        }
        let step = solve(hessian, gradient);
        // Damped: the Newton step, halved until the objective does not grow.
        let moved = (0..30).map(|halving| 0.5f64.powi(halving)).find_map(|scale| {
            let next: [f64; PARAMETERS] = std::array::from_fn(|i| theta[i] - scale * step[i]);
            let value = objective(labels, &next, &prior);
            (value <= current).then_some((next, value))
        });
        let Some((next, value)) = moved else {
            break;
        };
        let largest = (0..PARAMETERS).map(|i| (next[i] - theta[i]).abs()).fold(0.0, f64::max);
        theta = next;
        current = value;
        if largest < 1.0e-9 {
            break;
        }
    }
    Acceptance::from_f64(theta)
}

#[derive(Debug)]
struct Model {
    acceptance: Acceptance,
    labels: Vec<Label>,
    next: usize,
    cycles: u64,
}

impl Model {
    fn new() -> Self {
        Self {
            acceptance: PRIOR,
            labels: Vec::with_capacity(LABELS),
            next: 0,
            cycles: 0,
        }
    }

    fn observe(
        &mut self,
        labels: &[Label],
    ) {
        for &label in labels {
            if self.labels.len() < LABELS {
                self.labels.push(label);
            } else {
                self.labels[self.next] = label;
                self.next = (self.next + 1) % LABELS;
            }
        }
        self.cycles += 1;
        if self.cycles % REFIT_CYCLES == 0 && !self.labels.is_empty() {
            self.acceptance = fit(&self.labels, self.acceptance);
        }
    }
}

/// The acceptance models of greedy and stochastic targets, shared by a speculator and its trees in flight.
#[derive(Debug)]
pub struct SelectorCalibration {
    models: Mutex<[Model; 2]>,
}

impl Default for SelectorCalibration {
    fn default() -> Self {
        Self {
            models: Mutex::new([Model::new(), Model::new()]),
        }
    }
}

impl SelectorCalibration {
    pub fn acceptance(
        &self,
        stochastic: bool,
    ) -> Acceptance {
        self.models.lock().unwrap()[usize::from(stochastic)].acceptance
    }

    pub fn observe(
        &self,
        stochastic: bool,
        labels: &[Label],
    ) {
        self.models.lock().unwrap()[usize::from(stochastic)].observe(labels);
    }
}

#[cfg(test)]
#[path = "../../unit/speculators/selector_calibration_test.rs"]
mod tests;
