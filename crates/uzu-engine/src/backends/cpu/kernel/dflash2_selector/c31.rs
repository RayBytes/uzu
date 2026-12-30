//! Scalar reference for Metal common/c31.h. Inputs are best-first ranks,
//! before preorder emission. The frontier only exposes unused children.

include!("c31_weights.rs");

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Row {
    pub token: u32,
    pub parent: usize,
    pub depth: u32,
    pub mass: f32,
    pub draft_logp: f32,
}

fn marginal_ms(
    edge: Row,
    tree: &[Row],
    mask: u32,
    picks: &[Row],
) -> f32 {
    let mut kind = 0;
    for r in tree.iter().enumerate().filter_map(|(i, r)| (mask & (1 << i) != 0).then_some(r)).chain(picks) {
        let peer = r.depth == edge.depth;
        let same = r.token == edge.token;
        if same && peer && r.parent == edge.parent {
            return f32::INFINITY;
        }
        kind = kind.max(if same {
            3 + usize::from(peer)
        } else if peer {
            1 + usize::from(r.parent == edge.parent)
        } else {
            0
        });
    }
    MS[mask.count_ones() as usize + picks.len() - 1][kind]
}

pub(super) fn replan(
    tree: &[Row],
    five_row_tier: bool,
    frontier: impl Fn(usize, usize) -> Option<Row>,
) -> Option<Vec<Row>> {
    let n = tree.len();
    if !(2..=8).contains(&n) || (n == 8 && tree[7].depth == 7) {
        return None;
    }
    if tree.iter().any(|r| !(0.0..=1.0).contains(&r.mass)) {
        return None;
    }
    let live = (1u32 << n) - 1;
    let required = tree.iter().fold(3u32, |m, r| m | (1 << r.parent));
    let expected = tree.iter().map(|r| r.mass).sum::<f32>();
    let time = 17.2 + 0.775 * n as f32;
    let rate = expected / time;
    let mut best = rate * 1.001;
    let mut result = None;
    'plan: for variant in 0..=CORES.len() {
        let grow = variant == 0;
        if grow && (n == 8 || (five_row_tier && n == 5)) {
            continue;
        }
        let core = if grow {
            live
        } else {
            CORES[variant - 1] >> (8 - n)
        };
        if core & required != required {
            continue;
        }
        let mut dropped = live ^ core;
        let slots = if grow {
            1
        } else {
            dropped.count_ones()
        };
        if !(1..=2).contains(&slots) {
            continue;
        }
        let mut tokens = expected;
        let mut ms = time;
        let mut picks = Vec::with_capacity(2);
        for _ in 0..slots {
            let mut minimum = 0.05;
            if !grow {
                let old = tree[dropped.trailing_zeros() as usize];
                minimum = 0.8 * old.mass;
                tokens -= old.mass;
                ms -= marginal_ms(old, tree, live ^ dropped, &[]);
                dropped &= dropped - 1;
            }
            let mut choice = None;
            let mut winner = -1.;
            for p in 0..n.min(7) {
                if core & (1 << p) == 0 {
                    continue;
                }
                for j in 0..4 {
                    let Some(edge) = frontier(p, j) else {
                        break;
                    };
                    if !(minimum..=1.).contains(&edge.mass) || edge.mass <= 0. {
                        break;
                    }
                    let extra = marginal_ms(edge, tree, core, &picks);
                    let value = edge.mass - rate * extra;
                    if value > winner {
                        winner = value;
                        choice = Some((edge, extra));
                    }
                }
            }
            let Some((edge, extra)) = choice else {
                continue 'plan;
            };
            tokens += edge.mass;
            ms += extra;
            picks.push(edge);
        }
        if tokens >= 0.99 * expected && tokens > best * ms {
            best = tokens / ms;
            let mut rows: Vec<_> = tree
                .iter()
                .enumerate()
                .filter_map(|(i, &r)| (core & (1 << i) != 0).then_some(r))
                .chain(picks)
                .collect();
            for r in &mut rows[1..] {
                r.parent = (core & ((1 << r.parent) - 1)).count_ones() as usize;
            }
            result = Some(rows);
        }
    }
    result
}
