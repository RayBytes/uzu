// Exercise the scalar reference even when the CPU backend is disabled.
#[path = "../../../../src/backends/cpu/kernel/dflash2_selector/c31.rs"]
mod policy;

use policy::{Row, replan};
use uzu_engine_macros::uzu_test;

fn row(
    token: u32,
    parent: usize,
    depth: u32,
    mass: f32,
) -> Row {
    Row {
        token,
        parent,
        depth,
        mass,
        draft_logp: -0.01 * token as f32,
    }
}

fn tree() -> [Row; 8] {
    [
        row(111, 0, 0, 1.),
        row(201, 0, 1, 0.62),
        row(202, 1, 2, 0.46),
        row(203, 0, 1, 0.32),
        row(204, 2, 3, 0.29),
        row(205, 3, 2, 0.23),
        row(206, 4, 4, 0.18),
        row(207, 6, 5, 0.14),
    ]
}

#[uzu_test]
fn c31_prices_the_whole_path_not_just_the_local_score() {
    let base = tree();
    let plan = replan(&base, true, |p, j| match (p, j) {
        (1, 0) => Some(row(208, 1, 2, 0.139)),
        (5, 0) => Some(row(204, 5, 3, 0.138)),
        _ => None,
    })
    .unwrap();
    assert_eq!(plan[..7], base[..7]);
    assert_eq!(plan[7], row(204, 5, 3, 0.138));
    for weak in [0.08, 0.110, 0., f32::NAN, f32::INFINITY] {
        assert!(replan(&base, true, |p, j| (p == 5 && j == 0).then(|| row(204, p, 3, weak))).is_none());
    }
    let duplicate = |p, j| (p == 1 && j == 0).then(|| row(202, 1, 2, 0.139));
    assert!(replan(&base, true, duplicate).is_none());
}

#[uzu_test]
fn c31_two_replacements_remap_a_surviving_parent() {
    let mut base = tree();
    base[5] = row(205, 4, 4, 0.145);
    base[6] = row(206, 3, 2, 0.144);
    base[7] = row(207, 4, 4, 0.139);
    let plan = replan(&base, false, |p, j| match (p, j) {
        (1, 0) => Some(row(206, 1, 2, 0.138)),
        (6, 0) => Some(row(204, 6, 3, 0.137)),
        _ => None,
    })
    .unwrap();
    assert_eq!(plan.len(), 8);
    assert_eq!(plan[5], base[6]);
    assert!(plan[6..].contains(&row(206, 1, 2, 0.138)));
    assert!(plan[6..].contains(&row(204, 5, 3, 0.137)));
}

#[uzu_test]
fn c31_protects_complete_chains_and_the_five_row_tier() {
    let chain: [Row; 8] = std::array::from_fn(|i| row(i as u32, i.saturating_sub(1), i as u32, 0.9f32.powi(i as i32)));
    assert!(replan(&chain, true, |_, _| panic!("complete chain must bypass the selector")).is_none());
    let short = [row(11, 0, 0, 1.), row(1, 0, 1, 0.4), row(2, 0, 1, 0.27), row(3, 1, 2, 0.18), row(4, 1, 2, 0.13)];
    let offer = |p, j| (p == 2 && j == 0).then(|| row(3, p, 2, 0.10));
    assert!(replan(&short, true, offer).is_none());
    let extended = replan(&short, false, offer).unwrap();
    assert_eq!(extended[..5], short);
    assert_eq!(extended[5], row(3, 2, 2, 0.10));
}

#[uzu_test]
fn c31_never_prunes_or_orphans_a_branch() {
    for n in 2..=8 {
        for sample in 0usize..64 {
            let mut base = vec![row(0, 0, 0, 1.)];
            for i in 1..n {
                let p = (sample >> (i - 1)) % i;
                base.push(row(i as u32, p, base[p].depth + 1, 0.2 - 0.01 * i as f32));
            }
            let result = replan(&base, sample.is_multiple_of(2), |p, j| {
                let token = (p + j + 1) % n;
                let duplicate = base.iter().skip(1).any(|r| r.parent == p && r.token == token as u32);
                (!duplicate).then(|| row(token as u32, p, base[p].depth + 1, 0.125 - 0.005 * j as f32))
            });
            if let Some(plan) = result {
                assert!((n..=8).contains(&plan.len()));
                assert_eq!(plan[..2], base[..2]);
                assert!(plan.iter().map(|r| r.mass).sum::<f32>() >= 0.99 * base.iter().map(|r| r.mass).sum::<f32>());
                for (i, child) in plan.iter().enumerate().skip(1) {
                    assert!(child.parent < i);
                    assert_eq!(plan[child.parent].depth + 1, child.depth);
                    assert!(!plan[1..i].iter().any(|r| (r.token, r.parent) == (child.token, child.parent)));
                }
            }
        }
    }
}
