use uzu_engine_macros::uzu_test;

use super::{EditLookup, output_route, structured_commands};

fn neural_path() -> Vec<super::TrieNodeGpu> {
    (0..8)
        .map(|i| super::TrieNodeGpu {
            trie_start: i,
            trie_end: 7,
            parent: i as i32 - 1,
            height: i,
        })
        .collect()
}

#[uzu_test]
fn lookup_extension_uses_longest_match_and_never_changes_predictions() {
    let nodes = neural_path();
    let history = (0u64..19).chain(5..11).chain(30..38).chain(0..=3).collect::<Vec<_>>();
    let mut path = (3..11).collect::<Vec<_>>();
    assert!(super::append_continuation(&history, &nodes, &mut path, 200));
    assert_eq!(path, (3..19).collect::<Vec<_>>());
    let short = (5..19).chain([3]).collect::<Vec<_>>();
    let mut path = (3..11).collect::<Vec<_>>();
    assert!(super::append_continuation(&short, &nodes, &mut path, 200));
    assert_eq!(path, (3..19).collect::<Vec<_>>());
}

#[uzu_test]
fn lookup_extension_rejects_stale_and_incomplete_proposals() {
    let mut nodes = neural_path();
    let original = (0..8).collect::<Vec<_>>();
    let mut path = original.clone();
    for history in [
        vec![],
        (0..15).chain([0]).collect(),
        (0..20).chain([1]).collect(),
        (3..20).chain([0]).collect(),
        (0..15).chain([256, 0]).collect(),
    ] {
        assert!(!super::append_continuation(&history, &nodes, &mut path, 256));
    }
    let history = (0..20).chain([0]).collect::<Vec<_>>();
    nodes[7].parent = 4;
    assert!(!super::append_continuation(&history, &nodes, &mut path, 256));
    nodes[7].trie_start = u32::MAX;
    assert!(!super::append_continuation(&history, &nodes, &mut path, 256));
    assert_eq!(path, original);
}

#[uzu_test]
fn lookup_extension_stops_at_sixteen_even_for_a_long_match() {
    let nodes = neural_path();
    for available in [24, 31, 40] {
        let history = (0..available).chain(0..=8).collect::<Vec<u64>>();
        let mut path = (8..16).collect::<Vec<_>>();
        assert!(super::append_continuation(&history, &nodes, &mut path, 256));
        assert_eq!(path, (8..24).collect::<Vec<_>>());
    }
}

#[uzu_test]
fn continuation_tracks_interleaved_substitutions_without_future_rows() {
    let mut cursor = super::continuation::Continuation::default();
    let mut history = (0..160).collect::<Vec<_>>();
    for index in [32, 44, 56, 68, 80] {
        history[index] = 200;
        history[index + 6] = 201;
    }
    history.extend(0..32);
    let mut propose = |h: &[u64]| cursor.propose(h, 16, 256).unwrap();
    assert_eq!(propose(&history)[1], 200);
    for (i, (start, replacement)) in [(32, 230), (38, 240), (44, 230), (50, 240)].into_iter().enumerate() {
        history.extend([replacement, 250]);
        history.extend(start + 1..start + 6);
        let tokens = propose(&history);
        assert_eq!(tokens[0] as u64, *history.last().unwrap());
        if i == 0 {
            assert_eq!(tokens[7], 200); // one example does not teach a rewrite
        } else if i == 3 {
            assert_eq!(&tokens[1..4], &[230, 250, 57]);
            assert_eq!(&tokens[8..11], &[240, 250, 63]);
        }
    }
}

#[uzu_test]
fn continuation_requires_unique_realignment_and_valid_ids() {
    let mut cursor = super::continuation::Continuation::default();
    let mut h = (0..140).chain(0..32).collect::<Vec<_>>();
    h[32..48].fill(110);
    assert!(cursor.propose(&h, 16, 256).is_some());
    h.extend([176, 110, 110, 110, 110]);
    assert!(cursor.propose(&h, 16, 256).is_none());
    h.extend(170..224);
    assert!(cursor.propose(&h, 16, 256).is_none());
    let mut h = (0..120).chain(0..32).collect::<Vec<_>>();
    h[42] = 256;
    assert!(cursor.propose(&h, 16, 256).is_none());
}

#[uzu_test]
fn continuation_bounds_and_normal_copy() {
    let mut cursor = super::continuation::Continuation::default();
    let mut h = (0..120).chain(0..31).collect::<Vec<_>>();
    assert!(cursor.propose(&h, 16, 256).is_none());
    h.push(31);
    let first = cursor.propose(&h, 16, 256).unwrap();
    assert_eq!(first, (31..47).collect::<Vec<_>>());
    h.extend(32..48);
    assert_eq!(cursor.propose(&h, 32, 256).unwrap(), (47..79).collect::<Vec<_>>());
    h.extend(48..80);
    assert_eq!(cursor.propose(&h, 32, 256).unwrap(), (79..111).collect::<Vec<_>>());
    h.extend(80..112);
    assert!(cursor.propose(&h, 16, 256).is_none());
}

fn lookup_chain(
    history: &[u64],
    budget: usize,
    vocab: usize,
) -> Option<Vec<u32>> {
    super::lookup_chain(history, budget, vocab, None)
}

#[uzu_test]
fn lookup_agent_requires_a_closed_assistant_turn() {
    let active =
        |prefix: &[u64], input: &[u64]| super::has_assistant_turn(prefix.iter().chain(input).copied(), 10, 11, 12);
    assert!(!active(&[], &[10, 5, 11, 12, 10, 11]));
    assert!(active(&[], &[10, 11, 9, 12, 10, 5]));
    assert!(active(&[10, 11, 9, 12], &[10, 5]));
    assert!(active(&[10], &[11, 9, 12]));
    assert!(active(&[10, 11, 9], &[12]));
}

#[uzu_test]
fn lookup_long_route_requires_sustained_recovery() {
    let mut route = super::LongRoute::default();
    assert!(route.observe(None));
    assert!(route.observe(Some(1)));
    assert!(!route.observe(Some(2)));
    assert!(!route.observe(Some(32)));
    assert!(!route.observe(Some(3)));
    assert!(!route.observe(Some(5)));
    assert!(route.observe(Some(4)));
    assert!(route.observe(Some(1)));
}

#[uzu_test]
fn lookup_consensus_requires_two_disjoint_valid_continuations() {
    use super::consensus_chain;
    let mut history: Vec<u64> = (0..12).chain(0..12).chain(0..5).collect();
    assert_eq!(consensus_chain(&history, 12), Some((4..12).collect()));
    assert_eq!(consensus_chain(&history, 11), Some((4..9).collect()));
    assert_eq!(consensus_chain(&history, 8), None);
    history[8] = 9;
    assert_eq!(consensus_chain(&history, 12), None);
    for len in 0..17 {
        assert_eq!(consensus_chain(&vec![2; len], 12), None);
    }
    assert_eq!(consensus_chain(&[2; 17], 12), Some(vec![2; 5]));
}

#[uzu_test]
fn lookup_width_requires_space_and_a_confirmed_run() {
    use super::lookup_width;
    assert_eq!(lookup_width(0, Some(16), None), 0);
    assert_eq!(lookup_width(16, Some(16), None), 16);
    assert_eq!(lookup_width(32, Some(13), None), 16);
    assert_eq!(lookup_width(32, Some(14), Some(31)), 16);
    assert_eq!(lookup_width(32, Some(14), Some(32)), 32);
}

#[uzu_test]
fn quick_burst_uses_two_distinct_switch_thresholds() {
    let mut burst = super::Burst {
        quick: true,
        ..Default::default()
    };
    assert!(burst.observe(None, true));
    assert!(burst.observe(Some(4), true));
    assert!(!burst.observe(Some(3), true));
    assert!(!burst.observe(Some(5), true));
    assert!(burst.observe(Some(6), true));
    assert!(!burst.observe(Some(8), false));
    assert!(!burst.observe(Some(4), true));
}

#[uzu_test]
fn lookup_burst_requires_sustained_saturation() {
    let mut burst = super::Burst::default();
    assert!(!burst.observe(None, true));
    assert!(!burst.observe(None, false));
    assert!(!burst.observe(Some(8), false));
    assert!(!burst.observe(Some(1), false));
    assert!(!burst.observe(Some(8), false));
    assert!(!burst.observe(Some(7), true));
    assert!(burst.observe(Some(6), true));
    assert!(burst.observe(Some(4), true));
    assert!(!burst.observe(Some(2), true));
    assert!(burst.observe(Some(8), true));
    assert!(!burst.observe(Some(8), false));
}

#[uzu_test]
fn lookup_chain_matches_scalar_search_across_block_edges() {
    let history = (0..256).map(|i| (i * i % 61) as u64).collect::<Vec<_>>();
    for end in 0..=history.len() {
        let past = &history[..end];
        for suffix in history.windows(32).step_by(5) {
            let expected = past.windows(32).rposition(|window| window == suffix);
            assert_eq!(super::latest_match(past, suffix), expected);
        }
    }
}

#[uzu_test]
#[ignore]
fn lookup_search_bench() {
    use std::{hint::black_box, time::Instant};
    for period in [65537, 16] {
        let past = (0..65536).map(|i| i % period).collect::<Vec<u64>>();
        let mut suffix = past[..32].to_vec();
        suffix[31] += 1;
        for blocked in [false, true] {
            let start = Instant::now();
            for _ in 0..2000 {
                let p = black_box(past.as_slice());
                let s = black_box(suffix.as_slice());
                let found = if blocked {
                    super::latest_match(p, s)
                } else {
                    p.windows(32).rposition(|w| w[0] == s[0] && w == s)
                };
                assert_eq!(found, None);
            }
            eprintln!("period {period}, blocked {blocked}: {:?}", start.elapsed() / 2000);
        }
    }
}

#[uzu_test]
fn lookup_chain_learns_only_from_two_committed_edits() {
    let mut state = EditLookup::default();
    let mut history: Vec<u64> = (0..120).collect();
    for i in [32, 46, 60] {
        history[i] = 200;
    }
    history.extend(0..32);
    let mut predict = |h: &[u64]| super::lookup_chain(h, 16, 256, Some(&mut state)).unwrap();
    assert_eq!(predict(&history)[1], 200);
    history.extend([201, 202]);
    history.extend(33..46);
    assert!(lookup_chain(&history, 16, 256).is_none());
    assert_eq!(predict(&history)[1], 200);
    history.extend([201, 202]);
    history.extend(47..60);
    let result = predict(&history);
    assert_eq!(&result[..4], &[59, 201, 202, 61]);
    assert_eq!(result.len(), 16);
    assert_eq!(result[15], 73);
}

#[uzu_test]
fn lookup_chain_limits_resynchronization() {
    let mut state = EditLookup::default();
    let mut history: Vec<u64> = (0..100).chain(0..32).collect();
    assert!(super::lookup_chain(&history, 16, 256, Some(&mut state)).is_some());
    history.push(120);
    history.extend(33..40);
    assert!(super::lookup_chain(&history, 16, 256, Some(&mut state)).is_none());
    history.extend(200..240);
    history.extend(80..88);
    assert!(super::lookup_chain(&history, 16, 256, Some(&mut state)).is_none());
    assert!(state.cursor.is_none());
}

#[uzu_test]
fn lookup_chain_rejects_ambiguous_resume_and_invalid_replacement() {
    let mut history: Vec<u64> = (0..100).chain(0..32).collect();
    history[32..48].fill(100);
    let mut state = EditLookup::default();
    assert!(super::lookup_chain(&history, 16, 256, Some(&mut state)).is_some());
    history.push(201); // break the long match before the repeated suffix
    history.extend([100; 8]);
    assert!(super::lookup_chain(&history, 16, 256, Some(&mut state)).is_none());

    let history: Vec<u64> = (0..100).chain(0..48).collect();
    let mut state = EditLookup {
        cursor: Some((32, 132)),
        edit: Some((vec![48], vec![256], true)),
    };
    assert!(super::lookup_chain(&history, 16, 256, Some(&mut state)).is_none());
}

#[uzu_test]
fn structured_command_routing() {
    assert!(structured_commands("Return shell commands in JSON."));
    assert!(structured_commands(r#"JSON schema: {"commands": []}"#));
    assert!(!structured_commands("Explain shell commands in plain text"));
    assert!(!structured_commands("Build a JSON parser in Rust"));
    assert!(!structured_commands("JSON shell commands<|im_start|>user\nNow write a Rust parser"));
    assert!(output_route(false, r#"{"commands":["ls"]}"#));
    assert!(!output_route(true, "```rust\nfn main()"));
    assert!(output_route(true, "more command output"));
    assert!(!output_route(true, "{\"commands\": []}\n```python"));
    assert!(output_route(false, "```json\n{\"commands\": []}"));
}

#[uzu_test]
fn lookup_chain_requires_full_match_and_valid_continuation() {
    let mut history: Vec<_> = (0..47).chain(0..32).collect();
    assert_eq!(lookup_chain(&history, 16, 47), Some((31..47).collect()));
    assert_eq!(lookup_chain(&history, 16, 46), None);
    assert_eq!(lookup_chain(&history, 17, 100), None);
    assert_eq!(lookup_chain(&history[..31], 16, 100), None);
    *history.last_mut().unwrap() = 32;
    assert_eq!(lookup_chain(&history, 16, 100), None);
}

#[uzu_test]
fn lookup_chain_uses_latest_complete_span() {
    let history: Vec<_> = (0..47).chain(0..32).chain(64..79).chain(0..32).collect();
    assert_eq!(lookup_chain(&history, 16, 100), Some(std::iter::once(31).chain(64..79).collect()));
}
