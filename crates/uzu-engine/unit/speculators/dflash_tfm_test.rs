use uzu_engine_macros::uzu_test;

use super::{DFlashTfmTreeConstructionMethod, DFlashTfmTreeShape};

fn weaver_shape(construction_method: &str) -> DFlashTfmTreeShape {
    serde_json::from_str(&format!(
        r#"{{"tree_budget":16,"max_tree_depth":16,"dflash_depth_override":null,"construction_method":{construction_method}}}"#
    ))
    .unwrap()
}

/// A shape without `prune_sigma` prunes with noise scale 1.5, `null` turns the noise off, and a number is the scale
/// itself, 0 included: parsing does not reinterpret it, the shape check rejects it.
#[uzu_test]
fn weaver_shape_prune_sigma_is_optional() {
    let weaver = |prune_sigma| DFlashTfmTreeConstructionMethod::Weaver {
        rounds: 16,
        expand_per_round: 4,
        expand_width: 4,
        prune_sigma,
        prompt_lookup: false,
    };
    let method = |prune_sigma: &str| {
        format!(r#"{{"type":"Weaver","rounds":16,"expand_per_round":4,"expand_width":4{prune_sigma}}}"#)
    };
    for (field, expected) in [
        ("", Some(1.5)),
        (r#","prune_sigma":null"#, None),
        (r#","prune_sigma":1.5"#, Some(1.5)),
        (r#","prune_sigma":2"#, Some(2.0)),
        (r#","prune_sigma":0"#, Some(0.0)),
    ] {
        assert_eq!(weaver_shape(&method(field)).construction_method, weaver(expected), "{field:?}");
    }
}

#[uzu_test]
fn weaver_copy_proposals_are_opt_in() {
    let default = weaver_shape(r#"{"type":"Weaver","rounds":8,"expand_per_round":4,"expand_width":4}"#);
    assert_eq!(default.lookup_budget(), 0);
    let mut compact =
        weaver_shape(r#"{"type":"Weaver","rounds":8,"expand_per_round":4,"expand_width":4,"prompt_lookup":true}"#);
    compact.tree_budget = 8;
    compact.draft_rows = Some(97920);
    assert_eq!(compact.lookup_budget(), 16);
    let json = serde_json::to_string(&compact).unwrap();
    assert_eq!(serde_json::from_str::<DFlashTfmTreeShape>(&json).unwrap(), compact);
}

#[uzu_test]
fn selector_defaults_preserve_original_proposal() {
    let shape = weaver_shape(r#"{"type":"Selector","candidates":16,"max_children":4}"#);
    assert_eq!(shape.lookup_budget(), 0);
    assert_eq!(
        shape.construction_method,
        DFlashTfmTreeConstructionMethod::Selector {
            candidates: 16,
            max_children: 4,
            noise_gain: 1.0,
            noise_decay: 0.0,
            noise_cap: None,
            sampled_transition_gain: 1.0,
            sampled_min_path: 0.0,
            sampled_repeat_cost: 1.0,
            sampled_yield_guard: None,
            prompt_lookup: false
        }
    );
}

#[uzu_test]
fn selector_guard_restores_unpruned_proposals_only_for_predictable_spans() {
    let base = weaver_shape(
        r#"{"type":"Selector","candidates":32,"max_children":4,"noise_cap":4,"sampled_transition_gain":0.75,"sampled_min_path":0.06,"sampled_yield_guard":3.5}"#,
    );
    let mut shape = base.clone();
    shape.adapt_to_yield(2.8);
    assert_eq!(shape, base);
    shape.adapt_to_yield(3.5);
    assert_eq!(
        shape,
        weaver_shape(r#"{"type":"Selector","candidates":32,"max_children":4,"sampled_yield_guard":3.5}"#)
    );
}

/// A shape written back to JSON reads as the same shape, with the noise on or off.
#[uzu_test]
fn weaver_shape_prune_sigma_round_trips() {
    for prune_sigma in [Some(1.5), Some(2.0), None] {
        let shape = DFlashTfmTreeShape {
            tree_budget: 16,
            max_tree_depth: 16,
            dflash_depth_override: None,
            construction_method: DFlashTfmTreeConstructionMethod::Weaver {
                rounds: 16,
                expand_per_round: 4,
                expand_width: 4,
                prune_sigma,
                prompt_lookup: false,
            },
            draft_rows: None,
        };
        let json = serde_json::to_string(&shape).unwrap();
        assert_eq!(serde_json::from_str::<DFlashTfmTreeShape>(&json).unwrap(), shape, "{json}");
    }
}
