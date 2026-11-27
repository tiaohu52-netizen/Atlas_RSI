use super::*;
use serde_json::json;

fn valid_batch() -> ResponseBatch {
    serde_json::from_value(json!({
        "schema": SCHEMA_RESPONSE,
        "id": "pilot",
        "model": {"architecture": "any", "revision": "r", "source": "m", "digest": "d"},
        "task": {
            "objective": "nll", "anchor": "last", "reduction": "mean",
            "output_probe": "log_softmax", "metrics": ["nll", "kl"], "unit": "nat"
        },
        "condition": {
            "dtype": "float32", "device": "cpu", "seed": 1, "log_prob_dtype": "float64",
            "repeat_noise_scope": "repeat only", "negative_kl_policy": "preserve and flag"
        },
        "spaces": [{"id": "s", "kind": "future_space", "target": "node", "frame": "native"}],
        "directions": [{
            "id": "d", "space": "s", "kind": "future_direction", "definition": "custom",
            "definition_split": "calibration", "frame": "native", "digest": "dd", "seed": 1,
            "norm": 1.0, "dot_with_task": 0.0
        }],
        "baselines": [{
            "id": "b", "split": "calibration", "status": "ready", "nll": 1.0,
            "corpus": {"source": "p", "digest": "p", "rows": 1, "token_ids_digest": "t", "positions": [0], "target_token_ids": [2]},
            "repeat": {
                "nll": 1.0, "nll_abs_noise": 0.0, "kl_base_to_repeat": 0.0, "kl_repeat_to_base": 0.0,
                "per_text": [{"index": 0, "nll": 1.0, "repeat_nll": 1.0, "nll_abs_noise": 0.0, "kl_base_to_repeat": 0.0, "kl_repeat_to_base": 0.0}]
            }
        }],
        "measurements": [{
            "id": "m", "baseline": "b", "split": "calibration", "space": "s", "direction": "d",
            "alpha": 0.1, "sign": 1, "status": "ready", "nll": 1.1, "baseline_nll": 1.0,
            "kl_base_to_intervention": 0.01, "kl_intervention_to_base": 0.02, "delta_logprob_l2": 0.2,
            "linearized": {"value": 0.1, "formula": "alpha*g", "source": "gradient"},
            "per_text": [{"index": 0, "nll": 1.1, "baseline_nll": 1.0, "kl_base_to_intervention": 0.01, "kl_intervention_to_base": 0.02, "delta_logprob_l2": 0.2}],
            "numerical_diagnostics": {"negative_forward_kl_texts": [], "negative_reverse_kl_texts": [], "nonfinite": false}
        }],
        "provenance": {
            "script": "measure.py", "script_digest": "s", "argv": ["measure.py"], "created_at": "now",
            "events_digest": "e", "directions_digest": "d", "forward_count": 3
        }
    }))
    .unwrap()
}

#[test]
fn valid_open_batch_has_no_violations() {
    assert!(valid_batch().violations().is_empty());
}

#[test]
fn dangling_references_and_missing_frames_are_rejected() {
    let mut batch = valid_batch();
    batch.spaces[0].frame.clear();
    batch.measurements[0].baseline = "missing".to_string();
    batch.directions[0].space = "missing".to_string();
    let violations = batch.violations();
    assert!(violations.iter().any(|message| message.contains("space.frame")));
    assert!(violations.iter().any(|message| message.contains("missing baseline")));
    assert!(violations.iter().any(|message| message.contains("missing space")));
}

#[test]
fn partial_values_are_preserved_with_a_reason() {
    let mut batch = valid_batch();
    {
        let measurement = &mut batch.measurements[0];
        measurement.status = ResponseStatus::Partial;
        measurement.reason = Some("KL backend unavailable".to_string());
        measurement.values.kl_base_to_intervention = None;
        measurement.values.kl_intervention_to_base = None;
        measurement.per_text.clear();
    }
    assert!(batch.violations().is_empty());
    batch.measurements[0].reason = None;
    assert!(!batch.violations().is_empty());
}

#[test]
fn negative_kl_is_preserved_but_must_be_flagged() {
    let mut batch = valid_batch();
    batch.measurements[0].values.kl_base_to_intervention = Some(-1e-9);
    batch.measurements[0].per_text[0].values.kl_base_to_intervention = Some(-1e-9);
    assert!(batch.violations().iter().any(|message| message.contains("negative")));
    batch.measurements[0]
        .numerical_diagnostics
        .negative_forward_kl_texts
        .push(0);
    assert!(batch.violations().is_empty());
}

#[test]
fn parameter_execution_requires_exact_restoration() {
    let mut batch = valid_batch();
    batch.spaces[0].kind = "parameter".to_string();
    assert!(batch.violations().iter().any(|message| message.contains("parameter_restored")));
    batch.provenance.parameter_restored = Some(true);
    assert!(batch.violations().is_empty());
}

#[test]
fn ready_baseline_cannot_hide_missing_repeat_evidence() {
    let mut batch = valid_batch();
    batch.baselines[0].repeat = None;
    assert!(batch.violations().iter().any(|message| message.contains("repeat evidence")));
    batch.baselines[0].status = ResponseStatus::Partial;
    batch.baselines[0].reason = Some("repeat not executed".to_string());
    assert!(batch
        .violations()
        .iter()
        .any(|message| message.contains("requires a ready baseline")));
}
