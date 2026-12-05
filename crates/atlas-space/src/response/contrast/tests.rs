//! Synthetic checks for the cross-space contrast arithmetic.

use std::collections::BTreeSet;

use serde_json::{json, Value};

use super::super::ResponseBatch;
use super::compute::{build_contrasts, outcome_for, scale_of};
use super::*;

#[allow(clippy::too_many_arguments)] // Explicit fixture coordinates make comparisons readable.
fn measurement(
    id: &str,
    space: &str,
    direction: &str,
    split: &str,
    alpha: f64,
    sign: i8,
    delta: f64,
    text_deltas: &[f64],
) -> Value {
    json!({
        "id": id,
        "baseline": format!("b.{split}"),
        "split": split,
        "space": space,
        "direction": direction,
        "alpha": alpha,
        "sign": sign,
        "status": "ready",
        "nll": 1.0 + delta,
        "baseline_nll": 1.0,
        "kl_base_to_intervention": delta.abs() / 10.0,
        "kl_intervention_to_base": delta.abs() / 12.0,
        "delta_logprob_l2": delta.abs(),
        "linearized": {"value": delta * 0.9, "formula": "f", "source": "s"},
        "per_text": text_deltas.iter().enumerate().map(|(index, delta)| json!({
            "index": index,
            "nll": 1.0 + delta,
            "baseline_nll": 1.0,
        })).collect::<Vec<_>>(),
    })
}

fn batch() -> ResponseBatch {
    let mut directions = Vec::new();
    for space in ["S1", "S2"] {
        for (kind, label) in [("task", "task"), ("null", "null")] {
            directions.push(json!({
                "id": format!("{space}.{label}"),
                "space": space,
                "kind": kind,
                "definition": "synthetic",
                "definition_split": "calibration",
                "frame": format!("{space}.frame"),
                "digest": "d",
                "seed": 1,
            }));
        }
    }
    let mut measurements = Vec::new();
    for (split, scale) in [("calibration", 1.0), ("evaluation", 1.0)] {
        for (alpha, base, task_factor) in [(0.01, 1.0, 1.0), (0.1, 10.0, 1.0)] {
            let task_a = base * task_factor;
            let task_b = task_a * 0.5 * scale;
            let null_a = base * 0.01;
            let null_b = if alpha == 0.01 {
                base * 0.01
            } else {
                base * 0.5
            };
            for (space, direction, delta) in [
                ("S1", "S1.task", task_a),
                ("S2", "S2.task", task_b),
                ("S1", "S1.null", null_a),
                ("S2", "S2.null", null_b),
            ] {
                let text_index = if direction.ends_with("task") { 0.6 } else { 0.5 };
                measurements.push(measurement(
                    &format!("{direction}.{split}.{alpha}"),
                    space,
                    direction,
                    split,
                    alpha,
                    1,
                    delta,
                    &[delta * text_index, delta * (1.0 - text_index)],
                ));
            }
        }
    }
    let value = json!({
        "schema": "atlas.response/1",
        "id": "response.synthetic",
        "model": {"architecture": "a", "revision": "r", "source": "s", "digest": "m"},
        "task": {
            "objective": "nll",
            "anchor": "last",
            "reduction": "mean",
            "output_probe": "logits",
            "metrics": ["nll"],
            "unit": "nat"
        },
        "condition": {
            "dtype": "f32",
            "device": "cpu",
            "seed": 1,
            "log_prob_dtype": "f64",
            "repeat_noise_scope": "none",
            "negative_kl_policy": "keep"
        },
        "spaces": [
            {"id": "S1", "kind": "parameter", "target": "w", "frame": "S1.frame"},
            {"id": "S2", "kind": "activation", "target": "h", "frame": "S2.frame"}
        ],
        "directions": directions,
        "baselines": [
            {"id": "b.calibration", "split": "calibration", "corpus": {
                "source": "c", "digest": "d", "rows": 2, "token_ids_digest": "t"
            }, "status": "ready", "nll": 1.0, "repeat": {"nll_abs_noise": 0.0}},
            {"id": "b.evaluation", "split": "evaluation", "corpus": {
                "source": "c", "digest": "d", "rows": 2, "token_ids_digest": "t"
            }, "status": "ready", "nll": 1.0, "repeat": {"nll_abs_noise": 0.0}}
        ],
        "measurements": measurements,
        "provenance": {
            "script": "synthetic",
            "created_at": "2026-10-24T00:00:00Z",
            "forward_count": 0
        }
    });
    ResponseBatch::from_json_value(&value).expect("synthetic batch parses")
}

fn input() -> ContrastInput {
    let batch = batch();
    ContrastInput {
        path: "synthetic.json".to_string(),
        digest: "sha256:synthetic".to_string(),
        response_id: batch.id.clone(),
        model_architecture: batch.model.architecture.clone(),
        model_revision: batch.model.revision.clone(),
        model_digest: batch.model.digest.clone(),
        task_objective: batch.task.objective.clone(),
        task_anchor: batch.task.anchor.clone(),
        task_reduction: batch.task.reduction.clone(),
        task_output_probe: batch.task.output_probe.clone(),
        unit: batch.task.unit.clone(),
        dtype: batch.condition.dtype.clone(),
        device: batch.condition.device.clone(),
        seed: batch.condition.seed,
        log_prob_dtype: batch.condition.log_prob_dtype.clone(),
        repeat_noise_scope: batch.condition.repeat_noise_scope.clone(),
        negative_kl_policy: batch.condition.negative_kl_policy.clone(),
        space_a: "S1".to_string(),
        kind_a: "parameter".to_string(),
        target_a: "w".to_string(),
        frame_a: "S1.frame".to_string(),
        space_b: "S2".to_string(),
        kind_b: "activation".to_string(),
        target_b: "h".to_string(),
        frame_b: "S2.frame".to_string(),
    }
}

fn report() -> ResponseContrastReport {
    let spec = ContrastSpec {
        space_a: "S1".to_string(),
        space_b: "S2".to_string(),
        tolerance: 0.05,
        reference_kind: Some("null".to_string()),
        readout_quantity: None,
    };
    let provenance = ContrastProvenance {
        generator: "test".to_string(),
        argv: Vec::new(),
        generated_at_unix: 0,
        recipe_digest: "0123456789abcdef".to_string(),
    };
    contrast_responses(&batch(), &spec, input(), provenance).expect("contrast computes")
}

/// 同一份合成批次，外加一个观测口径块（或什么都不加）。
fn batch_with(observation: Option<Value>) -> ResponseBatch {
    let mut value = serde_json::to_value(batch()).expect("batch serializes");
    if let Some(observation) = observation {
        value["observation"] = observation;
    }
    ResponseBatch::from_json_value(&value).expect("batch parses")
}

fn provenance() -> ContrastProvenance {
    ContrastProvenance {
        generator: "test".to_string(),
        argv: Vec::new(),
        generated_at_unix: 0,
        recipe_digest: "0123456789abcdef".to_string(),
    }
}

/// 只发布读数，便于检查口径的传递。
fn report_with_readouts(batch: &ResponseBatch) -> ResponseContrastReport {
    let spec = ContrastSpec {
        space_a: "S1".to_string(),
        space_b: "S2".to_string(),
        tolerance: 0.05,
        reference_kind: Some("null".to_string()),
        readout_quantity: Some("parameter_to_activation_scale".to_string()),
    };
    contrast_responses(batch, &spec, input(), provenance()).expect("contrast computes")
}

#[test]
fn matched_amplitude_relation_is_reported() {
    let report = report();
    assert_eq!(report.series.len(), 8);
    assert_eq!(report.contrasts.len(), 4);
    assert_eq!(report.rank_checks.len(), 4);
    assert_eq!(report.transfers.len(), 4);
    assert_eq!(report.reference.len(), 2);

    let task = report
        .contrasts
        .iter()
        .find(|item| item.kind == "task" && item.split == "calibration")
        .expect("task calibration contrast");
    assert!((task.scale.expect("scale") - 0.5).abs() < 1e-12);
    assert_eq!(
        task.relation_outcome,
        ContrastOutcome::ApproximateWithinTolerance
    );
    assert!(task.per_text_sign_agreement.expect("agreement") == 1.0);

    let null = report
        .contrasts
        .iter()
        .find(|item| item.kind == "null" && item.split == "calibration")
        .expect("null calibration contrast");
    assert_eq!(null.relation_outcome, ContrastOutcome::EquivalenceRejected);
    assert!(null.max_relative_residual.expect("residual") > 0.05);

    assert!(report.rank_checks.iter().all(|check| check.agrees));
    assert!(report.violations().is_empty(), "{:?}", report.violations());
}

#[test]
fn validation_recomputes_residual_and_outcome() {
    let mut tampered = report();
    let task = tampered
        .contrasts
        .iter_mut()
        .find(|item| item.kind == "task" && item.split == "calibration")
        .expect("task contrast");
    task.max_relative_residual = Some(0.5);
    let messages = tampered.violations();
    assert!(messages.iter().any(|message| message.contains("does not match")));

    let mut outcome = report();
    let null = outcome
        .contrasts
        .iter_mut()
        .find(|item| item.kind == "null" && item.split == "calibration")
        .expect("null contrast");
    null.relation_outcome = ContrastOutcome::ApproximateWithinTolerance;
    assert!(outcome
        .violations()
        .iter()
        .any(|message| message.contains("does not follow from its points")));
}

#[test]
fn single_point_transfers_cannot_claim_a_relation() {
    let mut tampered = report();
    let index = tampered
        .transfers
        .iter()
        .position(|transfer| transfer.relation_outcome == ContrastOutcome::ApproximateWithinTolerance)
        .expect("an accepted transfer");
    tampered.transfers[index].fit_n = 1;
    assert!(tampered.violations().iter().any(|message| message
        .contains("does not follow from the test points")));
}

#[test]
fn duplicate_direction_kinds_are_incomparable() {
    let mut value = serde_json::to_value(batch()).expect("batch serializes");
    let directions = value
        .get_mut("directions")
        .and_then(Value::as_array_mut)
        .expect("directions");
    directions.push(json!({
        "id": "S2.task.duplicate",
        "space": "S2",
        "kind": "task",
        "definition": "duplicate",
        "definition_split": "calibration",
        "frame": "S2.frame",
        "digest": "d",
        "seed": 2,
    }));
    let batch = ResponseBatch::from_json_value(&value).expect("batch parses");
    let spec = ContrastSpec {
        space_a: "S1".to_string(),
        space_b: "S2".to_string(),
        tolerance: 0.05,
        reference_kind: None,
        readout_quantity: None,
    };
    let report = contrast_responses(
        &batch,
        &spec,
        input(),
        ContrastProvenance {
            generator: "test".to_string(),
            argv: Vec::new(),
            generated_at_unix: 0,
            recipe_digest: "0123456789abcdef".to_string(),
        },
    )
    .expect("contrast computes");
    assert!(report
        .incomparable
        .iter()
        .any(|item| item.reason.contains("ambiguous")));
    assert!(report.contrasts.iter().all(|item| item.kind != "task"));
}

// ---------------------------------------------------------------------------
// 观测口径：未提供 ≠ 相同；出处由产出路径决定，不由输入字段声明
// ---------------------------------------------------------------------------

const CONTEXT_KEYS: [&str; 7] = [
    "samples",
    "eval_pos",
    "invocation",
    "phase",
    "cache_position",
    "source_dtype",
    "device",
];

#[test]
fn readouts_without_an_observation_block_stay_unknown() {
    let report = report_with_readouts(&batch_with(None));
    assert!(!report.readouts.is_empty());
    let observation = report.observation.as_ref().expect("报告总带口径块");
    assert_eq!(observation.origin, ContextOrigin::Unknown);
    assert!(observation.witness.is_none());
    for readout in &report.readouts {
        assert_eq!(readout.context_origin, ContextOrigin::Unknown);
        // 键集必须齐全：缺失写成 null，比较时才能点名缺的是哪个事实。
        for key in CONTEXT_KEYS {
            assert!(
                readout.measurement_context.get(key) == Some(&Value::Null),
                "{key} 应保留 null：{:?}",
                readout.measurement_context
            );
        }
        assert_eq!(readout.measurement_context.len(), CONTEXT_KEYS.len());
    }
    assert!(report.violations().is_empty(), "{:?}", report.violations());
}

#[test]
fn a_declared_observation_block_fills_the_readout_context_but_not_the_witness() {
    let observation = json!({
        "samples": [{"index": 0, "token_sha256": "sha256:row0"}],
        "eval_pos": [0, 1],
        "invocation": 2,
        "phase": "decode",
        "cache_position": 5,
        "dtype": "float32",
        "device": "cpu"
    });
    let report = report_with_readouts(&batch_with(Some(observation)));
    let recorded = report.observation.as_ref().expect("口径块");
    assert_eq!(recorded.origin, ContextOrigin::Declared);
    assert!(recorded.witness.is_none());
    for readout in &report.readouts {
        assert_eq!(readout.context_origin, ContextOrigin::Declared);
        let context = &readout.measurement_context;
        assert_eq!(context["samples"], json!([{"index": 0, "token_sha256": "sha256:row0", "batch_sha256": null}]));
        assert_eq!(context["eval_pos"], json!({"selection": "explicit", "positions": [0, 1]}));
        assert_eq!(context["invocation"], json!({"selection": "index", "index": 2}));
        assert_eq!(context["phase"], json!("decode"));
        assert_eq!(context["cache_position"], json!(5));
        assert_eq!(context["source_dtype"], json!("float32"));
        assert_eq!(context["device"], json!("cpu"));
    }
    assert!(report.violations().is_empty(), "{:?}", report.violations());
}

#[test]
fn batch_identity_survives_response_and_contrast() {
    let report = report_with_readouts(&batch_with(Some(json!({
        "samples": [{"index": 0, "token_sha256": "tokens", "batch_sha256": "batch"}]
    }))));
    let sample = &report.readouts[0].measurement_context["samples"][0];
    assert_eq!(sample["token_sha256"], "tokens");
    assert_eq!(sample["batch_sha256"], "batch");
    assert_eq!(report.readouts[0].context_origin, ContextOrigin::Declared);
    assert!(report.violations().is_empty(), "{:?}", report.violations());
}

#[test]
fn readouts_use_their_contributing_split_observations() {
    let mut input = batch();
    for baseline in &mut input.baselines {
        baseline.meta.insert("observation".into(), json!({
            "samples": [{"index": 0, "token_sha256": baseline.split, "batch_sha256": baseline.split}],
            "eval_pos": [if baseline.split == "calibration" { 1 } else { 2 }],
            "batch_identity": "sha256:test"
        }));
    }
    for measurement in &mut input.measurements {
        let observation = input.baselines.iter().find(|b| b.id == measurement.baseline).unwrap().meta["observation"].clone();
        measurement.meta.insert("observation".into(), observation);
    }
    let report = report_with_readouts(&input);
    for readout in &report.readouts {
        let position = if readout.split == "calibration" { 1 } else { 2 };
        assert_eq!(readout.measurement_context["eval_pos"]["positions"], json!([position]));
        assert_eq!(readout.measurement_context["batch_identity"], "sha256:test");
        assert_eq!(readout.context_origin, ContextOrigin::Declared);
    }
    assert!(report.violations().is_empty(), "{:?}", report.violations());

    input.measurements[0].meta.remove("observation");
    let partial = report_with_readouts(&input);
    let task = partial.readouts.iter().find(|r| r.kind == "task" && r.split == "calibration").unwrap();
    assert_eq!(task.context_origin, ContextOrigin::Unknown);
    assert_eq!(task.measurement_context["samples"], Value::Null);
    assert!(partial.violations().is_empty(), "{:?}", partial.violations());
}

#[test]
fn a_partial_observation_block_keeps_the_missing_facets_null() {
    let report = report_with_readouts(&batch_with(Some(json!({
        "eval_pos": [1],
        "device": "cpu"
    }))));
    for readout in &report.readouts {
        assert_eq!(readout.measurement_context["eval_pos"], json!({"selection": "explicit", "positions": [1]}));
        assert_eq!(readout.measurement_context["device"], json!("cpu"));
        for key in ["samples", "invocation", "phase", "cache_position", "source_dtype"] {
            assert_eq!(readout.measurement_context[key], Value::Null, "{key}");
        }
    }
    assert!(report.violations().is_empty(), "{:?}", report.violations());
}

#[test]
fn a_batch_cannot_declare_its_own_caliber_a_witness() {
    // 批次里写 `origin` / `witness` 没有任何作用：`ResponseObservation` 没有这些字段，
    // 出处只能由产出路径判定。这里断言「写了也不升级」。
    let report = report_with_readouts(&batch_with(Some(json!({
        "eval_pos": [0],
        "device": "cpu",
        "origin": "witness",
        "witness": {"artifact": "hand-written.json", "digest": "sha256:x", "schema": "atlas.bundle/2"}
    }))));
    let recorded = report.observation.as_ref().expect("口径块");
    assert_eq!(recorded.origin, ContextOrigin::Declared);
    assert!(recorded.witness.is_none());
    assert!(report
        .readouts
        .iter()
        .all(|readout| readout.context_origin == ContextOrigin::Declared));
    assert!(report.violations().is_empty(), "{:?}", report.violations());
}

#[test]
fn a_readout_cannot_upgrade_its_own_origin_or_rewrite_the_caliber() {
    let mut upgraded = report_with_readouts(&batch_with(Some(json!({"eval_pos": [0], "device": "cpu"}))));
    upgraded.readouts[0].context_origin = ContextOrigin::Witness;
    assert!(upgraded
        .violations()
        .iter()
        .any(|message| message.contains("context_origin")));

    let mut rewritten = report_with_readouts(&batch_with(Some(json!({"eval_pos": [0], "device": "cpu"}))));
    rewritten.readouts[0]
        .measurement_context
        .insert("eval_pos".into(), json!({"selection": "explicit", "positions": [9]}));
    let messages = rewritten.violations();
    assert!(
        messages
            .iter()
            .any(|message| message.contains("measurement_context") && message.contains("eval_pos")),
        "{messages:?}"
    );

    // 报告没有任何口径块，读数却声明了口径：只能来自手写。
    let mut orphan = report_with_readouts(&batch());
    orphan.observation = None;
    assert!(orphan
        .violations()
        .iter()
        .any(|message| message.contains("records no observation block")));

    // 报告声称见证却没有见证记录。
    let mut witnessed = report_with_readouts(&batch_with(Some(json!({"eval_pos": [0]}))));
    if let Some(observation) = witnessed.observation.as_mut() {
        observation.origin = ContextOrigin::Witness;
    }
    assert!(witnessed
        .violations()
        .iter()
        .any(|message| message.contains("no witness record")));
}

#[test]
fn an_old_report_without_observation_still_validates() {
    let report = report_with_readouts(&batch_with(Some(json!({"eval_pos": [0]}))));
    let mut value = serde_json::to_value(&report).expect("report serializes");
    value.as_object_mut().expect("object").remove("observation");
    for readout in value["readouts"].as_array_mut().expect("readouts") {
        let readout = readout.as_object_mut().expect("readout");
        readout.remove("measurement_context");
        readout.remove("context_origin");
    }
    let old = ResponseContrastReport::from_json_value(&value).expect("旧产物可读");
    assert!(old.observation.is_none());
    assert!(old
        .readouts
        .iter()
        .all(|readout| readout.context_origin == ContextOrigin::Unknown
            && readout.measurement_context.is_empty()));
    assert!(old.violations().is_empty(), "{:?}", old.violations());
}

fn measured_point(alpha: f64, delta: f64) -> SeriesPoint {
    SeriesPoint {
        alpha,
        delta_nll: delta,
        forward_kl: None,
        reverse_kl: None,
        delta_logprob_l2: None,
        linearized: None,
        per_text: Vec::new(),
    }
}

#[test]
fn a_degenerate_scale_reports_no_residual_instead_of_a_perfect_match() {
    // 符号相反 ⇒ 拟合尺度 ≤ 0 ⇒ 残差不存在。
    // 0.0 在这套语义里恰是「完全吻合」（residual ≤ tolerance ⇒ ApproximateWithinTolerance），
    // 所以没算出来的残差必须报 None，不能报 0.0。
    let points = vec![
        ContrastPoint {
            alpha: 0.01,
            a: 1.0,
            b: -1.0,
            ratio: Some(-1.0),
            residual: None,
        },
        ContrastPoint {
            alpha: 0.1,
            a: 2.0,
            b: -2.0,
            ratio: Some(-1.0),
            residual: None,
        },
    ];
    let scale = scale_of(&points).expect("退化尺度仍是拟合出来的尺度");
    assert!(scale <= 0.0, "{scale}");
    let (outcome, reason, residual) = outcome_for(&points, Some(scale), 0.05);
    assert_eq!(outcome, ContrastOutcome::EquivalenceRejected);
    assert!(reason.expect("reason").contains("not positive"));
    assert!(
        residual.is_none(),
        "尺度退化时残差不存在，必须报 None 而不是 0.0（0.0 会被读成完全吻合）"
    );
}

#[test]
fn a_sign_flipped_contrast_pair_publishes_no_residual() {
    // 端到端：符号相反的两个空间，报告里的 max_relative_residual 必须缺席，裁决仍是拒绝。
    let series = vec![
        ResponseSeries {
            space: "S1".to_string(),
            direction: "S1.task".to_string(),
            kind: "task".to_string(),
            split: "calibration".to_string(),
            sign: 1,
            status: "ready".to_string(),
            points: vec![measured_point(0.01, 1.0), measured_point(0.1, 2.0)],
            growth: None,
            linearized: None,
            negative_kl_texts: 0,
            nonfinite: false,
        },
        ResponseSeries {
            space: "S2".to_string(),
            direction: "S2.task".to_string(),
            kind: "task".to_string(),
            split: "calibration".to_string(),
            sign: 1,
            status: "ready".to_string(),
            points: vec![measured_point(0.01, -1.0), measured_point(0.1, -2.0)],
            growth: None,
            linearized: None,
            negative_kl_texts: 0,
            nonfinite: false,
        },
    ];
    let spec = ContrastSpec {
        space_a: "S1".to_string(),
        space_b: "S2".to_string(),
        tolerance: 0.05,
        reference_kind: None,
        readout_quantity: None,
    };
    let mut missing: Vec<String> = Vec::new();
    let mut incomparable: Vec<IncomparableItem> = Vec::new();
    let pairs = build_contrasts(
        &series,
        &spec,
        &BTreeSet::new(),
        &mut missing,
        &mut incomparable,
    );
    assert_eq!(pairs.len(), 1, "{pairs:#?}");
    assert_eq!(pairs[0].relation_outcome, ContrastOutcome::EquivalenceRejected);
    assert!(
        pairs[0].max_relative_residual.is_none(),
        "尺度退化的对比不得发布残差读数（0.0 会被读成完全吻合）"
    );
}
