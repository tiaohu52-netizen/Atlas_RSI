//! Unit evaluation, transport and composition contract tests.

use std::collections::BTreeMap;

use atlas_core::identity::ValueIdentity;
use atlas_core::{OpenName, Scope, Unit};
use atlas_process::{
    compose_units, evaluate_unit, transport_unit, ObservationFn, UnitComposition,
    UnitCompositionRequest, UnitEvaluateRequest, UnitResult, UnitSignal, UnitTransport,
    UnitTransportRequest, SCHEMA_UNIT_COMPOSITION_REQUEST, SCHEMA_UNIT_EVALUATE_REQUEST,
    SCHEMA_UNIT_RESULT, SCHEMA_UNIT_TRANSPORT_REQUEST,
};
use atlas_space::{UnitBoundary, UnitDecl, SCHEMA_UNIT};
use serde_json::Map;

fn unit_declaration(id: &str, region: &str) -> UnitDecl {
    UnitDecl {
        schema: SCHEMA_UNIT.into(),
        id: id.into(),
        kind: OpenName::new("function"),
        label: None,
        region: vec![region.into()],
        input_domain: Some("ctx".into()),
        history_window: None,
        observation_quantity: "nll".into(),
        observation_unit: Unit::from_name("nat/token"),
        boundary: UnitBoundary {
            in_ports: Vec::new(),
            out_ports: Vec::new(),
            upstream_units: Vec::new(),
            downstream_units: Vec::new(),
            bypasses: Vec::new(),
            bypass_undeclared: false,
        },
        budget: None,
        meta: Map::new(),
    }
}

fn observation() -> ObservationFn {
    ObservationFn {
        quantity: "nll".into(),
        unit: Unit::from_name("nat/token"),
        estimator: "mean".into(),
    }
}

fn signal(value: f64) -> UnitSignal {
    estimator_signal("mean", value)
}

fn estimator_signal(estimator: &str, value: f64) -> UnitSignal {
    let mut provenance = Map::new();
    provenance.insert("source".into(), "fixture".into());
    UnitSignal {
        value,
        unit: Unit::from_name("nat/token"),
        estimator: estimator.into(),
        provenance,
    }
}

fn unit_request(with_baseline: bool) -> UnitEvaluateRequest {
    let mut signals = BTreeMap::new();
    signals.insert("p1".to_string(), signal(2.0));
    let baseline = with_baseline.then(|| {
        let mut values = BTreeMap::new();
        values.insert("p1".to_string(), signal(1.0));
        values
    });
    UnitEvaluateRequest {
        schema: SCHEMA_UNIT_EVALUATE_REQUEST.into(),
        unit: unit_declaration("u1", "p1"),
        observation_fn: observation(),
        signals,
        baseline,
    }
}

fn identity_for(unit: &UnitDecl) -> ValueIdentity {
    ValueIdentity {
        quantity: Some(unit.observation_quantity.clone()),
        pathway: unit.kind.as_str().to_string(),
        scope: Scope::NotApplicable,
        unit: unit.observation_unit.clone(),
        estimator: "mean".into(),
        model: None,
        corpus: None,
        condition: unit.input_domain.clone(),
        variable: None,
        task: None,
        frame: None,
    }
}

fn result_for(unit: &UnitDecl, value: f64, status: &str) -> UnitResult {
    let response = (status == "ok" || status == "undetermined").then(|| {
        atlas_process::UnitResponse {
            value,
            reference: 0.0,
            uncertainty: None,
            provenance: Map::new(),
        }
    });
    UnitResult {
        schema: SCHEMA_UNIT_RESULT.into(),
        unit_id: unit.id.clone(),
        status: status.into(),
        identity: identity_for(unit),
        region: unit.region.clone(),
        history_window: None,
        response,
        missing_signals: Vec::new(),
        missing_baseline: Vec::new(),
        bypass_unresolved: false,
        reason: (status != "ok").then(|| "declared reason".into()),
        provenance: Map::new(),
    }
}

#[test]
fn unit_evaluate_reports_ok_only_with_signals_and_baseline() {
    let ok = evaluate_unit(&unit_request(true));
    assert_eq!(ok.status, "ok");
    assert_eq!(ok.identity.estimator, "mean");
    assert_eq!(ok.region, vec!["p1"]);
    let response = ok.response.unwrap();
    assert_eq!(response.value, 1.0);
    assert_eq!(response.reference, 1.0);
    assert!(response.provenance.contains_key("signals"));

    let partial = evaluate_unit(&unit_request(false));
    assert_eq!(partial.status, "partial");
    assert!(partial.response.is_none());
    assert!(partial.reason.unwrap().contains("baseline"));

    let mut missing = unit_request(true);
    missing.signals.clear();
    let partial = evaluate_unit(&missing);
    assert_eq!(partial.status, "partial");
    assert_eq!(partial.missing_signals, vec!["p1"]);
    assert!(partial.missing_baseline.is_empty());
}

#[test]
fn unit_evaluate_never_hides_an_undeclared_bypass() {
    let mut request = unit_request(true);
    request.unit.boundary.bypass_undeclared = true;
    let result = evaluate_unit(&request);
    assert_eq!(result.status, "undetermined");
    assert!(result.bypass_unresolved);
    assert!(result.response.is_some());
    assert!(result.reason.unwrap().contains("旁路"));
}

#[test]
fn unit_evaluate_implements_declared_estimators_and_defers_unknown() {
    for estimator in ["median", "max", "min", "sum"] {
        let mut request = unit_request(true);
        request.observation_fn.estimator = estimator.into();
        request.signals.get_mut("p1").unwrap().estimator = estimator.into();
        request.baseline.as_mut().unwrap().get_mut("p1").unwrap().estimator = estimator.into();
        let result = evaluate_unit(&request);
        assert_eq!(result.status, "ok", "estimator {estimator}: {result:?}");
    }

    // 解析不到公式的估计量是 Atlas 的公式数据缺口：留给后续公式行，
    // 返回既不是 `error` 也不是 `ok` 的延后判定，绝不静默给一个默认聚合。
    let mut request = unit_request(true);
    request.observation_fn.estimator = "bogus".into();
    request.signals.get_mut("p1").unwrap().estimator = "bogus".into();
    let result = evaluate_unit(&request);
    assert_ne!(result.status, "error", "未知 estimator 不再是硬错误: {result:?}");
    assert_ne!(result.status, "ok");
    assert_eq!(result.status, "undetermined", "{result:?}");
    assert!(result.response.is_none());
    let reason = result.reason.unwrap();
    assert!(reason.contains("bogus"), "{reason}");
    assert!(reason.contains("公式"), "缺口必须说明补一行公式即可: {reason}");
}

/// 公式路径必须给出与旧手写 `aggregate` 逐位一致的数字（已钉住的聚合值不允许漂移）。
#[test]
fn unit_evaluate_formula_path_matches_hand_written_aggregates() {
    // 参照实现：改动前 evaluate.rs 里手写 `aggregate` 的算法，原样保留在此用于比对。
    fn hand_written(signals: &[f64], estimator: &str) -> f64 {
        let sum = signals.iter().sum::<f64>();
        match estimator {
            "mean" => sum / signals.len() as f64,
            "sum" => sum,
            "max" => signals.iter().copied().reduce(f64::max).unwrap(),
            "min" => signals.iter().copied().reduce(f64::min).unwrap(),
            "median" => {
                let mut sorted = signals.to_vec();
                sorted.sort_by(|left, right| left.total_cmp(right));
                let mid = sorted.len() / 2;
                if sorted.len() % 2 == 0 {
                    (sorted[mid - 1] + sorted[mid]) / 2.0
                } else {
                    sorted[mid]
                }
            }
            other => unreachable!("参照实现只覆盖已知 estimator: {other}"),
        }
    }

    let cases = [
        ("mean", vec![0.1, 0.2, 0.3], vec![0.2, 0.4, 0.7]),
        ("median", vec![4.0, 1.0, 3.0, 2.0], vec![8.0, 2.0, 6.0, 4.0]),
        ("max", vec![1.5, 9.25, 3.0], vec![2.0, 7.0, 7.5]),
        ("min", vec![1.5, 9.25, 3.0], vec![2.0, 7.0, 7.5]),
        ("sum", vec![0.1, 0.2, 0.3], vec![0.2, 0.4, 0.7]),
    ];
    for (estimator, current, base) in cases {
        let region: Vec<String> = (0..current.len()).map(|index| format!("e{index}")).collect();
        let mut unit = unit_declaration("u1", "e0");
        unit.region = region.clone();
        let mut signals = BTreeMap::new();
        let mut baseline = BTreeMap::new();
        for (index, id) in region.iter().enumerate() {
            signals.insert(id.clone(), estimator_signal(estimator, current[index]));
            baseline.insert(id.clone(), estimator_signal(estimator, base[index]));
        }
        let request = UnitEvaluateRequest {
            schema: SCHEMA_UNIT_EVALUATE_REQUEST.into(),
            unit,
            observation_fn: ObservationFn {
                quantity: "nll".into(),
                unit: Unit::from_name("nat/token"),
                estimator: estimator.into(),
            },
            signals,
            baseline: Some(baseline),
        };
        let result = evaluate_unit(&request);
        assert_eq!(result.status, "ok", "{estimator}: {result:?}");
        let response = result.response.unwrap();
        assert_eq!(
            response.reference,
            hand_written(&base, estimator),
            "{estimator} baseline 聚合漂移"
        );
        assert_eq!(
            response.value,
            hand_written(&current, estimator) - hand_written(&base, estimator),
            "{estimator} 响应漂移"
        );
    }
}

#[test]
fn unit_evaluate_rejects_signal_identity_mismatch() {
    let mut unit_mismatch = unit_request(true);
    unit_mismatch.signals.get_mut("p1").unwrap().unit = Unit::from_name("count");
    let result = evaluate_unit(&unit_mismatch);
    assert_eq!(result.status, "undetermined");
    assert!(result.response.is_none());
    assert!(result.reason.unwrap().contains("unit"));

    let mut estimator_mismatch = unit_request(true);
    estimator_mismatch.signals.get_mut("p1").unwrap().estimator = "max".into();
    let result = evaluate_unit(&estimator_mismatch);
    assert_eq!(result.status, "undetermined");
    assert!(result.reason.unwrap().contains("estimator"));
}

#[test]
fn unit_evaluate_rejects_non_finite_signal() {
    let mut request = unit_request(true);
    request.signals.get_mut("p1").unwrap().value = f64::NAN;
    let result = evaluate_unit(&request);
    assert_eq!(result.status, "error");
    assert!(result.response.is_none());
}

fn transport_request(status: &str) -> UnitTransportRequest {
    let unit_a = unit_declaration("u1", "p1");
    let unit_b = unit_declaration("u2", "p2");
    UnitTransportRequest {
        schema: SCHEMA_UNIT_TRANSPORT_REQUEST.into(),
        result_a: result_for(&unit_a, 1.0, "ok"),
        result_b: result_for(&unit_b, 1.0, "ok"),
        unit_a,
        unit_b,
        transport: UnitTransport {
            id: "t1".into(),
            from_unit: "u1".into(),
            to_unit: "u2".into(),
            kind: "identity".into(),
            validation_refs: vec!["work/transport_check.json".into()],
            status: status.into(),
            domain: "synthetic copy task".into(),
            tolerance: 1e-9,
        },
    }
}

#[test]
fn unit_transport_needs_a_validated_transport_with_evidence() {
    for status in ["proposed", "invalidated"] {
        let result = transport_unit(&transport_request(status));
        assert_eq!(result.status, "undetermined");
        assert!(result.reason.unwrap().contains("validated"));
    }

    let mut no_refs = transport_request("validated");
    no_refs.transport.validation_refs.clear();
    let result = transport_unit(&no_refs);
    assert_eq!(result.status, "undetermined");
    assert!(result.reason.unwrap().contains("validation_refs"));

    let validated = transport_unit(&transport_request("validated"));
    assert_eq!(validated.status, "comparable");
    assert_eq!(validated.outcome, "approximate_within_tolerance");
    assert_eq!(validated.difference, Some(0.0));
    assert_eq!(validated.transport_status, "validated");
}

#[test]
fn unit_transport_refuses_non_ok_source_results() {
    let mut request = transport_request("validated");
    request.result_a.status = "undetermined".into();
    request.result_a.reason = Some("source bypass".into());
    let result = transport_unit(&request);
    assert_eq!(result.status, "undetermined");
    assert!(result.difference.is_none());
    assert!(result.reason.unwrap().contains("非 ok"));

    request.result_a.status = "partial".into();
    let result = transport_unit(&request);
    assert_eq!(result.status, "undetermined");

    request.result_a.status = "ok".into();
    request.result_a.bypass_unresolved = true;
    let result = transport_unit(&request);
    assert_eq!(result.status, "undetermined");
}

#[test]
fn unit_transport_binds_endpoints_and_result_ids() {
    let mut wrong_endpoint = transport_request("validated");
    wrong_endpoint.transport.from_unit = "nope".into();
    let result = transport_unit(&wrong_endpoint);
    assert_eq!(result.status, "undetermined");
    assert!(result.reason.unwrap().contains("端点"));

    let mut wrong_result = transport_request("validated");
    wrong_result.result_a.unit_id = "u_wrong".into();
    let result = transport_unit(&wrong_result);
    assert_eq!(result.status, "undetermined");
    assert!(result.reason.unwrap().contains("unit_id"));

    let mut wrong_binding = transport_request("validated");
    wrong_binding.result_b.identity.condition = Some("other".into());
    let result = transport_unit(&wrong_binding);
    assert_eq!(result.status, "undetermined");
    assert!(result.reason.unwrap().contains("condition"));
}

#[test]
fn unit_transport_refuses_mismatched_quantity_or_unit() {
    let mut quantity = transport_request("validated");
    quantity.unit_b.observation_quantity = "accuracy".into();
    quantity.result_b.identity.quantity = Some("accuracy".into());
    let result = transport_unit(&quantity);
    assert_eq!(result.status, "incomparable");
    assert!(result.difference.is_none());

    let mut unit = transport_request("validated");
    unit.unit_b.observation_unit = Unit::from_name("count");
    unit.result_b.identity.unit = Unit::from_name("count");
    let result = transport_unit(&unit);
    assert_eq!(result.status, "incomparable");
    assert!(result.difference.is_none());
}

#[test]
fn unit_transport_without_response_is_undetermined() {
    let mut request = transport_request("validated");
    request.result_b.response = None;
    let result = transport_unit(&request);
    assert_eq!(result.status, "undetermined");
}

#[test]
fn unit_transport_reports_rejected_equivalence_without_hiding_difference() {
    let mut request = transport_request("validated");
    request.result_b = result_for(&request.unit_b, 2.0, "ok");
    request.transport.tolerance = 0.0;
    let result = transport_unit(&request);
    assert_eq!(result.status, "comparable");
    assert_eq!(result.outcome, "equivalence_rejected");
    assert_eq!(result.difference, Some(1.0));
}

fn composition_request() -> UnitCompositionRequest {
    let unit_a = unit_declaration("u1", "p1");
    let unit_b = unit_declaration("u2", "p2");
    UnitCompositionRequest {
        schema: SCHEMA_UNIT_COMPOSITION_REQUEST.into(),
        result_a: result_for(&unit_a, 1.5, "ok"),
        result_b: result_for(&unit_b, 2.5, "ok"),
        unit_a,
        unit_b,
        composition: UnitComposition {
            id: "c1".into(),
            binding: "additive".into(),
            frame: Some("ctx".into()),
            coverage: Some("full region".into()),
            interaction_required: false,
            residual_tolerance: Some(0.01),
        },
        interaction: None,
        total_observation: Some(4.0),
    }
}

#[test]
fn unit_composition_recomputes_against_a_total_observation() {
    let ok = compose_units(&composition_request());
    assert_eq!(ok.status, "composable");
    assert_eq!(ok.value, Some(4.0));
    assert_eq!(ok.components, vec![1.5, 2.5]);
    assert!(ok.unexplained_residual.is_empty());
    assert!(ok.warnings.iter().any(|warning| warning.contains("total")));

    let mut residual = composition_request();
    residual.total_observation = Some(5.0);
    let result = compose_units(&residual);
    assert_eq!(result.status, "undetermined");
    assert!(result.value.is_none());
    assert_eq!(result.unexplained_residual.len(), 1);

    let mut no_tolerance = composition_request();
    no_tolerance.composition.residual_tolerance = None;
    let result = compose_units(&no_tolerance);
    assert_eq!(result.status, "undetermined");
}

#[test]
fn unit_composition_keeps_an_explicit_residual_without_a_total() {
    let mut request = composition_request();
    request.total_observation = None;
    let result = compose_units(&request);
    assert_eq!(result.status, "composable");
    assert_eq!(result.value, Some(4.0));
    assert_eq!(result.unexplained_residual.len(), 1);
    assert!(result
        .warnings
        .iter()
        .any(|warning| warning.contains("声明模型")));
}

#[test]
fn unit_composition_refuses_non_ok_sources() {
    let mut partial = composition_request();
    partial.result_a = result_for(&partial.unit_a, 1.5, "partial");
    let result = compose_units(&partial);
    assert_eq!(result.status, "undetermined");
    assert!(result.value.is_none());

    let mut bypass = composition_request();
    bypass.result_b.bypass_unresolved = true;
    bypass.result_b.status = "undetermined".into();
    let result = compose_units(&bypass);
    assert_eq!(result.status, "bypass_unresolved");
    assert!(result.value.is_none());
}

#[test]
fn unit_composition_refuses_interface_and_frame_mismatch() {
    let mut quantity = composition_request();
    quantity.unit_b.observation_quantity = "accuracy".into();
    quantity.result_b.identity.quantity = Some("accuracy".into());
    let result = compose_units(&quantity);
    assert_eq!(result.status, "interface_mismatch");
    assert!(result.value.is_none());

    let mut frame = composition_request();
    frame.unit_b.input_domain = Some("other".into());
    frame.result_b.identity.condition = Some("other".into());
    let result = compose_units(&frame);
    assert_eq!(result.status, "frame_mismatch");

    let mut missing_frame = composition_request();
    missing_frame.unit_b.input_domain = None;
    missing_frame.result_b.identity.condition = None;
    let result = compose_units(&missing_frame);
    assert_eq!(result.status, "undetermined");

    let mut wrong_binding = composition_request();
    wrong_binding.result_b.identity.condition = Some("other".into());
    let result = compose_units(&wrong_binding);
    assert_eq!(result.status, "undetermined");
}

#[test]
fn unit_composition_requires_interaction_when_declared() {
    let mut request = composition_request();
    request.composition.interaction_required = true;
    let missing = compose_units(&request);
    assert_eq!(missing.status, "undetermined");
    assert!(missing.value.is_none());

    request.interaction = Some(0.5);
    request.total_observation = Some(4.5);
    let ok = compose_units(&request);
    assert_eq!(ok.status, "composable");
    assert_eq!(ok.value, Some(4.5));
}

#[test]
fn unit_composition_requires_a_binding() {
    let mut request = composition_request();
    request.composition.binding.clear();
    let result = compose_units(&request);
    assert_eq!(result.status, "undetermined");
    assert!(result.value.is_none());
}
