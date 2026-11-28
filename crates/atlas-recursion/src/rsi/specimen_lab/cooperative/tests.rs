use super::super::{routing, run, violations};
use super::*;
use atlas_capability::alternatives::enumerate;
use atlas_capability::cooperation::RouteOutcome;
use atlas_capability::cooperation::{digest, SCHEMA_COOPERATION_REPORT};
use atlas_capability::NamedValue;
use atlas_capability::{OperationPort, OperationSpec, PlanReceipt};
use serde_json::json;

fn fixture() -> LabRequest {
    serde_json::from_str(include_str!(
        "../../../../../../fixtures/cooperation/routing-panel-base.json"
    ))
    .unwrap()
}

fn config() -> CooperativeConfig {
    serde_json::from_str(include_str!(
        "../../../../../../fixtures/cooperation/routing-config.json"
    ))
    .unwrap()
}

/// Real declaration-only empty search: there is no execution to claim or value to fabricate.
fn no_routes(request: &CooperationRequest) -> Result<CooperationReport, String> {
    let inputs = [NamedValue {
        name: "case".into(),
        schema: SCHEMA_ROUTING_CASE.into(),
    }];
    let search = enumerate(
        &[],
        &inputs,
        &request.targets,
        &request.omit_operations,
        request.max_solves,
        request.max_routes,
    )?;
    let mut report = CooperationReport {
        schema: SCHEMA_COOPERATION_REPORT.into(),
        request: request.clone(),
        catalog_digest: digest(&"empty test catalog")?,
        search,
        routes: vec![],
        execution: None,
        report_digest: String::new(),
    };
    report.report_digest = digest(&report)?;
    Ok(report)
}

/// The original golden (sha256:a9d38fb439f8a8ad05d9edf7b7d781aa2495c1f8bb4c929fec4eef378c41d2e9)
/// is the 2026-11-18 archived study.json from one machine. Report bytes contain f64 readings whose
/// libm outputs may differ in the last ulp across platforms, so a byte-exact digest is bound to the
/// run environment and must not be asserted across machines. What this test guards is the intent of
/// that golden: shape closure — a new optional field must not add even a null key (pointer set is
/// unchanged) — plus digest determinism within the same environment.
#[test]
fn ordinary_fixture_preserves_the_archived_report_shape() {
    let ordinary: LabRequest = serde_json::from_str(include_str!(
        "../../../../../../fixtures/specimen_lab/request.json"
    ))
    .unwrap();
    let first = run(&ordinary).unwrap();
    let value = serde_json::to_value(&first).unwrap();
    let mut pointers = Vec::new();
    collect_pointers(&value, "", &mut pointers);
    let mut golden: Vec<String> = serde_json::from_str(include_str!(
        "../../../../../../fixtures/specimen_lab/golden_report_pointers.json"
    ))
    .unwrap();
    pointers.sort();
    golden.sort();
    assert_eq!(pointers, golden, "报告形态必须与封存样本逐键一致");
    assert_eq!(
        first.report_digest,
        run(&ordinary).unwrap().report_digest,
        "同一运行环境内重复执行必须逐字节一致"
    );
}

fn collect_pointers(value: &serde_json::Value, prefix: &str, out: &mut Vec<String>) {
    match value {
        serde_json::Value::Object(map) => {
            out.push(if prefix.is_empty() {
                "/".to_string()
            } else {
                prefix.to_string()
            });
            for (key, child) in map {
                let escaped = key.replace('~', "~0").replace('/', "~1");
                collect_pointers(child, &format!("{prefix}/{escaped}"), out);
            }
        }
        serde_json::Value::Array(items) => {
            if items.is_empty() && !prefix.is_empty() {
                out.push(prefix.to_string());
            }
            for (index, child) in items.iter().enumerate() {
                collect_pointers(child, &format!("{prefix}/{index}"), out);
            }
        }
        _ => {
            if !prefix.is_empty() {
                out.push(prefix.to_string());
            }
        }
    }
}

#[test]
fn missing_route_abstains_without_changing_any_measured_truth() {
    let mut req = fixture();
    let ordinary = run(&req).unwrap();
    let panel = discover_panel(&req, &config(), no_routes).unwrap();
    attach_cooperations(&mut req, panel).unwrap();
    let report = run(&req).unwrap();
    for (old, row) in ordinary.records.iter().zip(&report.records) {
        assert_eq!(old.observation, row.observation);
        assert_eq!(old.trials.len(), 2);
        assert_eq!(row.trials.len(), 1);
        assert_eq!(row.trials[0].truth, old.trials[1].truth);
        assert!(row.trials[0].question.hypotheses.is_empty());
        let receipt = row.cooperation.as_ref().unwrap();
        assert!(receipt.execution_receipt_digest.is_none());
        assert!(receipt.routes.is_empty());
        assert!(!receipt.selections.is_empty());
        for selection in &receipt.selections {
            assert_eq!(selection.submission.selection.answer, Answer::Abstain);
            assert!(selection.submission.selection.theory.is_none());
        }
    }
    assert!(violations(&report).is_empty());
    let old_json = serde_json::to_value(&ordinary).unwrap();
    assert!(old_json["request"].get("cooperation").is_none());
    assert!(old_json["records"]
        .as_array()
        .unwrap()
        .iter()
        .all(|row| row.get("cooperation").is_none()));
}

#[test]
fn factors_are_not_a_final_forward() {
    let case = RoutingCase {
        input: 1.0,
        shared_weight: 2.0_f64.powi(600),
        weight_delta: 0.0,
        expert_weights: [0.0; 2],
        threshold: 3.0,
        base_version: 1,
        edited_version: 2,
        tolerance: 0.0,
    };
    let factors = routing::routing_factors(&case).unwrap();
    assert_eq!(factors.subject, case.condition_digest().unwrap());
    assert_eq!(factors.edited_state, case.shared_weight);
    assert!(routing::study(&case).is_err()); // Final multiplication overflows, unlike the public premises.
}

#[test]
fn preregistered_panel_covers_both_switch_directions_and_ablates_only_one_edge() {
    use super::super::surface::Split;
    use std::cmp::Ordering::{Equal, Greater, Less};
    let mut removal = config();
    assert!(removal.omit_operations.is_empty());
    removal.omit_operations.push("math.gate_difference".into());
    let ablated: CooperativeConfig = serde_json::from_str(include_str!(
        "../../../../../../fixtures/cooperation/routing-ablated-config.json"
    ))
    .unwrap();
    assert_eq!(ablated, removal);
    let mut regions = BTreeMap::<_, BTreeSet<_>>::new();
    for sample in fixture().cases {
        let Specimen::Routing(case) = sample.specimen else {
            panic!("expected controlled routing case")
        };
        assert_ne!(case.weight_delta, 0.0);
        let factors = routing::routing_factors(&case).unwrap();
        regions.entry(sample.split).or_default().insert(
            factors
                .edited_expert_weight
                .total_cmp(&factors.base_expert_weight),
        );
    }
    assert_eq!(regions[&Split::Dev], BTreeSet::from([Greater, Less]));
    assert_eq!(
        regions[&Split::Sealed],
        BTreeSet::from([Greater, Equal, Less])
    );
    assert!(regions[&Split::Regression].contains(&Equal)); // a real, non-vacuous null control
    assert!(regions[&Split::Regression].contains(&Less)); // and a nonzero signed contrast
}

fn seal(report: &mut CooperationReport) {
    report.report_digest.clear();
    report.report_digest = digest(report).unwrap();
}

/// A synthetic producer for receipt-consumer tests, not the experiment/live assembly. Its
/// forecast is intentionally *wrong* and depends only on public parameters. Never obtain a
/// value from study(), from an arena answer or from a specimen observation in this producer.
fn wrong_forecast(req: &CooperationRequest) -> Result<CooperationReport, String> {
    let mut r = no_routes(req)?;
    let name = "test.wrong-but-evaluated";
    let case: RoutingCase = serde_json::from_value(req.inputs["case"].value.clone()).unwrap();
    let op = OperationSpec {
        id: name.into(),
        component: "test".into(),
        read_only: true,
        deterministic: true,
        inputs: vec![OperationPort {
            role: "case".into(),
            schema: SCHEMA_ROUTING_CASE.into(),
            required: true,
            value: None,
        }],
        constraints: vec![],
        output_schema: SCHEMA_ROUTING_REROUTE_FORECAST.into(),
    };
    r.search = enumerate(
        &[op],
        &r.search.inputs,
        &req.targets,
        &req.omit_operations,
        req.max_solves,
        req.max_routes,
    )?;
    let value = TypedValue {
        schema: SCHEMA_ROUTING_REROUTE_FORECAST.into(),
        value: json!({
            "schema": SCHEMA_ROUTING_REROUTE_FORECAST, "subject": case.condition_digest()?, "quantity": REROUTE_TARGET,
            "unit": "scalar", "rank": 0, "shape": [], "axes": [], "estimator": "negative-input", "value": -case.input
        }),
    };
    let receipt: PlanReceipt = serde_json::from_value(json!({
        "schema": "atlas.shared_plan_receipt/1",
        "plan": {"schema": "atlas.shared_plan/1", "id": "test-execution", "globals": req.inputs,
            "nodes": [{"id": "root", "operation": name, "inputs": {"case":"global:case"}, "output_schema": SCHEMA_ROUTING_REROUTE_FORECAST}], "roots":["root"]},
        "result": {"schema": "atlas.shared_plan_result/1", "id":"test-execution", "complete":true,
            "evaluations":1, "cache_hits":0, "roots":["root"], "root_schemas":{"root":SCHEMA_ROUTING_REROUTE_FORECAST},
            "steps":{"root":{"operation":name, "status":"ready", "hit_kind":"computed", "output":value}}}
    })).unwrap();
    r.catalog_digest = digest(&"consumer unit test catalog")?;
    r.routes.push(RouteOutcome {
        route_id: r.search.routes[0].id.clone(),
        target: SCHEMA_ROUTING_REROUTE_FORECAST.into(),
        root: Some("root".into()),
        status: "ready".into(),
        output: Some(value),
    });
    r.execution = Some(receipt);
    seal(&mut r);
    Ok(r)
}

#[test]
fn even_bad_forecasts_keep_the_exact_case_receipt_and_stable_theory_id() {
    let mut req = fixture();
    let panel = discover_panel(&req, &config(), wrong_forecast).unwrap();
    let route = panel.cases[0].report.routes[0].route_id.clone();
    attach_cooperations(&mut req, panel).unwrap();
    let report = run(&req).unwrap();
    let mut receipt_ids = BTreeSet::new();
    for (record, entry) in report
        .records
        .iter()
        .zip(&req.cooperation.as_ref().unwrap().cases)
    {
        let c = record.cooperation.as_ref().unwrap();
        assert_eq!(c.subject, record.instance_digest);
        let exact =
            atlas_capability::receipt_digest(entry.report.execution.as_ref().unwrap()).unwrap();
        assert_eq!(c.execution_receipt_digest.as_ref(), Some(&exact));
        assert!(receipt_ids.insert(exact));
        assert_eq!(c.cooperation_report_digest, entry.report.report_digest);
        assert_eq!(record.trials[0].question.hypotheses.len(), 1);
        let h = &record.trials[0].question.hypotheses[0];
        assert_eq!(h.theory, route);
        assert_ne!(h.prediction, record.trials[0].truth);
        assert!(c
            .selections
            .iter()
            .all(|s| s.submission.selection.theory.as_ref() == Some(&route)
                && s.submission.selection.answer == h.prediction));
    }
}

#[test]
fn cannot_substitute_another_case_a_labelled_source_or_a_fabricated_root_value() {
    let req = fixture();
    let valid = discover_panel(&req, &config(), wrong_forecast).unwrap();
    let mut variants = Vec::new();
    let mut panel = valid.clone();
    panel.cases[0].report = panel.cases[1].report.clone();
    variants.push(panel);
    let mut panel = valid.clone();
    panel.cases[0] = panel.cases[1].clone();
    variants.push(panel);
    let mut panel = valid.clone();
    let r = &mut panel.cases[0].report;
    r.request.inputs.get_mut("case").unwrap().value["sealed_truth"] = json!(23);
    seal(r);
    variants.push(panel);
    let mut panel = valid.clone();
    let r = &mut panel.cases[0].report;
    r.request.inputs.insert(
        "unregistered-readout".into(),
        r.request.inputs["case"].clone(),
    );
    seal(r);
    variants.push(panel);
    let mut panel = valid.clone();
    let r = &mut panel.cases[0].report;
    r.execution.as_mut().unwrap().result.source_session = Some("observed-four-arms".into());
    seal(r);
    variants.push(panel);
    let mut panel = valid.clone();
    let r = &mut panel.cases[0].report;
    r.routes[0].output.as_mut().unwrap().value["value"] = json!(991.0);
    seal(r);
    variants.push(panel);
    let mut panel = valid.clone();
    let r = &mut panel.cases[0].report;
    r.routes.push(r.routes[0].clone());
    seal(r);
    variants.push(panel);
    let mut panel = valid.clone();
    let r = &mut panel.cases[0].report;
    r.catalog_digest = digest(&"different method version").unwrap();
    seal(r);
    variants.push(panel);
    for (field, replacement) in [
        ("subject", json!("wrong-case")),
        ("quantity", json!("physical_edit_delta")),
        ("value", json!([0])),
        ("unit", json!("observed")),
        ("estimator", json!("switched-version")),
    ] {
        let mut panel = valid.clone();
        let r = &mut panel.cases[0].report;
        let output = r.routes[0].output.as_mut().unwrap();
        output.value[field] = replacement;
        r.execution
            .as_mut()
            .unwrap()
            .result
            .steps
            .get_mut("root")
            .unwrap()
            .output = Some(output.clone());
        seal(r);
        variants.push(panel);
    }
    for panel in variants {
        let mut lab = req.clone();
        assert!(attach_cooperations(&mut lab, panel).is_err());
        assert!(lab.cooperation.is_none());
    }
}

#[test]
fn incomplete_root_is_a_named_gap_and_never_submitted_as_zero() {
    let mut req = fixture();
    let mut panel = discover_panel(&req, &config(), wrong_forecast).unwrap();
    let r = &mut panel.cases[0].report;
    let result = &mut r.execution.as_mut().unwrap().result;
    let step = result.steps.get_mut("root").unwrap();
    step.status = "blocked".into();
    step.hit_kind = None;
    step.reason = Some("backend missing".into());
    step.output = None;
    result.complete = false;
    result.evaluations = 0;
    r.routes[0].status = "blocked".into();
    r.routes[0].output = None;
    seal(r);
    attach_cooperations(&mut req, panel).unwrap();
    let row = run(&req).unwrap().records.remove(0);
    assert!(row.trials[0].question.hypotheses.is_empty());
    let evidence = row.cooperation.unwrap();
    assert!(evidence.routes[0].prediction.is_none());
    assert_eq!(evidence.routes[0].gap.as_deref(), Some("backend missing"));
    assert!(evidence
        .selections
        .iter()
        .all(|s| s.submission.selection.answer == Answer::Abstain));
}

#[test]
fn prior_uses_the_declared_root_and_the_seed_never_answers_or_names() {
    let prior = config().prior;
    let make = |id: &str, op: &str, value: Option<f64>| CooperativeRouteRecord {
        route_id: id.into(),
        operation: op.into(),
        root: id.into(),
        status: if value.is_some() { "ready" } else { "blocked" }.into(),
        estimator: value.map(|_| "test".into()),
        prediction: value,
        gap: None,
    };
    let mut routes = vec![
        make("opaque-A", "z", Some(0.0)),
        make("opaque-B", &prior.operation, Some(19.0)),
        make("opaque-C", "a", Some(5.0)),
    ];
    let ids = |q: Question| {
        q.hypotheses
            .into_iter()
            .map(|h| h.theory)
            .collect::<Vec<_>>()
    };
    let order = ids(question_for(&prior, &routes).unwrap());
    assert_eq!(order[0], "opaque-B"); // Follow the declared producer; never test value == 0.
    routes.reverse();
    for r in &mut routes {
        r.prediction = Some(-242.0);
    }
    assert_eq!(order, ids(question_for(&prior, &routes).unwrap()));
    routes
        .iter_mut()
        .find(|r| r.operation == prior.operation)
        .unwrap()
        .prediction = None;
    assert_eq!(order[1..], ids(question_for(&prior, &routes).unwrap())[..]);
}
