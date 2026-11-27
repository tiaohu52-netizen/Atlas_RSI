//! Goal-only calibration on a planted task delta. No plan, precomputed spectrum,
//! lowrank request or second decomposition is supplied by the caller.

#![cfg(all(
    feature = "capability_components",
    feature = "jseries_components",
    feature = "weights_components",
    feature = "randnla_components"
))]

use atlas_assembly::{cooperate::run, digest_typed, Catalog, SharedNode, SharedStepResult, TypedValue};
use atlas_capability::cooperation::{CooperationMode, CooperationReport, CooperationRequest};
use atlas_capability::PlanReceipt;
use atlas_lowrank::SCHEMA_LOWRANK_BOUND as EYM;
use atlas_randnla::SCHEMA_RANDNLA_BOUND as HMT;
use atlas_weights::schema::SCHEMA_WEIGHT_SPECTRUM as SPECTRUM;
use serde_json::{json, Value};

fn fixture() -> CooperationRequest {
    serde_json::from_str(include_str!("../../../fixtures/cooperation/spectrum.json"))
        .expect("spectrum cooperation request")
}

fn cell<'a>(receipt: &'a PlanReceipt, operation: &str) -> &'a SharedNode {
    let mut cells = receipt.plan.nodes.iter().filter(|n| n.operation == operation);
    let cell = cells.next().unwrap_or_else(|| panic!("missing cell for {operation}"));
    assert!(cells.next().is_none(), "duplicated cell for {operation}");
    cell
}

/// Follow the route witness to the actual evaluated root; don't use route count as evidence.
fn root<'a>(report: &'a CooperationReport, target: &str) -> &'a SharedStepResult {
    let route = report.routes.iter().find(|r| r.target == target).expect(target);
    assert!(report.search.routes.iter().any(|w| w.id == route.route_id && w.target == target));
    let id = route.root.as_deref().expect("evaluated route needs a root");
    let receipt = report.execution.as_ref().expect("evaluation receipt");
    assert!(receipt.result.roots.iter().any(|r| r == id));
    assert_eq!(receipt.result.root_schemas[id], target);
    let step = &receipt.result.steps[id];
    assert_eq!(route.status, step.status);
    assert_eq!(route.output, step.output);
    step
}

fn output(step: &SharedStepResult) -> &TypedValue {
    assert_eq!(step.status, "ready", "{step:#?}");
    step.output.as_ref().expect("ready cell must have a value")
}

fn close(value: &Value, field: &str, expected: f64) {
    let actual = value[field].as_f64().unwrap_or_else(|| panic!("missing {field} in {value}"));
    assert!((actual - expected).abs() < 1e-12, "{field}: got {actual}, expected {expected}");
}

#[test]
fn discovery_finds_the_delta_and_both_readouts_without_producing_a_value() {
    let mut req = fixture();
    req.mode = CooperationMode::Discover;
    let report = run(&Catalog::discover(), &req).expect("plan from the two goals");
    assert!(report.execution.is_none());
    assert!(report.routes.iter().all(|r| r.root.is_none() && r.output.is_none()));
    for (target, op, params) in [(EYM, "lowrank.bound", "lowrank_params"), (HMT, "lowrank.randnla", "randnla_params")] {
        let route = report.search.routes.iter().find(|r| r.target == target).expect(target);
        assert!(route.plan.complete);
        let [merge, spectrum, bound] = route.plan.nodes.as_slice() else {
            panic!("expected one producer chain for {target}: {:?}", route.plan.nodes);
        };
        assert_eq!(merge.operation, "merge.analyze");
        assert_eq!(merge.inputs["request"], "input:merge");
        assert_eq!(spectrum.operation, "weights.spectrum");
        assert_eq!(spectrum.inputs["merge_analysis"], format!("cell:{}", merge.id));
        assert_eq!(spectrum.inputs["select"], "input:select");
        assert_eq!(bound.operation, op);
        assert_eq!(bound.inputs["spectrum"], format!("cell:{}", spectrum.id));
        assert_eq!(bound.inputs["params"], format!("input:{params}"));
        assert_eq!(route.plan.roots, [format!("cell:{}", bound.id)]);
    }
}

#[test]
fn evaluates_one_delta_spectrum_and_two_distinct_frobenius_readouts() {
    let report = run(&Catalog::discover(), &fixture()).expect("evaluate both goals");
    let receipt = report.execution.as_ref().expect("actual execution");
    assert!(receipt.result.complete);
    assert_eq!(receipt.result.evaluations, 4); // two length-three routes, one shared prefix
    assert_eq!(receipt.result.steps.len(), 4);
    let merge = cell(receipt, "merge.analyze");
    let merged = output(&receipt.result.steps[&merge.id]);
    assert_eq!(merged.schema, atlas_prescribe::schema::SCHEMA_MERGE_ANALYSIS_RESULT);
    let task = merged.value["task_vectors"].as_array().unwrap().iter()
        .find(|task| task["id"] == "candidate").expect("selected task");
    let delta = &task["tensors"]["w"];
    assert_eq!(delta["shape"], json!([4, 4]));
    assert_eq!(delta["values"], json!([4.0,0.0,0.0,0.0, 0.0,3.0,0.0,0.0, 0.0,0.0,2.0,0.0, 0.0,0.0,0.0,1.0]));

    let spectrum = cell(receipt, "weights.spectrum");
    let step = &receipt.result.steps[&spectrum.id];
    let observed = output(step);
    assert_eq!(observed.schema, SPECTRUM);
    assert_eq!(observed.value["kernel"], "exact_diagonal");
    assert_eq!(observed.value["singular_values"], json!([4.0, 3.0, 2.0, 1.0]));
    assert_eq!(step.provenance.as_ref().unwrap()["inputs"]["merge_analysis"], json!(digest_typed(merged)));
    for (target, op) in [(EYM, "lowrank.bound"), (HMT, "lowrank.randnla")] {
        let node = cell(receipt, op);
        assert_eq!(node.inputs["spectrum"], format!("cell:{}", spectrum.id));
        let step = root(&report, target);
        assert_eq!(step, &receipt.result.steps[&node.id]);
        assert_eq!(output(step).schema, target);
        assert_eq!(step.provenance.as_ref().unwrap()["inputs"]["spectrum"], json!(digest_typed(observed)));
    }

    // On this diagonal delta, retaining only entry (0,0) is the exact rank-one
    // truncation. Its residual energy is 3²+2²+1², independent of either implementation.
    let det = &output(root(&report, EYM)).value;
    assert_eq!(det["status"], "ready");
    assert_eq!(det["norm"], "frobenius");
    assert_eq!(det["provenance"]["estimator"], "lowrank_optimality_bound");
    close(det, "tail_error", 14_f64.sqrt());

    // The HMT field bounds E||Δ−QQᵀΔ||_F at k=1, p=2. It is not the error
    // of the best rank-one approximation or an observed random projection.
    let rand = &output(root(&report, HMT)).value;
    assert_eq!(rand["status"], "ready");
    assert_eq!(rand["norm"], "F");
    assert_eq!(rand["provenance"]["estimator"], "randnla_hmt_bound");
    assert_eq!(rand["provenance"]["formula_bindings"]["hmt_bound"], "randnla_hmt_factor");
    close(rand, "deterministic_bound", 14_f64.sqrt());
    close(rand, "hmt_bound", 28_f64.sqrt());
    close(rand, "price_of_randomness", 2_f64.sqrt());
}

#[test]
fn changing_the_deterministic_norm_does_not_relabel_the_hmt_estimator() {
    let mut req = fixture();
    req.inputs.get_mut("lowrank_params").unwrap().value["norm"] = json!("spectral");
    let report = run(&Catalog::discover(), &req).unwrap();
    let det = &output(root(&report, EYM)).value;
    assert_eq!(det["norm"], "spectral");
    close(det, "tail_error", 3.0); // σ₂, not the Frobenius tail
    let rand = &output(root(&report, HMT)).value;
    assert_eq!(rand["norm"], "F");
    close(rand, "deterministic_bound", 14_f64.sqrt());
    close(rand, "hmt_bound", 28_f64.sqrt());
}

#[test]
fn missing_or_out_of_domain_p_preserves_the_deterministic_sibling() {
    let catalog = Catalog::discover();
    for (p, status, reason) in [(None, "error", "oversampling"), (Some(1), "undetermined", "oversampling_too_small")] {
        let mut req = fixture();
        let params = req.inputs.get_mut("randnla_params").unwrap().value.as_object_mut().unwrap();
        if let Some(p) = p {
            params.insert("oversampling".into(), json!(p));
        } else {
            params.remove("oversampling");
        }
        let report = run(&catalog, &req).expect("a bad HMT caliber is not a global failure");
        close(&output(root(&report, EYM)).value, "tail_error", 14_f64.sqrt());
        let failed = root(&report, HMT);
        assert_eq!(failed.status, status);
        assert!(failed.output.is_none(), "no substitute zero or deterministic estimate");
        assert!(failed.reason.as_deref().unwrap_or_default().contains(reason), "{failed:?}");
        assert!(!report.execution.as_ref().unwrap().result.complete);
    }
}
