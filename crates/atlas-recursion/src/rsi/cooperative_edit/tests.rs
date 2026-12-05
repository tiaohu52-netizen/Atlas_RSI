use super::*;
use serde_json::{json, Value};

fn evaluate(mut input: Value) -> Result<Decision, String> {
    input["schema"] = json!(SCHEMA_DECISION_REQUEST);
    decide(&serde_json::from_value(input).unwrap())
}

fn policy() -> Value {
    json!({"min_gain":0.01,"max_global_regression":0.05,
           "max_group_regression":0.11,"max_case_regression":0.11,"numeric_tolerance":0.000001})
}

fn comparison() -> Value {
    json!({"phase":"validation","cases":[
        {"id":"g","split":"validation","role":"goal","group":"new","weight":1},
        {"id":"a","split":"validation","role":"retain","group":"old","weight":1},
        {"id":"b","split":"validation","role":"retain","group":"old","weight":1}],
        "baseline":[2.,2.,2.],
        "candidates":[{"id":"left","regions":["r"],"scale":1,"losses":[1.8,2.0,2.0]},
          {"id":"right","regions":["s"],"scale":1,"losses":[1.9,2.0,2.0]},
          {"id":"both","regions":["s","r"],"scale":1,"losses":[1.3,1.8,2.2]}],
        "policy":policy()})
}

fn gradient(input: Value) -> Result<Direction, String> {
    direction(&serde_json::from_value(input).unwrap())
}

#[test]
fn truncated_descent_preserves_observed_inputs_in_the_local_column_frame() {
    let result = gradient(
        json!({"schema": SCHEMA_DIRECTION_REQUEST, "region":"layer/block",
        "gradient":[[3., 0., 4.],[2., 0., 0.]],"preserve_rows":[[1.,0.,0.],[2.,0.,0.]],
        "rank":1,"relative_cutoff":1e-12}),
    )
    .unwrap();
    assert_eq!(result.terms.len(), 1);
    let term = &result.terms[0];
    let update = |row: usize, col: usize| term.coefficient * term.u[row] * term.v[col];
    assert!((update(0, 2) + 4.).abs() < 1e-10);
    assert!(update(0, 0).abs() < 1e-10 && update(1, 0).abs() < 1e-10);
    assert!(result.max_abs_protected_response.unwrap() < 1e-10);
}

#[test]
fn fully_protected_and_zero_gradients_do_not_issue_a_direction() {
    for (g, anchors) in [
        (json!([[1., 2.]]), json!([[1., 0.], [0., 1.]])),
        (json!([[0., 0.]]), json!([])),
    ] {
        let mut input = json!({"schema":SCHEMA_DIRECTION_REQUEST,"region":"r","gradient":g,
            "preserve_rows":anchors,"rank":1,"relative_cutoff":1e-10});
        let result = gradient(input.clone()).unwrap();
        assert_eq!(
            serde_json::to_value(&result.status).unwrap(),
            "no_direction"
        );
        assert!(result.terms.is_empty());
        input["preserve_rows"] = json!([[1.]]);
        assert!(gradient(input).is_err());
    }
}

#[test]
fn local_retention_can_reject_a_joint_improvement_and_measures_its_interaction() {
    let report = evaluate(comparison()).unwrap();
    assert_eq!(report.unit, "nat");
    let mut dimensionless = comparison();
    dimensionless["unit"] = json!("normalized_squared_error");
    assert_eq!(evaluate(dimensionless.clone()).unwrap().unit, "normalized_squared_error");
    dimensionless["unit"] = json!(" ");
    assert!(evaluate(dimensionless).is_err());
    assert_eq!(report.selected.as_deref(), Some("left"));
    let both = report.candidates.iter().find(|a| a.id == "both").unwrap();
    let _ = both;
    assert_eq!(report.interactions.len(), 1);
    assert!((report.interactions[0].reading.interaction[0] + 0.4).abs() < 1e-12);
}

#[test]
fn audit_measures_one_frozen_arm_and_cannot_choose_an_alternative() {
    let mut req = comparison();
    req["phase"] = json!("audit");
    assert!(evaluate(req.clone()).is_err());
    for case in req["cases"].as_array_mut().unwrap() {
        case["split"] = json!("audit");
    }
    assert!(evaluate(req.clone()).is_err());
    req["candidates"] = json!([req["candidates"][2].clone()]);
    assert!(evaluate(req).unwrap().selected.is_none());
}

#[test]
fn controls_missing_cases_and_weight_scaling_keep_their_meaning() {
    let mut req = comparison();
    req["candidates"] = json!([]);
    let no_arms = evaluate(req).unwrap();
    assert!(no_arms.selected.is_none());
    let mut req = comparison();
    req["cases"][1]["id"] = req["cases"][0]["id"].clone();
    assert!(evaluate(req).is_err());
    let mut req = comparison();
    req["candidates"][0]["losses"] = json!([1.]);
    assert!(evaluate(req).is_err());
    let mut req = comparison();
    for c in req["cases"].as_array_mut().unwrap() {
        c["weight"] = json!(1e308);
    }
    let result = evaluate(req).unwrap();
    assert_eq!(result.selected.as_deref(), Some("left"));
    assert!((result.candidates[0].global_regression + 0.2 / 3.).abs() < 1e-12);
}

#[test]
fn selection_is_stable_for_gains_indistinguishable_at_the_declared_precision() {
    let mut req = comparison();
    req["candidates"] = json!([
        {"id":"z","regions":["r"],"scale":1,"losses":[1.8,2.,2.]},
        {"id":"a","regions":["s"],"scale":1,"losses":[1.8000001,2.,2.]}]);
    assert_eq!(
        evaluate(req.clone()).unwrap().selected.as_deref(),
        Some("a")
    );
    req["candidates"].as_array_mut().unwrap().reverse();
    assert_eq!(evaluate(req).unwrap().selected.as_deref(), Some("a"));
}

#[test]
fn unmeasured_or_differently_scaled_singletons_leave_an_explicit_interaction_gap() {
    let mut req = comparison();
    req["candidates"][1]["scale"] = json!(2.);
    let decision = evaluate(req).unwrap();
    assert!(decision.interactions.is_empty());
    assert_eq!(decision.interaction_gaps[0].joint, "both");
}

#[test]
fn population_weights_and_subgroup_bands_can_veto_an_improved_goal() {
    let mut req = comparison();
    req["cases"][0]["weight"] = json!(0.125);
    req["cases"][1]["weight"] = json!(2.);
    req["policy"]["max_global_regression"] = json!(0.01);
    req["policy"]["max_group_regression"] = json!(0.01);
    req["policy"]["max_case_regression"] = json!(2.);
    req["candidates"] = json!([{"id":"both","regions":["a","b"],"scale":1.,"losses":[1.,2.5,2.]}]);
    let decision = evaluate(req).unwrap();
    let candidate = &decision.candidates[0];
    assert_eq!(candidate.gain, 1.);
    assert!((candidate.global_regression - 0.28).abs() < 1e-12);
    assert!((candidate.worst_group_regression - 1. / 3.).abs() < 1e-12);
    assert_eq!(candidate.reasons, ["global_regression", "group_regression"]);
    assert!(decision.selected.is_none());
}
#[test]
fn joint_secant_fit_can_cancel_drift_across_two_regions() {
    let request:super::JointRequest=serde_json::from_value(serde_json::json!({
        "schema":super::JOINT_REQUEST,"basis":["early","late"],
        "objective":[[1,-1,-1],[-1,1,1],[-1,1,1]],
        "guards":[[[0,0,0],[0,1,-1],[0,-1,1]]],
        "drift_limit":0.01,"relative_ridge":0.001,"sweeps":16})).unwrap();
    let result=super::joint_step(&request).unwrap();
    let joint=result.joint.unwrap();
    assert!(joint.predicted_loss<0.00001 && joint.predicted_max_drift<0.01);
    assert!(result.best_single.unwrap().predicted_loss>=0.80);
    assert!(joint.coefficients.iter().all(|x|(*x-0.5).abs()<0.001));
    let mut invalid=request;
    invalid.guards[0][1][1]=-1.;
    assert!(super::joint_step(&invalid).is_err());
}
