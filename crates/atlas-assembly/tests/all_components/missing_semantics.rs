//! 缺失语义面：needs_backend 保留、缺上游与缺组件不产出下游值、语义与角色路由真实。

use super::*;

#[test]
fn compute_consumes_a_previous_computation_and_preserves_needs_backend() {
    let computation = json!({
        "schema": "atlas.computation/2",
        "id": "assembly-two-stage",
        "objects": [{"id": "m", "kind": "model", "identity": {"modules": ["embed", "block.0", "block.1"]}, "visibility": "white"}],
        "nodes": [
            {"id": "modules", "op": "atlas.object.facet", "level": "l1", "args": [{"port": "model", "object": "m"}], "params": {"facet": "modules"}, "outputs": [{"name": "modules", "identity": {"unit": "module", "estimator": "atlas.internal"}}]},
            {"id": "count", "op": "atlas.length", "level": "l2", "args": [{"port": "items", "node": "modules", "output": "modules"}], "outputs": [{"name": "count", "identity": {"unit": "count", "estimator": "atlas.internal"}}]}
        ],
        "outputs": [{"id": "o.modules", "node": "count", "port": "count", "quantity": "model.modules", "pathway": "declaration", "scope": "not_applicable", "unit": "count", "estimator": "atlas.internal", "model": "m"}]
    });
    let mut inputs = BTreeMap::new();
    inputs.insert(
        "computation".into(),
        value("atlas.computation/2", computation),
    );
    let first = run(
        &Catalog::discover(),
        inputs.clone(),
        vec![
            step(
                "sum",
                "compute.evaluate",
                BTreeMap::from([(
                    "computation".into(),
                    named("computation", "atlas.computation/2"),
                )]),
            ),
            step(
                "dispatch",
                "compute.dispatch",
                BTreeMap::from([(
                    "computation".into(),
                    named("computation", "atlas.computation/2"),
                )]),
            ),
        ],
        vec!["sum", "dispatch"],
    );
    assert!(first.complete, "{:#?}", first);
    assert_eq!(first.outputs["sum"].value["outputs"][0]["value"], 3.0);
    assert!(first.outputs["dispatch"].value["needs_backend"]
        .as_array()
        .unwrap()
        .is_empty());

    let mut inputs = BTreeMap::new();
    inputs.insert("computation".into(), value("atlas.computation/2", json!({
        "schema": "atlas.computation/2", "id": "external-computation",
        "objects": [{"id": "m", "kind": "model", "identity": {"modules": ["embed"]}, "visibility": "white"}],
        "nodes": [{"id": "obs", "op": "external.read", "level": "l0", "args": [], "outputs": [{"name": "obs", "identity": {"unit": "nat", "estimator": "external"}}]}],
        "outputs": [{"id": "o.obs", "node": "obs", "port": "obs", "quantity": "model.obs", "pathway": "external", "scope": "not_applicable", "unit": "nat", "estimator": "external", "model": "m"}]
    })));
    let second = run(
        &Catalog::discover(),
        inputs,
        vec![step(
            "external",
            "compute.evaluate",
            BTreeMap::from([(
                "computation".into(),
                named("computation", "atlas.computation/2"),
            )]),
        )],
        vec!["external"],
    );
    assert!(second.complete, "{:#?}", second);
    assert_eq!(
        second.outputs["external"].value["outputs"][0]["status"],
        "needs_backend"
    );
    assert!(second.outputs["external"].value["outputs"][0]["reason"]
        .as_str()
        .unwrap()
        .contains("external.read"));
}

#[test]
fn missing_upstream_and_missing_component_do_not_produce_downstream_values() {
    let catalog = Catalog::discover();
    let mut inputs = BTreeMap::new();
    inputs.insert(
        "a".into(),
        value("atlas.explore_readout/1", readout("a", 2.0)),
    );
    let result = run(
        &catalog,
        inputs,
        vec![
            step(
                "difference",
                "explore.delta",
                BTreeMap::from([
                    ("a".into(), named("a", "atlas.explore_readout/1")),
                    (
                        "b".into(),
                        InputValue::Missing {
                            schema: "atlas.explore_readout/1".into(),
                            reason: "awaiting measured arm".into(),
                        },
                    ),
                ]),
            ),
            step(
                "sign",
                "explore.sign",
                BTreeMap::from([(
                    "delta".into(),
                    InputValue::Step {
                        step: "difference".into(),
                        pointer: "".into(),
                        schema: "atlas.explore_delta/1".into(),
                    },
                )]),
            ),
            step("unknown", "not_installed.compute", BTreeMap::new()),
        ],
        vec!["difference", "sign", "unknown"],
    );
    assert!(!result.complete);
    assert!(result.outputs.is_empty());
    for receipt in &result.steps {
        assert_ne!(receipt.result.status, ResultStatus::Ready);
        assert!(receipt.result.output.is_none());
        assert!(!receipt.result.issues.is_empty());
    }
}

#[test]
fn downstream_semantic_and_role_adapters_are_real() {
    // The semantic operation is routed by the catalog; its own contract tests
    // cover projection arithmetic. The recovered full invoke fixture was only
    // a fragment, so this integration test checks the route without pretending
    // to replay a measurement we do not have.
    assert!(Catalog::discover().operation("semantic.project").is_some());

    let role_inputs = BTreeMap::from([(
        "input".into(),
        direct(
            atlas_role::SCHEMA_IMPACT_INPUT,
            json!({
                "schema": "atlas.role.impacts.input/1",
                "records": [{"id": "region-a", "delta_loss": 1.0, "delta_loss_per_batch": [1, 1], "cost_forward": 4.0, "p": 0.05}]
            }),
        ),
    )]);
    let role = Catalog::discover().invoke("role.compute", &role_inputs);
    assert_eq!(role.status, ResultStatus::Ready, "{:#?}", role);
    assert_eq!(
        role.output.unwrap().value["priorities"][0]["priority"],
        0.25
    );
}

