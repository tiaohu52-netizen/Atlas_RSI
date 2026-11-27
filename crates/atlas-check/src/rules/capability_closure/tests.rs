use super::*;
use atlas_capability::{capability_closure, CapabilityClosureRequest, OperationPort, OperationSpec, SCHEMA_CLOSURE_REQUEST};

fn closure_value() -> serde_json::Value {
    let request: CapabilityClosureRequest = serde_json::from_value(serde_json::json!({
        "schema": SCHEMA_CLOSURE_REQUEST,
        "available": ["l1.a"],
        "operations": [
            {
                "id": "a.q1",
                "component": "test",
                "inputs": [{"role": "x", "schema": "l1.a", "required": true}],
                "output_schema": "q1",
                "read_only": true,
                "deterministic": true
            },
            {
                "id": "q2",
                "component": "test",
                "inputs": [{"role": "x", "schema": "q1", "required": true}],
                "output_schema": "q2",
                "read_only": true,
                "deterministic": true
            }
        ],
        "max_depth": 8,
        "max_nodes": 1024
    }))
    .expect("closure request parses");
    serde_json::to_value(capability_closure(&request)).expect("closure serializes")
}

#[test]
fn replayed_closure_passes() {
    assert!(check_closure_fixpoint(&closure_value()).is_empty());
}



fn r3_context(
    operations: &[OperationSpec],
    compositions: Vec<atlas_assembly_contract::CompositionDefinition>,
) -> crate::CatalogContext {
    let mut catalog_operations = vec![atlas_assembly_contract::Operation {
        id: "a.q1".into(),
        component: "test".into(),
        version: "1".into(),
        inputs: vec![atlas_assembly_contract::Port {
            name: "x".into(),
            schema: operations[0].inputs[0].schema.clone(),
            description: "test input".into(),
            required: true,
        }],
        constraints: vec![],
        output: atlas_assembly_contract::Port {
            name: "output".into(),
            schema: operations[0].output_schema.clone(),
            description: "test output".into(),
            required: true,
        },
        deterministic: true,
        read_only: true,
        availability: atlas_assembly_contract::Availability::Ready,
        missing: None,
    }];
    let mut components = vec![atlas_assembly_contract::Component {
        id: "test".into(),
        version: "1".into(),
        operations: catalog_operations.clone(),
        non_authorities: vec![],
    }];
    if !compositions.is_empty() {
        let mut composition_operations = Vec::new();
        for definition in &compositions {
            let operation = definition.operation();
            catalog_operations.push(operation.clone());
            composition_operations.push(operation);
        }
        components.push(atlas_assembly_contract::Component {
            id: "composition".into(),
            version: "1".into(),
            operations: composition_operations,
            non_authorities: vec!["model execution".into()],
        });
    }
    let manifest = serde_json::json!({
        "schema": atlas_assembly_contract::SCHEMA_ASSEMBLY,
        "components": components,
        "operations": catalog_operations,
        "variants": [],
        "authority": "pure evidence computation only; no model execution or automatic intervention"
    });
    let mut projection = operations.to_vec();
    for definition in &compositions {
        let operation = definition.operation();
        projection.push(operation_spec_for_composition(&operation));
    }
    projection.sort_by(|left, right| left.id.cmp(&right.id));
    crate::CatalogContext::new(manifest, compositions, projection)
}

fn operation_spec_for_composition(
    operation: &atlas_assembly_contract::Operation,
) -> OperationSpec {
    crate::operation_spec_from_manifest(operation)
}

fn r3_report(context: &crate::CatalogContext) -> Value {
    let operations = context.operations.clone();
    let closure_request = CapabilityClosureRequest {
        schema: SCHEMA_CLOSURE_REQUEST.into(),
        available: vec!["l1.a".into()],
        operations: operations.clone(),
        max_depth: 8,
        max_nodes: 1024,
    };
    let closure = capability_closure(&closure_request);
    let basis_request = atlas_capability::MeasurementBasisRequest {
        schema: atlas_capability::SCHEMA_MEASUREMENT_BASIS_REQUEST.into(),
        candidates: vec!["l1.a".into()],
        targets: vec!["q1".into()],
        operations: operations.clone(),
        exact_limit: 8,
    };
    let mut request: atlas_recursion::RecursionRequest2 = serde_json::from_value(serde_json::json!({
        "schema": atlas_recursion::SCHEMA_RECURSION_REQUEST_2,
        "id": "r3-check",
        "round": 1,
        "axes": [],
        "targets": [],
        "population": [],
        "candidates": [],
        "closure": closure,
        "measurement_targets": ["q1"],
        "measurement_basis_request": basis_request,
        "layers": ["R3"],
        "budget": {"max_actions": 8, "max_new_specs": 4, "max_measurements": 4}
    })).unwrap();
    request.catalog_attestation = Some(context.attestation());
    serde_json::to_value(atlas_recursion::next_round_2(None, &request)).unwrap()
}

fn catalog_op(output: &str) -> OperationSpec {
    OperationSpec {
        id: "a.q1".into(),
        component: "test".into(),
        inputs: vec![OperationPort {
            role: "x".into(),
            schema: "l1.a".into(),
            required: true,
            value: None,
        }],
        constraints: vec![],
        output_schema: output.into(),
        read_only: true,
        deterministic: true,
    }
}

#[test]
fn r3_requires_external_catalog_context() {
    let operations = vec![catalog_op("q1")];
    let context = r3_context(&operations, vec![]);
    let value = r3_report(&context);
    let report = crate::check_artifact("recursion_report_2", &value);
    assert!(!report.ok);
    assert!(report.checks.iter().any(|entry| {
        entry.name == "infer:recursion.catalog_attestation" && !entry.ok
    }));
}

#[test]
fn r3_catalog_context_must_match_bound_surface_and_composition_set() {
    let operations = vec![catalog_op("q1")];
    let context = r3_context(&operations, vec![]);
    let value = r3_report(&context);
    assert!(crate::check_artifact_with_context("recursion_report_2", &value, Some(&context)).ok);

    let mut stale = context.clone();
    stale.manifest["components"][0]["version"] = serde_json::json!("2");
    assert!(!crate::check_artifact_with_context("recursion_report_2", &value, Some(&stale)).ok);

    let changed_surface = r3_context(&[catalog_op("q2")], vec![]);
    assert!(!crate::check_artifact_with_context("recursion_report_2", &value, Some(&changed_surface)).ok);

    let mut split_manifest = context.clone();
    split_manifest.manifest["operations"][0]["version"] = serde_json::json!("2");
    assert!(!crate::check_artifact_with_context("recursion_report_2", &value, Some(&split_manifest)).ok);

    let mut changed_compositions = context;
    changed_compositions.approved_compositions.push(serde_json::from_value(serde_json::json!({
        "schema": atlas_assembly_contract::SCHEMA_COMPONENT_DEFINITION,
        "id": "approved.new",
        "version": "1",
        "inputs": [],
        "steps": [{"id":"n1","operation":"a.q1","inputs":{}}],
        "outputs": ["n1"],
        "locked_operations": {"a.q1":"1"}
    })).unwrap());
    assert!(!crate::check_artifact_with_context("recursion_report_2", &value, Some(&changed_compositions)).ok);
}

#[test]
fn closure_cannot_drop_a_reachable_schema() {
    let mut value = closure_value();
    value["reachable"].as_array_mut().unwrap().pop();
    let text = check_closure_fixpoint(&value)
        .iter()
        .map(|item| item.at.clone())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("reachable 数量"), "{text}");
}

#[test]
fn closure_cannot_claim_truncation_without_frontier() {
    let mut value = closure_value();
    value["truncated"] = serde_json::json!(true);
    let text = check_closure_fixpoint(&value)
        .iter()
        .map(|item| item.at.clone())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("truncated=true"), "{text}");
}

#[test]
fn closure_witness_must_target_its_schema() {
    let mut value = closure_value();
    value["reachable"][0]["plan"]["target_schema"] = serde_json::json!("other");
    let text = check_closure_fixpoint(&value)
        .iter()
        .map(|item| item.at.clone())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("见证计划目标"), "{text}");
}

fn crystal_value() -> serde_json::Value {
    let path = r#"[{"operation":"arithmetic.add","semantic_key":"sum|v1","effect":"read","output_schema":"atlas.value.scalar/1","inputs":[{"role":"a","kind":"global","schema":"atlas.value.scalar/1"}]}]"#;
    serde_json::json!({
        "schema": SCHEMA_PLAN_CRYSTAL,
        "threshold": 2,
        "candidates": [{
            "path": path,
            "digest": path_digest(path),
            "count": 2,
            "conditions": {"seed": {"1": 2}},
            "conditioned": [],
            "composition": {
                "schema": "atlas.component_definition/1",
                "id": "crystal.abc",
                "version": "1",
                "inputs": [{
                    "name": "a",
                    "schema": "atlas.value.scalar/1",
                    "description": "crystallized input",
                    "required": true
                }],
                "steps": [{
                    "id": "n1",
                    "operation": "arithmetic.add",
                    "inputs": {"a": {"kind": "named", "name": "a", "schema": "atlas.value.scalar/1"}}
                }],
                "outputs": ["n1"],
                "locked_operations": {"arithmetic.add": "v1"},
                "typed_output": {"step": "n1", "schema": "atlas.value.scalar/1"}
            },
            "lineage": [
                {"plan_id": "p1", "result_id": "r1", "roots": ["n1"], "conditions": {"seed": "1"}},
                {"plan_id": "p2", "result_id": "r2", "roots": ["n1"], "conditions": {"seed": "1"}}
            ]
        }],
        "below_threshold": 0,
        "unresolved": [],
        "meta": {"receipts": 2}
    })
}

#[test]
fn self_consistent_crystal_passes() {
    assert!(check_crystal_lineage(&crystal_value()).is_empty());
}

#[test]
fn a_single_root_crystal_must_declare_its_typed_output() {
    let mut value = crystal_value();
    value["candidates"][0]["composition"]
        .as_object_mut()
        .expect("composition object")
        .remove("typed_output");
    let text = check_crystal_lineage(&value)
        .iter()
        .map(|item| item.at.clone())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("没有 typed_output"), "{text}");
}

#[test]
fn a_typed_output_must_name_the_single_root() {
    let mut value = crystal_value();
    value["candidates"][0]["composition"]["typed_output"]["step"] =
        serde_json::json!("other");
    let text = check_crystal_lineage(&value)
        .iter()
        .map(|item| item.at.clone())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("不是唯一输出"), "{text}");
}

fn support_value(digest: &str, id: &str, level: &str) -> serde_json::Value {
    serde_json::json!({
        "schema": "atlas.artifact_ref/1",
        "kind": "spectral",
        "level": level,
        "precision": "P1",
        "digest": digest,
        "id": id,
    })
}

#[test]
fn crystal_lineage_accepts_typed_support_per_record() {
    let mut value = crystal_value();
    // 不同执行的工件版本可以不同：support 属于每条贡献记录，不要求一致。
    value["candidates"][0]["lineage"][0]["support"] = serde_json::json!([support_value(
        &format!("sha256:{}", "a".repeat(64)),
        "measurement.1",
        "L1"
    )]);
    value["candidates"][0]["lineage"][1]["support"] = serde_json::json!([support_value(
        &format!("sha256:{}", "b".repeat(64)),
        "measurement.2",
        "L2"
    )]);
    assert!(check_crystal_lineage(&value).is_empty());
}

#[test]
fn crystal_lineage_names_a_malformed_support_reference() {
    let mut value = crystal_value();
    value["candidates"][0]["lineage"][1]["support"] = serde_json::json!([
        support_value("sha256:nothex", "measurement.1", "L1"),
        support_value(&format!("sha256:{}", "c".repeat(64)), "measurement.2", "L9"),
    ]);
    let text = check_crystal_lineage(&value)
        .iter()
        .map(|item| item.at.clone())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("lineage[1]"), "{text}");
    assert!(text.contains("support[0].digest"), "{text}");
    assert!(text.contains("support[1].level"), "{text}");
}

#[test]
fn crystal_count_must_match_lineage() {
    let mut value = crystal_value();
    value["candidates"][0]["count"] = serde_json::json!(3);
    let text = check_crystal_lineage(&value)
        .iter()
        .map(|item| item.at.clone())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("count=3"), "{text}");
}

#[test]
fn crystal_digest_must_be_recomputable() {
    let mut value = crystal_value();
    value["candidates"][0]["digest"] = serde_json::json!("sha256:0000");
    let text = check_crystal_lineage(&value)
        .iter()
        .map(|item| item.at.clone())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("digest 与路径重算不一致"), "{text}");
}

#[test]
fn crystal_conditions_must_match_lineage() {
    let mut value = crystal_value();
    value["candidates"][0]["conditions"] = serde_json::json!({"seed": {"1": 3}});
    let text = check_crystal_lineage(&value)
        .iter()
        .map(|item| item.at.clone())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("条件分布与 lineage 不一致"), "{text}");
}

#[test]
fn crystal_cannot_hide_a_drifting_condition() {
    let mut value = crystal_value();
    value["candidates"][0]["lineage"][1]["conditions"] = serde_json::json!({"seed": "2"});
    let text = check_crystal_lineage(&value)
        .iter()
        .map(|item| item.at.clone())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("conditioned 与实际漂移条件不一致"), "{text}");
}

fn step(operation: &str) -> serde_json::Value {
    serde_json::json!({
        "status": "ready",
        "operation": operation,
        "output": {"schema": "atlas.value.scalar/1", "value": 4.0},
        "hit_kind": "computed",
    })
}

fn receipt_value() -> serde_json::Value {
    serde_json::json!({
        "schema": SCHEMA_PLAN_RECEIPT,
        "plan": {
            "schema": "atlas.shared_plan/1",
            "id": "plan.two-hop",
            "globals": {},
            "nodes": [
                {"id": "sum", "operation": "arithmetic.add", "output_schema": "atlas.value.scalar/1",
                 "inputs": {"a": "global:a", "b": "global:b"}},
                {"id": "scaled", "operation": "arithmetic.scale", "output_schema": "atlas.value.scalar/1",
                 "inputs": {"value": "cell:sum", "factor": "global:a"}},
            ],
            "roots": ["scaled"],
        },
        "result": {
            "schema": "atlas.shared_plan_result/1",
            "id": "plan.two-hop",
            "complete": true,
            "evaluations": 2,
            "cache_hits": 0,
            "roots": ["scaled"],
            "steps": {"sum": step("arithmetic.add"), "scaled": step("arithmetic.scale")},
        },
        "conditions": {"seed": "1"},
    })
}

#[test]
fn a_self_consistent_receipt_is_quiet() {
    assert!(check_shared_plan_receipt_sound(&receipt_value()).is_empty());
}

#[test]
fn a_receipt_naming_another_run_is_rejected() {
    let mut value = receipt_value();
    value["result"]["id"] = serde_json::json!("plan.some-other-run");
    let text = check_shared_plan_receipt_sound(&value)
        .iter()
        .map(|item| item.at.clone())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("不是同一次执行"), "{text}");
}

#[test]
fn a_receipt_that_drops_a_cell_is_rejected() {
    let mut value = receipt_value();
    value["result"]["steps"]
        .as_object_mut()
        .expect("steps object")
        .remove("sum");
    let text = check_shared_plan_receipt_sound(&value)
        .iter()
        .map(|item| item.at.clone())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("没有记录节点 `sum`"), "{text}");
}

#[test]
fn a_receipt_with_a_foreign_cell_is_rejected() {
    let mut value = receipt_value();
    value["result"]["steps"]["ghost"] = step("arithmetic.add");
    let text = check_shared_plan_receipt_sound(&value)
        .iter()
        .map(|item| item.at.clone())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("计划里没有的 cell `ghost`"), "{text}");
}

#[test]
fn a_receipt_root_outside_the_plan_is_rejected() {
    let mut value = receipt_value();
    value["result"]["roots"] = serde_json::json!(["ghost"]);
    let text = check_shared_plan_receipt_sound(&value)
        .iter()
        .map(|item| item.at.clone())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("不是计划声明的 root"), "{text}");
}

#[test]
fn a_blank_condition_key_or_value_is_rejected() {
    let mut value = receipt_value();
    value["conditions"] = serde_json::json!({"split": " "});
    assert!(!check_shared_plan_receipt_sound(&value).is_empty());
}

#[test]
fn an_unparsable_receipt_reports_one_violation() {
    let violations = check_shared_plan_receipt_sound(&serde_json::json!({"schema": "nope"}));
    assert_eq!(violations.len(), 1);
}

fn graph_node(level: &str, precision: Option<&str>, id: &str, digest_char: char) -> serde_json::Value {
    serde_json::json!({
        "schema": "atlas.artifact_ref/1",
        "kind": format!("kind-{id}"),
        "level": level,
        "precision": precision,
        "digest": format!("sha256:{}", digest_char.to_string().repeat(64)),
        "id": id,
    })
}

fn consumption_graph_value(
    nodes: Vec<serde_json::Value>,
    edges: Vec<(&str, &str)>,
) -> serde_json::Value {
    serde_json::json!({
        "schema": SCHEMA_CONSUMPTION_GRAPH,
        "id": "graph.test",
        "nodes": nodes,
        "edges": edges
            .into_iter()
            .map(|(from, to)| serde_json::json!({
                "from": from,
                "to": to,
                "relation": "consumes",
            }))
            .collect::<Vec<_>>(),
    })
}

#[test]
fn a_valid_l0_l1_l3_consumption_graph_is_quiet() {
    let value = consumption_graph_value(
        vec![
            graph_node("L0", None, "l0", 'a'),
            graph_node("L1", Some("P1"), "l1", 'b'),
            graph_node("L3", Some("P2"), "l3", 'c'),
        ],
        vec![("l0", "l1"), ("l1", "l3")],
    );
    assert!(
        check_consumption_graph_sound(&value).is_empty(),
        "{:?}",
        check_consumption_graph_sound(&value)
    );
}

#[test]
fn precision_laundering_from_p2_to_p0_is_rejected() {
    let value = consumption_graph_value(
        vec![
            graph_node("L1", Some("P2"), "coarse", 'a'),
            graph_node("L2", Some("P0"), "laundered", 'b'),
        ],
        vec![("coarse", "laundered")],
    );
    let text = check_consumption_graph_sound(&value)
        .iter()
        .map(|item| item.at.clone())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("精度洗白"), "{text}");
}

#[test]
fn a_verdict_supported_only_by_l0_is_rejected() {
    let value = consumption_graph_value(
        vec![
            graph_node("L0", None, "object", 'a'),
            graph_node("L3", None, "verdict", 'b'),
        ],
        vec![("object", "verdict")],
    );
    let text = check_consumption_graph_sound(&value)
        .iter()
        .map(|item| item.at.clone())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("缺少 L1 或 L2 证据"), "{text}");
}

fn bundle_ref(
    level: &str,
    precision: Option<&str>,
    id: &str,
    digest_char: char,
) -> serde_json::Value {
    graph_node(level, precision, id, digest_char)
}

fn receipt_with_upstream(upstream: Vec<serde_json::Value>) -> serde_json::Value {
    let mut value = receipt_value();
    value["upstream"] = serde_json::Value::Array(upstream);
    value
}

fn bundle_cross_text(artifacts: &[Value]) -> String {
    check_bundle(artifacts)
        .cross
        .iter()
        .map(|item| format!("{} {} {}", item.rule_id, item.at, item.message))
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn empty_bundle_passes_and_skips_nothing() {
    let report = check_bundle(&[]);
    assert!(report.per_artifact.is_empty());
    assert!(report.cross.is_empty());
    assert_eq!(report.skipped_refs, 0);
    assert!(report.ok());
}

#[test]
fn a_mixed_bundle_checks_each_artifact_and_cross_identity() {
    let graph = consumption_graph_value(
        vec![graph_node("L1", Some("P2"), "measurement.1", 'a')],
        vec![],
    );
    let receipt = receipt_with_upstream(vec![bundle_ref(
        "L1",
        Some("P2"),
        "measurement.1",
        'a',
    )]);
    let plain = serde_json::json!({"schema": "atlas.plain/1", "id": "plain"});
    let report = check_bundle(&[graph, receipt, plain]);
    assert_eq!(report.per_artifact.len(), 3);
    assert!(report.cross.is_empty(), "{:?}", report.cross);
    assert_eq!(report.skipped_refs, 0);
}

#[test]
fn matching_identity_passes_the_cross_gate() {
    let graph = consumption_graph_value(
        vec![graph_node("L2", Some("P2"), "derived.1", 'b')],
        vec![],
    );
    let receipt = receipt_with_upstream(vec![bundle_ref("L2", Some("P2"), "derived.1", 'b')]);
    let report = check_bundle(&[graph, receipt]);
    assert!(report.cross.is_empty(), "{:?}", report.cross);
    assert_eq!(report.skipped_refs, 0);
}

#[test]
fn a_bundle_reference_with_a_different_level_is_named() {
    let graph = consumption_graph_value(
        vec![graph_node("L1", None, "measurement.1", 'a')],
        vec![],
    );
    let receipt = receipt_with_upstream(vec![bundle_ref("L2", None, "measurement.1", 'a')]);
    let text = bundle_cross_text(&[graph, receipt]);
    assert!(text.contains("consumption.bundle_sound"), "{text}");
    assert!(text.contains("upstream[0].level"), "{text}");
    assert!(text.contains("L2"), "{text}");
}

#[test]
fn a_bundle_reference_laundering_precision_is_named() {
    let graph = consumption_graph_value(
        vec![graph_node("L1", Some("P2"), "measurement.1", 'a')],
        vec![],
    );
    let receipt = receipt_with_upstream(vec![bundle_ref(
        "L1",
        Some("P0"),
        "measurement.1",
        'a',
    )]);
    let text = bundle_cross_text(&[graph, receipt]);
    assert!(text.contains("upstream[0].precision"), "{text}");
    assert!(text.contains("精度洗白"), "{text}");
}

#[test]
fn the_identity_table_reports_the_same_id_with_two_digests() {
    let first = consumption_graph_value(
        vec![graph_node("L1", None, "measurement.1", 'a')],
        vec![],
    );
    let second = consumption_graph_value(
        vec![graph_node("L1", None, "measurement.1", 'b')],
        vec![],
    );
    let text = bundle_cross_text(&[first, second]);
    assert!(text.contains("身份表冲突"), "{text}");
    assert!(text.contains("measurement.1"), "{text}");
}

#[test]
fn the_identity_table_reports_one_pair_with_two_levels() {
    let first = consumption_graph_value(
        vec![graph_node("L1", Some("P2"), "measurement.1", 'a')],
        vec![],
    );
    let second = consumption_graph_value(
        vec![graph_node("L2", Some("P2"), "measurement.1", 'a')],
        vec![],
    );
    let text = bundle_cross_text(&[first, second]);
    assert!(text.contains("携带不同 level"), "{text}");
    assert!(text.contains("measurement.1"), "{text}");
}

#[test]
fn an_external_reference_is_skipped_without_a_violation() {
    let graph = consumption_graph_value(
        vec![graph_node("L1", None, "measurement.1", 'a')],
        vec![],
    );
    let receipt = receipt_with_upstream(vec![bundle_ref(
        "L2",
        Some("P0"),
        "external.1",
        'c',
    )]);
    let report = check_bundle(&[graph, receipt]);
    assert!(report.cross.is_empty(), "{:?}", report.cross);
    assert_eq!(report.skipped_refs, 1);
}

#[test]
fn crystal_lineage_support_is_checked_against_the_identity_table() {
    let graph = consumption_graph_value(
        vec![graph_node("L1", Some("P1"), "measurement.1", 'a')],
        vec![],
    );
    let mut crystal = crystal_value();
    crystal["candidates"][0]["lineage"][0]["support"] =
        serde_json::json!([bundle_ref("L2", Some("P1"), "measurement.1", 'a')]);
    let text = bundle_cross_text(&[graph, crystal]);
    assert!(text.contains("lineage[0].support[0].level"), "{text}");
}

#[test]
fn bundle_report_serializes_with_stable_field_order() {
    let value = serde_json::to_value(check_bundle(&[])).expect("bundle report serializes");
    let keys = value
        .as_object()
        .expect("bundle report object")
        .keys()
        .cloned()
        .collect::<Vec<_>>();
    assert_eq!(keys, ["cross", "per_artifact", "skipped_refs"]);
}

#[test]
fn bundle_rule_is_registered_for_the_explicit_entry_point() {
    let rule = crate::rule_by_id(ID_CONSUMPTION_BUNDLE_SOUND).expect("bundle rule is registered");
    assert!(!rule.threshold.is_empty());
    assert!(!rule.remediation.is_empty());
    assert!((rule.check)(&serde_json::json!([])).is_empty());
}
