use crate::*;
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn scalar(value: f64) -> TypedValue {
    TypedValue {
        schema: "atlas.value.scalar/1".into(),
        value: json!(value),
    }
}

struct Arithmetic;
impl ComponentAdapter for Arithmetic {
    fn component(&self) -> Component {
        Component {
            id: "arithmetic".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "arithmetic",
                    "add",
                    &[
                        ("a", "atlas.value.scalar/1", "left"),
                        ("b", "atlas.value.scalar/1", "right"),
                    ],
                    ("sum", "atlas.value.scalar/1", "sum"),
                    true,
                    None,
                ),
                operation(
                    "arithmetic",
                    "scale",
                    &[
                        ("value", "atlas.value.scalar/1", "input"),
                        ("factor", "atlas.value.scalar/1", "scale"),
                    ],
                    ("product", "atlas.value.scalar/1", "product"),
                    true,
                    None,
                ),
            ],
            non_authorities: vec![],
        }
    }
    fn invoke(&self, op: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        let numbers = |name: &str| inputs[name].value.as_f64().unwrap_or(f64::NAN);
        let value = match op.id.as_str() {
            "arithmetic.add" => numbers("a") + numbers("b"),
            "arithmetic.scale" => numbers("value") * numbers("factor"),
            _ => f64::NAN,
        };
        if value.is_finite() {
            crate::operation_result_ready(op, json!(value), inputs)
        } else {
            OperationResult {
                schema: SCHEMA_OPERATION_RESULT.into(),
                operation: op.id.clone(),
                status: ResultStatus::Error,
                output: None,
                issues: vec![],
                provenance: Value::Null,
            }
        }
    }
}

#[test]
fn routes_by_data_and_composes_second_and_third_order_computations() {
    let mut catalog = Catalog::new();
    catalog.register(Arithmetic);
    let composition: Composition = serde_json::from_value(json!({
        "schema": "atlas.assembly.composition/1",
        "id": "second-and-third-order",
        "inputs": {
            "a": {"kind": "inline", "value": {"schema": "atlas.value.scalar/1", "value": 2}},
            "b": {"kind": "inline", "value": {"schema": "atlas.value.scalar/1", "value": 3}},
            "factor": {"kind": "inline", "value": {"schema": "atlas.value.scalar/1", "value": 4}}
        },
        "steps": [
            {"id": "sum", "operation": "arithmetic.add", "inputs": {"a": {"kind": "named", "name": "a", "schema": "atlas.value.scalar/1"}, "b": {"kind": "named", "name": "b", "schema": "atlas.value.scalar/1"}}},
            {"id": "scaled", "operation": "arithmetic.scale", "inputs": {"value": {"kind": "named", "name": "sum", "schema": "atlas.value.scalar/1"}, "factor": {"kind": "named", "name": "factor", "schema": "atlas.value.scalar/1"}}},
            {"id": "final", "operation": "arithmetic.add", "inputs": {"a": {"kind": "named", "name": "scaled", "schema": "atlas.value.scalar/1"}, "b": {"kind": "named", "name": "sum", "schema": "atlas.value.scalar/1"}}}
        ],
        "outputs": ["final"]
    })).expect("portable composition");
    let result = compose(&catalog, None, &composition);
    assert!(result.complete, "{:?}", result.steps);
    assert_eq!(result.outputs["final"].value, json!(25.0));
}

#[test]
fn component_removal_and_missing_inputs_are_explicit_results() {
    let mut catalog = Catalog::new();
    catalog.register(Arithmetic);
    assert!(catalog.remove("arithmetic").is_some());
    let missing = catalog.invoke("arithmetic.add", &BTreeMap::new());
    assert_eq!(missing.issues[0].code, "unknown_operation");

    let catalog = Catalog::new();
    let missing = catalog.invoke("process.benchmark", &BTreeMap::new());
    assert_eq!(missing.status, ResultStatus::Error);
    assert_eq!(missing.issues[0].code, "unknown_operation");

    let mut catalog = Catalog::new();
    catalog.register(Arithmetic);
    let mut inputs = BTreeMap::new();
    inputs.insert("a".into(), scalar(1.0));
    let result = catalog.invoke("arithmetic.add", &inputs);
    assert_eq!(result.status, ResultStatus::NeedsInput);
    assert!(result.output.is_none());
}

#[test]
fn schema_mismatch_and_bad_pointer_do_not_become_null() {
    let mut catalog = Catalog::new();
    catalog.register(Arithmetic);
    let mut inputs = BTreeMap::new();
    inputs.insert(
        "a".into(),
        TypedValue {
            schema: "atlas.value.string/1".into(),
            value: json!("2"),
        },
    );
    inputs.insert("b".into(), scalar(3.0));
    let result = catalog.invoke("arithmetic.add", &inputs);
    assert_eq!(result.status, ResultStatus::Error);
    assert_eq!(result.issues[0].code, "schema_mismatch");

    let globals = BTreeMap::new();
    let steps = BTreeMap::new();
    let resolver = Resolver::new(None, &globals, &steps);
    let input = extract(
        inline("atlas.value.scalar/1", json!(2)),
        "/missing",
        "atlas.value.scalar/1",
    );
    assert_eq!(
        resolver.resolve(&input).unwrap_err().code,
        "missing_pointer"
    );

    // 空指针表示整个值：已知的 schema 不能被调用方改写；非空指针才由调用方声明子值类型。
    let steps = BTreeMap::from([("sum".to_string(), scalar(5.0))]);
    let resolver = Resolver::new(None, &globals, &steps);
    let relabel = InputValue::Step {
        step: "sum".into(),
        pointer: String::new(),
        schema: "atlas.value.string/1".into(),
    };
    assert_eq!(
        resolver.resolve(&relabel).unwrap_err().code,
        "schema_mismatch"
    );
    let relabel = extract(
        inline("atlas.value.scalar/1", json!(2)),
        "",
        "atlas.value.string/1",
    );
    assert_eq!(
        resolver.resolve(&relabel).unwrap_err().code,
        "schema_mismatch"
    );
}

#[test]
fn re_registering_a_component_replaces_its_previous_operations() {
    struct Narrowed;
    impl ComponentAdapter for Narrowed {
        fn component(&self) -> Component {
            Component {
                id: "arithmetic".into(),
                version: "2".into(),
                operations: vec![operation(
                    "arithmetic",
                    "add",
                    &[
                        ("a", "atlas.value.scalar/1", "left"),
                        ("b", "atlas.value.scalar/1", "right"),
                    ],
                    ("sum", "atlas.value.scalar/1", "sum"),
                    true,
                    None,
                )],
                non_authorities: vec![],
            }
        }
        fn invoke(&self, op: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
            let value = inputs["a"].value.as_f64().unwrap() + inputs["b"].value.as_f64().unwrap();
            crate::operation_result_ready(op, json!(value), inputs)
        }
    }
    let mut catalog = Catalog::new();
    catalog.register(Arithmetic);
    assert!(catalog.operation("arithmetic.scale").is_some());
    catalog.register(Narrowed);
    assert!(
        catalog.operation("arithmetic.scale").is_none(),
        "old route must not outlive its adapter"
    );
    let mut inputs = BTreeMap::new();
    inputs.insert("a".into(), scalar(1.0));
    inputs.insert("b".into(), scalar(2.0));
    assert_eq!(
        catalog.invoke("arithmetic.add", &inputs).status,
        ResultStatus::Ready
    );
}

#[test]
fn composition_schema_is_generated_from_rust_types() {
    let schema = serde_json::to_value(composition_schema()).expect("schema");
    assert!(schema.to_string().contains("CompositionStep"));
    let manifest = Catalog::discover().manifest();
    assert!(manifest["operations"].as_array().is_some());
}

fn port(name: &str) -> Port {
    Port {
        name: name.into(),
        schema: "atlas.value.scalar/1".into(),
        description: name.into(),
        required: true,
    }
}

fn registered_definition() -> CompositionDefinition {
    CompositionDefinition {
        schema: SCHEMA_COMPONENT_DEFINITION.into(),
        id: "composition.second_and_third".into(),
        version: "1".into(),
        inputs: vec![port("a"), port("b"), port("factor")],
        steps: serde_json::from_value(json!([
            {"id": "sum", "operation": "arithmetic.add", "inputs": {
                "a": {"kind": "named", "name": "a", "schema": "atlas.value.scalar/1"},
                "b": {"kind": "named", "name": "b", "schema": "atlas.value.scalar/1"}}},
            {"id": "scaled", "operation": "arithmetic.scale", "inputs": {
                "value": {"kind": "named", "name": "sum", "schema": "atlas.value.scalar/1"},
                "factor": {"kind": "named", "name": "factor", "schema": "atlas.value.scalar/1"}}},
            {"id": "final", "operation": "arithmetic.add", "inputs": {
                "a": {"kind": "named", "name": "scaled", "schema": "atlas.value.scalar/1"},
                "b": {"kind": "named", "name": "sum", "schema": "atlas.value.scalar/1"}}}
        ])).expect("steps"),
        outputs: vec!["final".into()],
        locked_operations: BTreeMap::new(),
        typed_output: None,
    }
}

#[test]
fn composition_definition_registers_as_an_operation() {
    let mut catalog = Catalog::new();
    catalog.register(Arithmetic);
    let registered = catalog
        .register_composition(registered_definition())
        .expect("composition registers");
    assert_eq!(
        registered.locked_operations.get("arithmetic.add"),
        Some(&"1".to_string())
    );
    assert!(catalog.operation("composition.second_and_third").is_some());
    assert!(catalog.composition("composition.second_and_third").is_some());
    assert_eq!(
        catalog.compositions().iter().map(|definition| definition.id.as_str()).collect::<Vec<_>>(),
        vec!["composition.second_and_third"]
    );
    assert!(catalog
        .components()
        .iter()
        .any(|component| component.id == "composition"));

    let mut inputs = BTreeMap::new();
    inputs.insert("a".into(), scalar(2.0));
    inputs.insert("b".into(), scalar(3.0));
    inputs.insert("factor".into(), scalar(4.0));
    let result = catalog.invoke("composition.second_and_third", &inputs);
    assert_eq!(result.status, ResultStatus::Ready, "{:?}", result.issues);
    let output = result.output.expect("composition result");
    assert_eq!(output.schema, SCHEMA_COMPOSITION_RESULT);
    assert_eq!(output.value["complete"], json!(true));
    assert_eq!(output.value["outputs"]["final"]["value"], json!(25.0));
    assert_eq!(result.provenance["complete"], json!(true));
}

#[test]
fn incomplete_composition_reports_outer_status_and_preserves_downstream_metadata() {
    let mut catalog = Catalog::new();
    catalog.register(Arithmetic);
    let definition = registered_definition();
    let mut registered = Catalog::new();
    registered.register(Arithmetic);
    registered.register_composition(definition.clone()).expect("composition");
    let composition = definition.to_composition(BTreeMap::from([
        ("a".into(), scalar(2.0)),
        ("b".into(), scalar(3.0)),
    ]));
    let partial = compose(&registered, None, &composition);
    assert!(!partial.complete);
    let envelope = partial.to_component_envelope("composition", "1");
    assert_eq!(envelope.schema, SCHEMA_COMPONENT_ENVELOPE);
    assert_eq!(envelope.message.extensions["status"], json!("needs_input"));
    assert_eq!(envelope.message.extensions["provenance"]["complete"], json!(false));
    assert!(envelope.message.extensions["evidence"].is_array());
    assert_eq!(envelope.message.outputs["output"].state, ValueState::Ready);
    assert_eq!(envelope.message.outputs["output"].value.as_ref().unwrap().schema, SCHEMA_COMPOSITION_RESULT);
}

#[test]
fn composition_definition_rejects_invalid_dags() {
    let mut catalog = Catalog::new();
    catalog.register(Arithmetic);

    let mut unknown = registered_definition();
    unknown.id = "composition.unknown".into();
    unknown.steps[0].operation = "arithmetic.nope".into();
    let errors = catalog.register_composition(unknown).unwrap_err();
    assert!(errors.iter().any(|item| item.contains("不存在")), "{errors:?}");

    let mut duplicate = registered_definition();
    duplicate.id = "composition.duplicate".into();
    duplicate.steps[1].id = duplicate.steps[0].id.clone();
    let errors = catalog.register_composition(duplicate).unwrap_err();
    assert!(errors.iter().any(|item| item.contains("重复")), "{errors:?}");

    let mut bad_output = registered_definition();
    bad_output.id = "composition.bad_output".into();
    bad_output.outputs = vec!["missing".into()];
    let errors = catalog.register_composition(bad_output).unwrap_err();
    assert!(errors.iter().any(|item| item.contains("不是已声明的 step")), "{errors:?}");

    let mut collision = registered_definition();
    collision.id = "arithmetic.add".into();
    let errors = catalog.register_composition(collision).unwrap_err();
    assert!(errors.iter().any(|item| item.contains("已被占用")), "{errors:?}");

    let mut wrong_lock = registered_definition();
    wrong_lock.id = "composition.wrong_lock".into();
    wrong_lock
        .locked_operations
        .insert("arithmetic.add".into(), "99".into());
    let errors = catalog.register_composition(wrong_lock).unwrap_err();
    assert!(errors.iter().any(|item| item.contains("锁定")), "{errors:?}");
}

#[test]
fn composition_registration_rejects_port_and_binding_drift() {
    let mut catalog = Catalog::new();
    catalog.register(Arithmetic);

    let binding = |value: Value| serde_json::from_value::<InputValue>(value).expect("binding");

    let mut unknown_input = registered_definition();
    unknown_input.id = "composition.unknown_input".into();
    unknown_input.steps[0].inputs.insert(
        "c".into(),
        binding(json!({"kind": "named", "name": "a", "schema": "atlas.value.scalar/1"})),
    );
    let errors = catalog.register_composition(unknown_input).unwrap_err();
    assert!(
        errors.iter().any(|item| item.contains("不在 operation")),
        "{errors:?}"
    );

    let mut missing_required = registered_definition();
    missing_required.id = "composition.missing_required".into();
    missing_required.steps[0].inputs.remove("b");
    let errors = catalog.register_composition(missing_required).unwrap_err();
    assert!(
        errors.iter().any(|item| item.contains("缺少 operation")),
        "{errors:?}"
    );

    let mut wrong_schema = registered_definition();
    wrong_schema.id = "composition.wrong_schema".into();
    wrong_schema.steps[0].inputs.insert(
        "a".into(),
        binding(json!({"kind": "named", "name": "a", "schema": "atlas.value.other/1"})),
    );
    let errors = catalog.register_composition(wrong_schema).unwrap_err();
    assert!(
        errors.iter().any(|item| item.contains("端口要求")),
        "{errors:?}"
    );

    let mut wrong_global = registered_definition();
    wrong_global.id = "composition.wrong_global".into();
    wrong_global.inputs[0].schema = "atlas.value.other/1".into();
    let errors = catalog.register_composition(wrong_global).unwrap_err();
    assert!(
        errors.iter().any(|item| item.contains("全局端口声明")),
        "{errors:?}"
    );

    let mut unknown_reference = registered_definition();
    unknown_reference.id = "composition.unknown_reference".into();
    unknown_reference.steps[0].inputs.insert(
        "b".into(),
        binding(json!({"kind": "named", "name": "missing", "schema": "atlas.value.scalar/1"})),
    );
    let errors = catalog.register_composition(unknown_reference).unwrap_err();
    assert!(
        errors.iter().any(|item| item.contains("既不是全局输入")),
        "{errors:?}"
    );

    let mut unknown_step = registered_definition();
    unknown_step.id = "composition.unknown_step".into();
    unknown_step.steps[0].inputs.insert(
        "b".into(),
        binding(
            json!({"kind": "step", "step": "missing", "pointer": "", "schema": "atlas.value.scalar/1"}),
        ),
    );
    let errors = catalog.register_composition(unknown_step).unwrap_err();
    assert!(
        errors.iter().any(|item| item.contains("未声明的 step")),
        "{errors:?}"
    );
}

#[test]
fn composition_registration_rejects_step_cycles() {
    let mut catalog = Catalog::new();
    catalog.register(Arithmetic);
    let mut definition = registered_definition();
    definition.id = "composition.cycle".into();
    definition.steps[0].inputs.insert(
        "a".into(),
        serde_json::from_value(json!({
            "kind": "step", "step": "final", "pointer": "", "schema": "atlas.value.scalar/1"
        }))
        .expect("binding"),
    );
    definition.steps[2].inputs.insert(
        "a".into(),
        serde_json::from_value(json!({
            "kind": "step", "step": "sum", "pointer": "", "schema": "atlas.value.scalar/1"
        }))
        .expect("binding"),
    );
    let errors = catalog.register_composition(definition).unwrap_err();
    assert!(
        errors.iter().any(|item| item.contains("循环依赖")),
        "{errors:?}"
    );
}

#[test]
fn composition_registration_allows_consumer_before_producer() {
    let mut catalog = Catalog::new();
    catalog.register(Arithmetic);
    let mut definition = registered_definition();
    definition.id = "composition.forward".into();
    let steps = definition.steps;
    definition.steps = vec![steps[2].clone(), steps[1].clone(), steps[0].clone()];
    let registered = catalog
        .register_composition(definition)
        .expect("consumer-before-producer is a valid DAG");

    let mut inputs = BTreeMap::new();
    inputs.insert("a".into(), scalar(2.0));
    inputs.insert("b".into(), scalar(3.0));
    inputs.insert("factor".into(), scalar(4.0));
    let result = catalog.invoke(&registered.id, &inputs);
    assert_eq!(result.status, ResultStatus::Ready, "{:?}", result.issues);
    let output = result.output.expect("composition result");
    assert_eq!(output.value["outputs"]["final"]["value"], json!(25.0));
}

#[test]
fn nested_composition_runs_and_version_drift_is_explicit() {
    struct VersionTwo;
    impl ComponentAdapter for VersionTwo {
        fn component(&self) -> Component {
            let mut add = operation(
                "arithmetic",
                "add",
                &[
                    ("a", "atlas.value.scalar/1", "left"),
                    ("b", "atlas.value.scalar/1", "right"),
                ],
                ("sum", "atlas.value.scalar/1", "sum"),
                true,
                None,
            );
            add.version = "2".into();
            let mut scale = operation(
                "arithmetic",
                "scale",
                &[
                    ("value", "atlas.value.scalar/1", "input"),
                    ("factor", "atlas.value.scalar/1", "scale"),
                ],
                ("product", "atlas.value.scalar/1", "product"),
                true,
                None,
            );
            scale.version = "2".into();
            Component {
                id: "arithmetic".into(),
                version: "2".into(),
                operations: vec![add, scale],
                non_authorities: vec![],
            }
        }
        fn invoke(&self, op: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
            let numbers = |name: &str| inputs[name].value.as_f64().unwrap_or(f64::NAN);
            let value = match op.id.as_str() {
                "arithmetic.add" => numbers("a") + numbers("b"),
                "arithmetic.scale" => numbers("value") * numbers("factor"),
                _ => f64::NAN,
            };
            crate::operation_result_ready(op, json!(value), inputs)
        }
    }

    let mut catalog = Catalog::new();
    catalog.register(Arithmetic);
    let mut inner = registered_definition();
    inner.id = "composition.inner".into();
    inner.inputs = vec![port("a"), port("b"), port("factor")];
    catalog.register_composition(inner).expect("inner");

    let outer = CompositionDefinition {
        schema: SCHEMA_COMPONENT_DEFINITION.into(),
        id: "composition.outer".into(),
        version: "1".into(),
        inputs: vec![port("a"), port("b"), port("factor")],
        steps: serde_json::from_value(json!([
            {"id": "inner", "operation": "composition.inner", "inputs": {
                "a": {"kind": "named", "name": "a", "schema": "atlas.value.scalar/1"},
                "b": {"kind": "named", "name": "b", "schema": "atlas.value.scalar/1"},
                "factor": {"kind": "named", "name": "factor", "schema": "atlas.value.scalar/1"}}}
        ]))
        .expect("steps"),
        outputs: vec!["inner".into()],
        locked_operations: BTreeMap::new(),
        typed_output: None,
    };
    catalog.register_composition(outer).expect("outer");
    let mut inputs = BTreeMap::new();
    inputs.insert("a".into(), scalar(2.0));
    inputs.insert("b".into(), scalar(3.0));
    inputs.insert("factor".into(), scalar(4.0));
    let result = catalog.invoke("composition.outer", &inputs);
    assert_eq!(result.status, ResultStatus::Ready, "{:?}", result.issues);
    let output = result.output.expect("outer result");
    assert_eq!(output.value["complete"], json!(true));
    assert_eq!(output.value["outputs"]["inner"]["value"]["complete"], json!(true));
    assert_eq!(
        output.value["outputs"]["inner"]["value"]["outputs"]["final"]["value"],
        json!(25.0)
    );

    // Replacing the arithmetic adapter changes the operation version after
    // registration; the pinned inner composition must refuse to run, while the
    // outer composition still returns a readable partial result.
    catalog.register(VersionTwo);
    let drift = catalog.invoke("composition.outer", &inputs);
    assert_eq!(drift.status, ResultStatus::NeedsInput, "{:?}", drift.issues);
    let output = drift.output.expect("partial outer result");
    assert_eq!(output.value["complete"], json!(false));
    let inner_step = output.value["steps"]
        .as_array()
        .expect("steps")
        .iter()
        .find(|step| step["id"] == json!("inner"))
        .expect("inner step");
    assert_eq!(inner_step["result"]["status"], json!("error"));
    assert_eq!(
        inner_step["result"]["issues"][0]["code"],
        json!("version_drift")
    );
}

#[test]
fn removing_a_composition_removes_its_route() {
    let mut catalog = Catalog::new();
    catalog.register(Arithmetic);
    catalog
        .register_composition(registered_definition())
        .expect("composition");
    assert!(catalog.remove("composition.second_and_third").is_some());
    assert!(catalog.operation("composition.second_and_third").is_none());
    assert!(catalog.composition("composition.second_and_third").is_none());
    let result = catalog.invoke("composition.second_and_third", &BTreeMap::new());
    assert_eq!(result.issues[0].code, "unknown_operation");
}

#[test]
fn variant_implementations_are_explicit_and_leave_the_default_untouched() {
    struct PlusOne;
    impl ComponentAdapter for PlusOne {
        fn component(&self) -> Component {
            Component {
                id: "arithmetic-plus-one".into(),
                version: "1".into(),
                operations: vec![operation(
                    "arithmetic",
                    "add",
                    &[
                        ("a", "atlas.value.scalar/1", "left"),
                        ("b", "atlas.value.scalar/1", "right"),
                    ],
                    ("sum", "atlas.value.scalar/1", "sum"),
                    true,
                    None,
                )],
                non_authorities: vec![],
            }
        }
        fn invoke(&self, op: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
            let value = inputs["a"].value.as_f64().unwrap()
                + inputs["b"].value.as_f64().unwrap()
                + 1.0;
            crate::operation_result_ready(op, json!(value), inputs)
        }
    }

    let mut catalog = Catalog::new();
    catalog.register(Arithmetic);
    catalog
        .register_variant("plus_one", std::sync::Arc::new(PlusOne))
        .expect("variant registers");
    let mut inputs = BTreeMap::new();
    inputs.insert("a".into(), scalar(2.0));
    inputs.insert("b".into(), scalar(3.0));
    let default = catalog.invoke("arithmetic.add", &inputs);
    assert_eq!(default.output.unwrap().value, json!(5.0));
    let variant = catalog.invoke_variant("arithmetic.add", "plus_one", &inputs);
    assert_eq!(variant.output.unwrap().value, json!(6.0));
    assert_eq!(variant.provenance["variant"], json!("plus_one"));
    assert_eq!(catalog.variants("arithmetic.add"), vec!["plus_one"]);
    let unknown = catalog.invoke_variant("arithmetic.add", "missing", &inputs);
    assert_eq!(unknown.issues[0].code, "unknown_variant");
}

#[test]
fn variant_with_different_ports_is_rejected() {
    struct WrongPorts;
    impl ComponentAdapter for WrongPorts {
        fn component(&self) -> Component {
            Component {
                id: "wrong".into(),
                version: "1".into(),
                operations: vec![operation(
                    "arithmetic",
                    "add",
                    &[
                        ("a", atlas_assembly_contract::SCHEMA_VALUE_STRING, "wrong"),
                        ("b", "atlas.value.scalar/1", "right"),
                    ],
                    ("sum", "atlas.value.scalar/1", "sum"),
                    true,
                    None,
                )],
                non_authorities: vec![],
            }
        }
        fn invoke(&self, op: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
            crate::operation_result_ready(op, json!(0.0), inputs)
        }
    }
    let mut catalog = Catalog::new();
    catalog.register(Arithmetic);
    let errors = catalog
        .register_variant("wrong", std::sync::Arc::new(WrongPorts))
        .unwrap_err();
    assert!(errors.iter().any(|item| item.contains("端口不一致")), "{errors:?}");
}

/// 提供方索引必须满足与它同名、同 schema id 的那份契约。
///
/// 曾经的事实：`atlas-assembly-contract::ComponentIndex`（生成 `atlas.component_index.schema.json`
/// 的类型）要求 `id`，而 CLI 真正产出的 `discovery::provider::ComponentIndex` 接住调用方给的 id 却
/// 把它丢掉，于是 `atlas component index` 的产物过不了 `atlas check`。一个契约 id 不允许有两种形状。
#[test]
fn provider_index_satisfies_the_shared_component_index_contract() {
    let index = ComponentIndex::from_catalog(&Catalog::discover(), None);
    let value = serde_json::to_value(&index).expect("索引可序列化");
    let contract: atlas_assembly_contract::ComponentIndex =
        serde_json::from_value(value.clone()).expect("提供方产物必须能按契约类型读回");

    assert_eq!(value["schema"].as_str(), Some(atlas_assembly_contract::contract::SCHEMA_COMPONENT_INDEX));
    assert!(value.get("id").is_some(), "契约必填的 id 不能丢");
    assert_eq!(contract.id, "catalog", "由目录生成的索引，身份要说出它来自哪里");
    assert_eq!(contract.components.len(), index.components.len());
    assert!(
        value.get("generated_from").is_some(),
        "generated_from 已写进契约：提供方记录条目数的地方必须在契约里"
    );
    for record in value["components"].as_array().expect("components 是数组") {
        assert!(
            record.get("id").is_some() && record.get("version").is_some(),
            "ComponentRecord 的必填项缺失：{record}"
        );
    }
}

/// 带后端清单时身份随之改变，且仍然满足同一份契约（不是靠跳过校验得来的通过）。
#[test]
fn index_with_backends_still_satisfies_the_contract() {
    // CARGO_MANIFEST_DIR = <仓库根>/crates/atlas-assembly ⇒ 上两层才是仓库根。
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|crates| crates.parent())
        .expect("crates/<crate> 的上两层是仓库根")
        .join("backends");
    let registry =
        atlas_backend::BackendRegistry::load_dir(&dir).expect("读取仓库 backends/ 清单");
    let index = ComponentIndex::from_catalog(&Catalog::discover(), Some(&registry));
    let value = serde_json::to_value(&index).expect("序列化");
    let contract: atlas_assembly_contract::ComponentIndex =
        serde_json::from_value(value.clone()).expect("按契约读回");
    assert_eq!(contract.id, "catalog+backends");
    assert_eq!(
        value["generated_from"]["backend_manifests"].as_u64(),
        Some(registry.entries().len() as u64),
        "后端清单数必须记在契约内的 generated_from 里"
    );
}
