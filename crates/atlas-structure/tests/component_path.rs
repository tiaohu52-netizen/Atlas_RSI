//! 组件路径集成测试：走 `atlas-assembly` 的目录与路由，把**端口契约**真的过一遍。
//!
//! 为什么不只测纯函数：`structure.pattern.match` 的输入是两个 typed port
//! （`atlas.model_graph/1` + `atlas.pattern_set/1`），输出是 `atlas.role_annotation/1`。
//! schema 相等检查、缺输入的 `needs_input`、把上一步输出接成下一步输入的 `Step` 绑定，
//! 都发生在 assembly 层，不在 crate 的纯函数里。这里钉住的正是这一层。

use atlas_assembly::{
    compose, Catalog, Composition, CompositionStep, InputValue, ResultStatus, TypedValue,
};
use atlas_structure::{SCHEMA_EQUATION, SCHEMA_MODEL_GRAPH, SCHEMA_PATTERN_SET, SCHEMA_ROLE_ANNOTATION};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn graph_value() -> Value {
    json!({
        "schema": SCHEMA_MODEL_GRAPH,
        "model_digest": "sha256:component-fixture",
        "nodes": [
            { "id": "n0", "kind": "constant", "inputs": [] },
            { "id": "n1", "kind": "parameter", "inputs": [] },
            { "id": "n2", "kind": "parameter", "inputs": [] },
            { "id": "n3", "kind": "parameter", "inputs": [] },
            { "id": "n4", "kind": "contract", "inputs": ["n0", "n1"], "attrs": {"op": "matmul"} },
            { "id": "n5", "kind": "contract", "inputs": ["n0", "n2"], "attrs": {"op": "matmul"} },
            { "id": "n6", "kind": "contract", "inputs": ["n0", "n3"], "attrs": {"op": "matmul"} },
            { "id": "n7", "kind": "contract", "inputs": ["n4", "n5"], "attrs": {"op": "matmul"} },
            { "id": "n8", "kind": "softmax", "inputs": ["n7"], "attrs": {"op": "softmax", "axis": "seq"} },
            { "id": "n9", "kind": "contract", "inputs": ["n8", "n6"], "attrs": {"op": "matmul"} }
        ]
    })
}

fn pattern_value() -> Value {
    json!({
        "schema": SCHEMA_PATTERN_SET,
        "shipped": ["attention_like", "feed_forward_like", "norm_like"]
    })
}

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue { schema: schema.into(), value }
}

#[test]
fn the_component_is_discovered_with_two_operations_and_typed_ports() {
    let catalog = Catalog::discover();
    for id in ["structure.pattern.match", "structure.equation.render"] {
        let operation = catalog
            .operation(id)
            .unwrap_or_else(|| panic!("组件目录里没有 {id}"));
        assert_eq!(operation.component, "structure");
        assert!(operation.deterministic && operation.read_only);
        for port in operation.inputs.iter().chain(std::iter::once(&operation.output)) {
            assert!(
                [
                    SCHEMA_MODEL_GRAPH,
                    SCHEMA_PATTERN_SET,
                    SCHEMA_ROLE_ANNOTATION,
                    SCHEMA_EQUATION
                ]
                .contains(&port.schema.as_str()),
                "端口 {} 用了没注册的 schema {}",
                port.name,
                port.schema
            );
        }
    }
    let manifest = catalog.manifest();
    assert!(manifest["components"]
        .as_array()
        .unwrap()
        .iter()
        .any(|component| component["id"] == "structure"));
}

#[test]
fn invoking_through_the_catalog_annotates_and_marks_the_provenance() {
    let catalog = Catalog::discover();
    let inputs = BTreeMap::from([
        ("graph".to_string(), direct(SCHEMA_MODEL_GRAPH, graph_value())),
        ("patterns".to_string(), direct(SCHEMA_PATTERN_SET, pattern_value())),
    ]);
    let result = catalog.invoke("structure.pattern.match", &inputs);
    assert_eq!(result.status, ResultStatus::Ready, "{:?}", result.issues);
    let output = result.output.expect("ready 结果必须带输出");
    assert_eq!(output.schema, SCHEMA_ROLE_ANNOTATION);
    assert_eq!(output.value["schema"], SCHEMA_ROLE_ANNOTATION);
    assert_eq!(output.value["model_digest"], "sha256:component-fixture");
    // 两个输入的来源身份进入 provenance，标注可追溯到那次输入。
    let provenance = serde_json::to_string(&result.provenance).unwrap();
    assert!(provenance.contains("graph"), "{provenance}");
    assert!(provenance.contains("patterns"), "{provenance}");
    assert!(provenance.contains("sha256:"), "{provenance}");

    let roles: Vec<&str> = output
        .value["annotations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["role"].as_str().unwrap())
        .collect();
    assert!(roles.contains(&"attention_like"), "{roles:?}");
    assert!(
        roles.contains(&atlas_structure::ROLE_UNANNOTATED),
        "没被模式覆盖的节点仍要出现在输出里：{roles:?}"
    );
}

#[test]
fn port_contract_rejects_wrong_schema_and_missing_input_without_inventing_a_value() {
    let catalog = Catalog::discover();
    // 把模式集塞进图端口：schema 字符串不相等就必须拒绝，不能靠适配器糊过去。
    let swapped = BTreeMap::from([
        ("graph".to_string(), direct(SCHEMA_PATTERN_SET, pattern_value())),
        ("patterns".to_string(), direct(SCHEMA_PATTERN_SET, pattern_value())),
    ]);
    let rejected = catalog.invoke("structure.pattern.match", &swapped);
    assert_eq!(rejected.status, ResultStatus::Error);
    assert_eq!(rejected.issues[0].code, "schema_mismatch", "{:?}", rejected.issues);
    assert!(rejected.output.is_none());

    let half = BTreeMap::from([("graph".to_string(), direct(SCHEMA_MODEL_GRAPH, graph_value()))]);
    let incomplete = catalog.invoke("structure.pattern.match", &half);
    assert_eq!(incomplete.status, ResultStatus::NeedsInput);
    assert_eq!(incomplete.issues[0].code, "needs_input");
    assert_eq!(incomplete.issues[0].path, "patterns");

    let extra = BTreeMap::from([
        ("graph".to_string(), direct(SCHEMA_MODEL_GRAPH, graph_value())),
        ("patterns".to_string(), direct(SCHEMA_PATTERN_SET, pattern_value())),
        ("sneaky".to_string(), direct(SCHEMA_MODEL_GRAPH, graph_value())),
    ]);
    let unknown = catalog.invoke("structure.pattern.match", &extra);
    assert_eq!(unknown.issues[0].code, "unknown_input", "{:?}", unknown.issues);
}

#[test]
fn a_dangling_input_is_an_error_but_missing_shape_is_missing() {
    let catalog = Catalog::discover();
    let broken = json!({
        "schema": SCHEMA_MODEL_GRAPH,
        "model_digest": "sha256:broken",
        "nodes": [{ "id": "n0", "kind": "contract", "inputs": ["ghost"] }]
    });
    let inputs = BTreeMap::from([
        ("graph".to_string(), direct(SCHEMA_MODEL_GRAPH, broken)),
        ("patterns".to_string(), direct(SCHEMA_PATTERN_SET, pattern_value())),
    ]);
    let result = catalog.invoke("structure.pattern.match", &inputs);
    assert_eq!(result.status, ResultStatus::Error, "{result:?}");
    assert_eq!(result.issues[0].code, "structure_input_invalid");
    assert!(result.issues[0].message.contains("ghost"), "{:?}", result.issues);

    // 没有形状、没有单位：同一批端口必须给出 ready + missing 说明，而不是失败。
    let sparse = json!({
        "schema": SCHEMA_MODEL_GRAPH,
        "model_digest": "sha256:sparse",
        "nodes": [{ "id": "n0", "kind": "normalize", "inputs": [] }]
    });
    let sparse_inputs = BTreeMap::from([
        ("graph".to_string(), direct(SCHEMA_MODEL_GRAPH, sparse)),
        ("patterns".to_string(), direct(SCHEMA_PATTERN_SET, pattern_value())),
    ]);
    let ready = catalog.invoke("structure.pattern.match", &sparse_inputs);
    assert_eq!(ready.status, ResultStatus::Ready, "{:?}", ready.issues);
    let text = serde_json::to_string(&ready.output.unwrap().value).unwrap();
    assert!(text.contains("形状未声明"), "{text}");
}

#[test]
fn annotation_flows_into_equation_render_through_a_composition() {
    // 两步组合：上一步的 `atlas.role_annotation/1` 输出按 `Step` 绑定接进下一步输入端口。
    let catalog = Catalog::discover();
    let inputs = BTreeMap::from([
        ("graph".to_string(), InputValue::Inline { value: direct(SCHEMA_MODEL_GRAPH, graph_value()) }),
        ("patterns".to_string(), InputValue::Inline { value: direct(SCHEMA_PATTERN_SET, pattern_value()) }),
    ]);
    let steps = vec![
        CompositionStep {
            id: "annotated".into(),
            operation: "structure.pattern.match".into(),
            inputs: BTreeMap::from([
                ("graph".into(), InputValue::Named { name: "graph".into(), schema: SCHEMA_MODEL_GRAPH.into() }),
                ("patterns".into(), InputValue::Named { name: "patterns".into(), schema: SCHEMA_PATTERN_SET.into() }),
            ]),
        },
        CompositionStep {
            id: "rendered".into(),
            operation: "structure.equation.render".into(),
            inputs: BTreeMap::from([
                ("graph".into(), InputValue::Named { name: "graph".into(), schema: SCHEMA_MODEL_GRAPH.into() }),
                ("annotation".into(), InputValue::Step { step: "annotated".into(), pointer: "".into(), schema: SCHEMA_ROLE_ANNOTATION.into() }),
            ]),
        },
    ];
    let result = compose(
        &catalog,
        None,
        &Composition {
            schema: "atlas.assembly.composition/1".into(),
            id: "structure-annotate-then-render".into(),
            inputs,
            steps,
            outputs: vec!["rendered".into()],
        },
    );
    assert!(result.complete, "{:?}", result.steps.iter().map(|step| (&step.id, &step.result.issues)).collect::<Vec<_>>());
    let rendered = &result.outputs["rendered"].value;
    assert_eq!(rendered["schema"], SCHEMA_EQUATION);
    assert_eq!(rendered["model_digest"], "sha256:component-fixture");
    let equations = rendered["equations"].as_array().unwrap();
    assert!(!equations.is_empty());
    let attention = equations
        .iter()
        .find(|item| item["role"] == "attention_like")
        .expect("组合结果里应当有那条注意力类方程");
    let text = attention["text"].as_str().unwrap();
    assert!(text.contains("softmax"), "方程是从 IR 渲染的，算子名来自图上声明的 attrs：{text}");
    assert!(text.contains("matmul"), "{text}");
}
