use super::*;
use crate::contract::{
    Computation, ComputationInput, ComputationNode, ComputationOutput, ComputationProvenance,
    ComputeStatus, NodeArg, NodePort,
};
use atlas_core::Scope;
use serde_json::json;

fn corpus_input(id: &str, uri: &str) -> ComputationInput {
    ComputationInput {
        id: id.to_string(),
        role: "corpus".to_string(),
        object: None,
        uri: Some(uri.to_string()),
        format: Some("text_utf8".to_string()),
        fingerprint: None,
        unit: None,
        value: None,
        tensor: None,
        uncertainty: None,
        meta: Map::new(),
    }
}

fn inline_input(id: &str, value: Value, unit: Unit) -> ComputationInput {
    ComputationInput {
        id: id.to_string(),
        role: "artifact".to_string(),
        object: None,
        uri: None,
        format: None,
        fingerprint: None,
        unit: Some(unit),
        value: Some(value),
        tensor: None,
        uncertainty: None,
        meta: Map::new(),
    }
}

fn node(
    id: &str,
    op: &str,
    args: Vec<NodeArg>,
    params: Map<String, Value>,
    unit: Unit,
    port: &str,
) -> ComputationNode {
    ComputationNode {
        id: id.to_string(),
        op: op.to_string(),
        level: if op.starts_with("atlas.object.") {
            crate::identity::Level::L1
        } else if op.starts_with("atlas.") {
            crate::identity::Level::L2
        } else {
            crate::identity::Level::L1
        },
        operand_identity: None,
        args,
        params,
        outputs: vec![NodePort::new(port.to_string(), unit)],
        meta: Map::new(),
    }
}

fn arg_input(port: &str, id: &str) -> NodeArg {
    NodeArg {
        port: port.to_string(),
        input: Some(id.to_string()),
        node: None,
        object: None,
        output: String::new(),
        meta: Map::new(),
    }
}

fn arg_object(port: &str, id: &str) -> NodeArg {
    NodeArg {
        port: port.to_string(),
        input: None,
        node: None,
        object: Some(id.to_string()),
        output: String::new(),
        meta: Map::new(),
    }
}

fn arg_node(port: &str, id: &str, output: &str) -> NodeArg {
    NodeArg {
        port: port.to_string(),
        input: None,
        node: Some(id.to_string()),
        object: None,
        output: output.to_string(),
        meta: Map::new(),
    }
}

fn output(id: &str, node: &str, port: &str, quantity: &str, unit: Unit) -> ComputationOutput {
    ComputationOutput {
        id: id.to_string(),
        node: node.to_string(),
        port: port.to_string(),
        quantity: quantity.to_string(),
        pathway: Some("file".to_string()),
        scope: Some(Scope::Train),
        unit: Some(unit),
        estimator: Some("test".to_string()),
        model: None,
        corpus: None,
        condition: None,
        variable: None,
        task: None,
        frame: None,
        require_reference: false,
        reference: None,
        uncertainty: None,

        meta: Map::new(),
    }
}

fn temp_corpus(tag: &str, content: &[u8]) -> String {
    let path = std::env::temp_dir().join(format!("atlas-compute-{tag}-{}.txt", std::process::id()));
    std::fs::write(&path, content).unwrap();
    path.to_string_lossy().to_string()
}

#[test]
fn counts_lines_and_combines_with_inline_values() {
    let uri = temp_corpus("lines", b"alpha\nbeta\ngamma\n");
    let mut params = Map::new();
    params.insert("value".to_string(), json!(3));
    let computation = Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "lines".to_string(),
        inputs: vec![corpus_input("c0", &uri)],
        objects: Vec::new(),
        nodes: vec![
            node(
                "n0",
                "corpus.line_count",
                vec![arg_input("corpus", "c0")],
                Map::new(),
                Unit::Count,
                "count",
            ),
            node("n1", "atlas.const", vec![], params, Unit::Count, "value"),
            node(
                "n2",
                "atlas.ratio",
                vec![arg_node("x", "n0", "count"), arg_node("y", "n1", "value")],
                Map::new(),
                Unit::Ratio,
                "ratio",
            ),
        ],
        outputs: vec![
            output("o0", "n0", "count", "corpus.line_count", Unit::Count),
            output("o1", "n2", "ratio", "corpus.lines_per_block", Unit::Ratio),
        ],
        provenance: ComputationProvenance::default(),
        meta: Map::new(), local_formulas: Vec::new(),
    };
    let result = evaluate(&computation).unwrap();
    assert_eq!(result.status, ComputeStatus::Ok, "{:?}", result.outputs);
    assert_eq!(result.outputs[0].value, Some(json!(3)));
    // 3 / 3 = 1.0：真实语料行数除以常量 3
    assert_eq!(result.outputs[1].value, Some(json!(1.0)));
    assert!(result.violations_against(&computation).is_empty());
    assert_eq!(result.provenance.nodes_evaluated, 3);
    assert!(result.provenance.needs_backend.is_empty());
}

#[test]
fn add_and_sub_are_elementwise_and_keep_units() {
    let mut computation = Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "arith".to_string(),
        inputs: vec![
            inline_input("a", json!([1.0, 2.0, 3.0]), Unit::Count),
            inline_input("b", json!([0.5, 1.0, 1.5]), Unit::Count),
        ],
        objects: Vec::new(),
        nodes: vec![],
        outputs: vec![],
        provenance: ComputationProvenance::default(),
        meta: Map::new(), local_formulas: Vec::new(),
    };
    computation.nodes = vec![
        node(
            "sum",
            "atlas.add",
            vec![arg_input("x", "a"), arg_input("y", "b")],
            Map::new(),
            Unit::Count,
            "y",
        ),
        node(
            "diff",
            "atlas.sub",
            vec![arg_node("x", "sum", "y"), arg_input("y", "b")],
            Map::new(),
            Unit::Count,
            "y",
        ),
    ];
    computation.outputs = vec![
        output("o0", "sum", "y", "sum", Unit::Count),
        output("o1", "diff", "y", "diff", Unit::Count),
    ];
    let result = evaluate(&computation).unwrap();
    assert_eq!(result.outputs[0].value, Some(json!([1.5, 3.0, 4.5])));
    assert_eq!(result.outputs[1].value, Some(json!([1.0, 2.0, 3.0])));
}

#[test]
fn unknown_op_is_packaged_as_needs_backend() {
    let computation = Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "unknown".to_string(),
        inputs: vec![corpus_input("c0", "/tmp/whatever.txt")],
        objects: Vec::new(),
        nodes: vec![node(
            "n0",
            "model.attention_entropy",
            vec![arg_input("model", "c0")],
            Map::new(),
            Unit::Nat,
            "entropy",
        )],
        outputs: vec![output(
            "o0",
            "n0",
            "entropy",
            "model.attention_entropy",
            Unit::Nat,
        )],
        provenance: ComputationProvenance::default(),
        meta: Map::new(), local_formulas: Vec::new(),
    };
    let result = evaluate(&computation).unwrap();
    assert_eq!(result.status, ComputeStatus::NeedsBackend);
    assert_eq!(result.outputs[0].status, BackendStatus::NeedsBackend);
    assert_eq!(result.provenance.needs_backend.len(), 1);
    assert_eq!(
        result.provenance.needs_backend[0].op,
        "model.attention_entropy"
    );
    assert_eq!(result.provenance.needs_backend[0].ports, vec!["entropy"]);
}

#[test]
fn downstream_of_unknown_op_is_missing_not_ok() {
    let computation = Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "downstream".to_string(),
        inputs: vec![],
        objects: Vec::new(),
        nodes: vec![
            node(
                "n0",
                "model.attention_entropy",
                vec![],
                Map::new(),
                Unit::Nat,
                "entropy",
            ),
            node(
                "n1",
                "atlas.add",
                vec![arg_node("x", "n0", "entropy")],
                Map::new(),
                Unit::Nat,
                "sum",
            ),
        ],
        outputs: vec![output(
            "o0",
            "n1",
            "sum",
            "model.attention_entropy",
            Unit::Nat,
        )],
        provenance: ComputationProvenance::default(),
        meta: Map::new(), local_formulas: Vec::new(),
    };
    let result = evaluate(&computation).unwrap();
    // 上游需要后端 ⇒ 下游同样需要后端，不能自己补一个值。
    assert_eq!(result.status, ComputeStatus::NeedsBackend);
    assert_eq!(result.provenance.nodes_evaluated, 0);
    let reason = result.outputs[0].reason.as_deref().unwrap_or("");
    assert!(reason.contains("依赖节点 `n0`"), "实际原因：{reason}");
}

#[test]
fn division_by_zero_is_an_error_not_a_value() {
    let computation = Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "div0".to_string(),
        inputs: vec![
            inline_input("a", json!(2.0), Unit::Count),
            inline_input("b", json!(0.0), Unit::Count),
        ],
        objects: Vec::new(),
        nodes: vec![node(
            "n0",
            "atlas.ratio",
            vec![arg_input("x", "a"), arg_input("y", "b")],
            Map::new(),
            Unit::Ratio,
            "ratio",
        )],
        outputs: vec![output("o0", "n0", "ratio", "ratio", Unit::Ratio)],
        provenance: ComputationProvenance::default(),
        meta: Map::new(), local_formulas: Vec::new(),
    };
    let result = evaluate(&computation).unwrap();
    assert_eq!(result.status, ComputeStatus::Error);
    assert!(result.outputs[0].value.is_none());
    assert!(result.outputs[0]
        .reason
        .as_deref()
        .unwrap()
        .contains("分母为 0"));
}

#[test]
fn partial_when_one_output_is_ok_and_another_needs_backend() {
    let uri = temp_corpus("partial", b"one\ntwo");
    let computation = Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "partial".to_string(),
        inputs: vec![corpus_input("c0", &uri)],
        objects: Vec::new(),
        nodes: vec![
            node(
                "n0",
                "corpus.line_count",
                vec![arg_input("corpus", "c0")],
                Map::new(),
                Unit::Count,
                "count",
            ),
            node(
                "n1",
                "model.hidden_norm",
                vec![],
                Map::new(),
                Unit::Norm,
                "norm",
            ),
        ],
        outputs: vec![
            output("o0", "n0", "count", "corpus.line_count", Unit::Count),
            output("o1", "n1", "norm", "model.hidden_norm", Unit::Norm),
        ],
        provenance: ComputationProvenance::default(),
        meta: Map::new(), local_formulas: Vec::new(),
    };
    let result = evaluate(&computation).unwrap();
    assert_eq!(result.status, ComputeStatus::Partial);
    assert_eq!(result.outputs[0].value, Some(json!(2)));
    assert_eq!(result.outputs[1].status, BackendStatus::NeedsBackend);
    assert_eq!(result.provenance.nodes_evaluated, 1);
}

#[test]
fn invalid_computation_is_refused() {
    let mut broken = Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "broken".to_string(),
        inputs: vec![],
        objects: Vec::new(),
        nodes: vec![],
        outputs: vec![],
        provenance: ComputationProvenance::default(),
        meta: Map::new(), local_formulas: Vec::new(),
    };
    broken.id.clear();
    assert!(evaluate(&broken).is_err());
    // 算子登记不再是 Rust 数组：全部经 IR 声明读出（设计 §2.2）。
    let library = atlas_formula::library();
    assert!(library.ops().count() > 0, "算子声明表不能为空");
    // `atlas.add` 现在是**带 @fold 的真公式**（二元公式 + 折叠声明），
    // 不再是一张 declare-only 的结构表：它的身份（same_quantity）必须仍从声明读出。
    assert!(
        library.op_decl("atlas.add").is_some(),
        "atlas.add 必须由 IR 声明登记，而不是 Rust 里的算子名分支"
    );
    assert!(
        !crate::op_meta::is_primitive("atlas.add", library),
        "atlas.add 已有公式体，不该再被当作 declare-only 结构算子"
    );
    assert!(
        crate::op_meta::same_quantity("atlas.add", library),
        "加法两侧必须同量：这条身份要能从 IR 声明读出来"
    );
    assert!(
        crate::op_meta::is_primitive("corpus.line_count", library),
        "corpus.line_count 这类结构原语应作为 declare-only 声明被读出"
    );
}

fn object(
    id: &str,
    kind: crate::identity::ObjectKind,
    visibility: crate::identity::Visibility,
    identity: Value,
) -> crate::identity::ComputationObject {
    crate::identity::ComputationObject {
        id: id.to_string(),
        kind,
        identity: identity.as_object().cloned().unwrap_or_default(),
        provenance: crate::identity::ObjectProvenance::default(),
        visibility,
        meta: Map::new(),
    }
}

fn structural_computation(objects: Vec<crate::identity::ComputationObject>) -> Computation {
    let mut facet_params = Map::new();
    facet_params.insert("facet".to_string(), json!("modules"));
    let mut count_params = Map::new();
    count_params.insert("facet".to_string(), json!("n_params"));
    Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "structure".to_string(),
        inputs: Vec::new(),
        objects,
        nodes: vec![
            node(
                "n0",
                "atlas.object.facet",
                vec![arg_object("model", "m")],
                facet_params,
                Unit::from_name("module"),
                "modules",
            ),
            node(
                "n1",
                "atlas.length",
                vec![arg_node("items", "n0", "modules")],
                Map::new(),
                Unit::Count,
                "count",
            ),
            node(
                "n2",
                "atlas.object.facet",
                vec![arg_object("model", "m")],
                count_params,
                Unit::Count,
                "n_params",
            ),
        ],
        outputs: vec![
            output("o0", "n1", "count", "model.modules", Unit::Count),
            output("o1", "n2", "n_params", "model.n_params", Unit::Count),
        ],
        provenance: ComputationProvenance::default(),
        meta: Map::new(), local_formulas: Vec::new(),
    }
            }

#[test]
fn only_a_model_declaration_is_enough_for_structural_queries() {
    let model = object(
        "m",
        crate::identity::ObjectKind::Model,
        crate::identity::Visibility::White,
        json!({"modules": ["a", "b", "c"], "n_params": {"value": 12, "unit": "count"}}),
    );
    let result = evaluate(&structural_computation(vec![model])).unwrap();
    assert_eq!(result.status, ComputeStatus::Ok, "{:?}", result.outputs);
    assert_eq!(result.outputs[0].value, Some(json!(3)));
    assert_eq!(result.outputs[1].value, Some(json!(12)));
    assert!(result.provenance.needs_backend.is_empty());
}

#[test]
fn black_objects_refuse_structural_queries() {
    let model = object(
        "m",
        crate::identity::ObjectKind::Model,
        crate::identity::Visibility::Black,
        json!({"modules": ["a"]}),
    );
    let result = evaluate(&structural_computation(vec![model])).unwrap();
    assert_eq!(result.status, ComputeStatus::NeedsBackend);
    assert!(result
        .provenance
        .needs_backend
        .iter()
        .any(|item| item.op == "atlas.object.facet"));
    // 依赖待执行节点的下游也必须在待执行集合里，分片才不会漏节点。
    assert!(result
        .provenance
        .needs_backend
        .iter()
        .any(|item| item.node == "n1"));
    assert!(result.outputs.iter().all(|item| item.value.is_none()));
}

#[test]
fn undeclared_visibility_is_missing_not_allowed() {
    let model = object(
        "m",
        crate::identity::ObjectKind::Model,
        crate::identity::Visibility::Unknown,
        json!({"modules": ["a"]}),
    );
    let result = evaluate(&structural_computation(vec![model])).unwrap();
    assert_eq!(result.status, ComputeStatus::Missing);
    assert!(result.outputs.iter().all(|item| item.value.is_none()));
}

#[test]
fn missing_facets_are_missing_not_zero() {
    let model = object(
        "m",
        crate::identity::ObjectKind::Model,
        crate::identity::Visibility::White,
        json!({"n_params": 5}),
    );
    let result = evaluate(&structural_computation(vec![model])).unwrap();
    // 缺 modules 的支路如实 missing；有 n_params 的另一条支路仍然可答。
    assert_eq!(result.status, ComputeStatus::Partial);
    assert_eq!(result.outputs[0].status, BackendStatus::Missing);
    assert_eq!(result.outputs[1].value, Some(json!(5)));
    assert!(result.outputs[0]
        .reason
        .as_deref()
        .unwrap_or_default()
        .contains("没有声明 facet"));
}

#[test]
fn facet_units_are_types_not_hints() {
    let model = object(
        "m",
        crate::identity::ObjectKind::Model,
        crate::identity::Visibility::Grey,
        json!({"n_params": {"value": 12, "unit": "byte"}}),
    );
    let result = evaluate(&structural_computation(vec![model])).unwrap();
    assert_eq!(result.status, ComputeStatus::Error);
    assert!(result.outputs.iter().any(|item| item
        .reason
        .as_deref()
        .unwrap_or_default()
        .contains("单位")));
}

#[test]
fn has_reports_declared_presence_only() {
    let model = object(
        "m",
        crate::identity::ObjectKind::Model,
        crate::identity::Visibility::White,
        json!({"modules": []}),
    );
    let mut params = Map::new();
    params.insert("facet".to_string(), json!("modules"));
    let computation = Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "has".to_string(),
        inputs: Vec::new(),
        objects: vec![model],
        nodes: vec![node(
            "n0",
            "atlas.object.has",
            vec![arg_object("model", "m")],
            params,
            Unit::Boolean,
            "present",
        )],
        outputs: vec![output(
            "o0",
            "n0",
            "present",
            "model.has_modules",
            Unit::Boolean,
        )],
        provenance: ComputationProvenance::default(),
        meta: Map::new(), local_formulas: Vec::new(),
    };
    let result = evaluate(&computation).unwrap();
    assert_eq!(result.status, ComputeStatus::Ok);
    assert_eq!(result.outputs[0].value, Some(json!(true)));
}

#[test]
fn declared_reach_is_a_composable_share() {
    let model = object(
        "m",
        crate::identity::ObjectKind::Model,
        crate::identity::Visibility::White,
        json!({"modules": ["a", "b", "c"]}),
    );
    let variable = object(
        "a",
        crate::identity::ObjectKind::Variable,
        crate::identity::Visibility::White,
        json!({"targets": ["b", "c", "d", "c"]}),
    );
    let mut model_params = Map::new();
    model_params.insert("facet".to_string(), json!("modules"));
    let mut target_params = Map::new();
    target_params.insert("facet".to_string(), json!("targets"));
    let computation = Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "reach".to_string(),
        inputs: Vec::new(),
        objects: vec![model, variable],
        nodes: vec![
            node(
                "m0",
                "atlas.object.facet",
                vec![arg_object("model", "m")],
                model_params,
                Unit::from_name("module"),
                "modules",
            ),
            node(
                "a0",
                "atlas.object.facet",
                vec![arg_object("variable", "a")],
                target_params,
                Unit::from_name("module"),
                "targets",
            ),
            node(
                "overlap",
                "atlas.overlap_count",
                vec![
                    arg_node("left", "m0", "modules"),
                    arg_node("right", "a0", "targets"),
                ],
                Map::new(),
                Unit::Count,
                "count",
            ),
            node(
                "targets",
                "atlas.length",
                vec![arg_node("items", "a0", "targets")],
                Map::new(),
                Unit::Count,
                "count",
            ),
            node(
                "share",
                "atlas.ratio",
                vec![
                    arg_node("x", "overlap", "count"),
                    arg_node("y", "targets", "count"),
                ],
                Map::new(),
                Unit::Ratio,
                "ratio",
            ),
        ],
        outputs: vec![output(
            "o0",
            "share",
            "ratio",
            "variable.declared_reach",
            Unit::Ratio,
        )],
        provenance: ComputationProvenance::default(),
        meta: Map::new(), local_formulas: Vec::new(),
    };
    let result = evaluate(&computation).unwrap();
    assert_eq!(result.status, ComputeStatus::Ok, "{:?}", result.outputs);
    assert_eq!(result.outputs[0].value, Some(json!(0.5)));
}

#[test]
fn input_object_puts_objects_inside_the_binding_surface() {
    let model = object(
        "m",
        crate::identity::ObjectKind::Model,
        crate::identity::Visibility::White,
        json!({"modules": ["a", "b"]}),
    );
    let mut input = inline_input("bound_model", Value::Null, Unit::Count);
    input.value = None;
    input.unit = None;
    input.object = Some("m".to_string());
    let mut params = Map::new();
    params.insert("facet".to_string(), json!("modules"));
    let computation = Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "bound".to_string(),
        inputs: vec![input],
        objects: vec![model],
        nodes: vec![node(
            "n0",
            "atlas.object.facet",
            vec![arg_input("model", "bound_model")],
            params,
            Unit::from_name("module"),
            "modules",
        )],
        outputs: vec![output(
            "o0",
            "n0",
            "modules",
            "model.modules",
            Unit::from_name("module"),
        )],
        provenance: ComputationProvenance::default(),
        meta: Map::new(), local_formulas: Vec::new(),
    };
    assert!(
        computation.violations().is_empty(),
        "{:?}",
        computation.violations()
    );
    let result = evaluate(&computation).unwrap();
    assert_eq!(result.status, ComputeStatus::Ok, "{:?}", result.outputs);
    assert_eq!(result.outputs[0].value, Some(json!(["a", "b"])));
}

#[test]
fn corpus_text_facts_are_streamed_not_guessed() {
    let uri = temp_corpus("chars", "你好\nab\n你好\n".as_bytes());
    let computation = Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "text".to_string(),
        inputs: vec![corpus_input("c0", &uri)],
        objects: Vec::new(),
        nodes: vec![
            node(
                "chars",
                "corpus.utf8_chars",
                vec![arg_input("corpus", "c0")],
                Map::new(),
                Unit::Count,
                "chars",
            ),
            node(
                "distinct",
                "corpus.distinct_lines",
                vec![arg_input("corpus", "c0")],
                Map::new(),
                Unit::Count,
                "lines",
            ),
        ],
        outputs: vec![
            output("o0", "chars", "chars", "corpus.utf8_chars", Unit::Count),
            output(
                "o1",
                "distinct",
                "lines",
                "corpus.distinct_lines",
                Unit::Count,
            ),
        ],
        provenance: ComputationProvenance::default(),
        meta: Map::new(), local_formulas: Vec::new(),
    };
    let result = evaluate(&computation).unwrap();
    assert_eq!(result.status, ComputeStatus::Ok, "{:?}", result.outputs);
    assert_eq!(result.outputs[0].value, Some(json!(9)));
    assert_eq!(result.outputs[1].value, Some(json!(2)));
}

#[test]
fn identical_expressions_are_evaluated_once() {
    let model = object(
        "m",
        crate::identity::ObjectKind::Model,
        crate::identity::Visibility::White,
        json!({"modules": ["a", "b"], "n_params": {"value": 2, "unit": "count"}}),
    );
    let mut computation = structural_computation(vec![model]);
    let mut duplicate = computation.nodes[0].clone();
    duplicate.id = "n0b".to_string();
    computation.nodes.push(duplicate);
    computation.outputs.push(output(
        "o2",
        "n0b",
        "modules",
        "model.modules.again",
        Unit::from_name("module"),
    ));
    let evaluation = evaluate_with_values(&computation).unwrap();
    assert_eq!(evaluation.result.status, ComputeStatus::Ok);
    assert_eq!(evaluation.result.provenance.meta["cache_hits"], 1);
    assert_eq!(evaluation.result.outputs[2].value, Some(json!(["a", "b"])));
}

/// R11 张量通道：capture 落进 atlas-store 的载荷，经 `tensor` 引用（store+digest）
/// 能被内建求值器真读并求值——`formula_eval_on_captured_tensor` 闭合。
/// 已知构造：2×2 单位阵的 f32 字节 → effective_rank 恒等式 = 2（等奇异值 ⇒ 秩）。
#[test]
fn tensor_ref_store_payload_is_read_and_evaluated() {
    use atlas_store::Store;

    let root = std::path::Path::new("target")
        .join("atlas-test-tensor-channel-store")
        .display()
        .to_string();
    let store = Store::open(&root).expect("测试 store 必须能建");
    let values: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
    let bytes: Vec<u8> = values.iter().flat_map(|value| value.to_le_bytes()).collect();
    let digest = store.put_bytes(&bytes).expect("放测试载荷");

    let input = ComputationInput {
        id: "m".to_string(),
        role: "artifact".to_string(),
        object: None,
        uri: None,
        format: None,
        fingerprint: None,
        unit: Some(Unit::Scalar),
        value: None,
        tensor: Some(atlas_core::tensor::TensorRef {
            source: root.clone(),
            key: "o0".to_string(),
            // store 寻址用裸 64 位 hex（atlas-store 的对象路径与校验都以裸 hex 为准）。
            digest: digest.0.clone(),
            dtype: "f32".to_string(),
            shape: vec![2, 2],
            frame: "output".to_string(),
            unit: None,
            // 声明 source 是 atlas-store 根（不是容器内部）；按 digest 直接寻址。
            meta: {
                let mut meta = Map::new();
                meta.insert("store_layout".to_string(), json!(true));
                meta
            },
        }),
        uncertainty: None,
        meta: Map::new(),
    };
    let mut params = Map::new();
    params.insert("floor".to_string(), json!(1e-12));
    let computation = Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "captured-tensor-spectral".to_string(),
        inputs: vec![input],
        objects: Vec::new(),
        nodes: vec![node(
            "eff",
            "atlas.effective_rank",
            vec![arg_input("x", "m")],
            params,
            Unit::Count,
            "value",
        )],
        outputs: vec![output("o0", "eff", "value", "captured_effective_rank", Unit::Count)],
        provenance: ComputationProvenance::default(),
        meta: Map::new(),
        local_formulas: Vec::new(),
    };
    let result = evaluate(&computation).expect("捕获张量必须能被真读并求值");
    assert_eq!(result.status, ComputeStatus::Ok, "{:?}", result.outputs);
    let value = result.outputs[0].value.as_ref().and_then(|value| value.as_f64());
    let Some(rank) = value else {
        panic!("effective_rank 应返回数值，得到 {:?}", result.outputs[0]);
    };
    assert!(
        (rank - 2.0).abs() < 1e-12,
        "2×2 等奇异值 ⇒ 有效秩 2，得到 {rank}"
    );
    std::fs::remove_dir_all(&root).ok();
}
