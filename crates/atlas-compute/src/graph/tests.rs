use super::*;
use crate::contract::{ComputationOutput, ComputationProvenance};
use crate::SCHEMA_COMPUTATION;
use atlas_core::Scope;
use serde_json::{json, Map, Value};

fn input(id: &str, unit: Unit, value: f64) -> ComputationInput {
    ComputationInput {
        id: id.to_string(),
        role: "artifact".to_string(),
        object: None,
        uri: None,
        format: None,
        fingerprint: None,
        unit: Some(unit),
        value: Some(Value::from(value)),
        tensor: None,
        uncertainty: None,
        meta: Map::new(),
    }
}

fn node(id: &str, op: &str, args: Vec<NodeArg>, unit: Unit, port: &str) -> ComputationNode {
    ComputationNode {
        id: id.to_string(),
        op: op.to_string(),
        level: if op.to_string().starts_with("atlas.") {
            crate::identity::Level::L2
        } else {
            crate::identity::Level::L1
        },
        operand_identity: None,
        args,
        params: Map::new(),
        outputs: vec![NodePort::new(port.to_string(), unit)],
        meta: Map::new(),
    }
}

fn arg(port: &str, input: &str) -> NodeArg {
    NodeArg {
        port: port.to_string(),
        input: Some(input.to_string()),
        node: None,
        object: None,
        output: String::new(),
        meta: Map::new(),
    }
}

fn edge(port: &str, node: &str, output: &str) -> NodeArg {
    NodeArg {
        port: port.to_string(),
        input: None,
        node: Some(node.to_string()),
        object: None,
        output: output.to_string(),
        meta: Map::new(),
    }
}

fn output(id: &str, node: &str, port: &str, unit: Unit) -> ComputationOutput {
    ComputationOutput {
        id: id.to_string(),
        node: node.to_string(),
        port: port.to_string(),
        quantity: "q".to_string(),
        pathway: Some(String::new()),
        scope: Some(Scope::NotApplicable),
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

fn computation(nodes: Vec<ComputationNode>, outputs: Vec<ComputationOutput>) -> Computation {
    Computation {
        schema: SCHEMA_COMPUTATION.to_string(),
        id: "g".to_string(),
        inputs: vec![input("a", Unit::Count, 1.0), input("b", Unit::Count, 2.0)],
        objects: Vec::new(),
        nodes,
        outputs,
        provenance: ComputationProvenance::default(),
        meta: Map::new(),
    local_formulas: Vec::new(),
    }
            }

#[test]
fn overlap_requires_equal_operand_units() {
    let mut graph = computation(
        vec![
            node("n0", "atlas.add", vec![arg("x", "a")], Unit::Count, "y"),
            node(
                "n1",
                "atlas.add",
                vec![arg("x", "b")],
                Unit::from_name("byte"),
                "y",
            ),
            node(
                "overlap",
                "atlas.overlap_count",
                vec![edge("left", "n0", "y"), edge("right", "n1", "y")],
                Unit::Count,
                "count",
            ),
        ],
        vec![output("o0", "overlap", "count", Unit::Count)],
    );
    graph.inputs[1].unit = Some(Unit::from_name("byte"));
    let violations = graph.graph_violations();
    assert!(violations
        .iter()
        .any(|item| item.rule == RULE_UNIT && item.message.contains("不一致")));
}

#[test]
fn length_output_must_be_a_count() {
    let graph = computation(
        vec![node(
            "n0",
            "atlas.length",
            vec![arg("items", "a")],
            Unit::from_name("byte"),
            "count",
        )],
        vec![output("o0", "n0", "count", Unit::from_name("byte"))],
    );
    let violations = graph.graph_violations();
    assert!(violations
        .iter()
        .any(|item| item.rule == RULE_UNIT && item.message.contains("必须是 count")));
}

#[test]
fn dangling_value_is_an_orphan() {
    let graph = computation(
        vec![
            node("n0", "atlas.add", vec![arg("x", "a")], Unit::Count, "y"),
            node("n1", "atlas.add", vec![arg("x", "b")], Unit::Count, "y"),
        ],
        vec![output("o0", "n1", "y", Unit::Count)],
    );
    let violations = graph.graph_violations();
    assert!(violations
        .iter()
        .any(|item| item.rule == RULE_ORPHAN && item.message.contains("`n0`")));
    assert!(!violations.iter().any(|item| item.message.contains("`n1`")));
}

#[test]
fn consumed_value_is_not_an_orphan() {
    let graph = computation(
        vec![
            node("n0", "atlas.add", vec![arg("x", "a")], Unit::Count, "y"),
            node(
                "n1",
                "atlas.add",
                vec![edge("x", "n0", "y")],
                Unit::Count,
                "y",
            ),
        ],
        vec![output("o0", "n1", "y", Unit::Count)],
    );
    assert!(graph.graph_violations().is_empty());
}

#[test]
fn action_ops_are_not_arithmetic() {
    // 动作由声明里的 @effect 决定，不由名字里的动词决定。
    let mut graph = computation(
        vec![node(
            "n0",
            "train.lora",
            vec![arg("x", "a")],
            Unit::Count,
            "y",
        )],
        vec![output("o0", "n0", "y", Unit::Count)],
    );
    graph.meta.insert(
        "formula_sources".to_string(),
        json!([
            "declare train_lora<u>(x: u) -> u @op=\"train.lora\" @level=L1 @effect=action"
        ]),
    );
    assert!(graph
        .graph_violations()
        .iter()
        .any(|item| item.rule == RULE_NO_ACTION));

    // 未声明的 op 不再按名字猜动作：它落在 graph.op_declared（缺定义），
    // 而不是被误判成训练动作。
    let evaluation = computation(
        vec![node(
            "n0",
            "training_run.ce",
            vec![arg("x", "a")],
            Unit::Count,
            "y",
        )],
        vec![output("o0", "n0", "y", Unit::Count)],
    );
    let violations = evaluation.graph_violations();
    assert!(!violations
        .iter()
        .any(|item| item.rule == RULE_NO_ACTION));
    // 执行路径不因未声明而判死；产物闸的完整性检查单独报。
    assert!(violations
        .iter()
        .all(|item| item.rule != RULE_OP_DECLARED));
    assert!(evaluation
        .op_declaration_violations()
        .iter()
        .any(|item| item.rule == RULE_OP_DECLARED));
}

#[test]
fn edge_units_must_match_the_port() {
    let mut graph = computation(
        vec![
            node("n0", "atlas.add", vec![arg("x", "a")], Unit::Count, "y"),
            node(
                "n1",
                "atlas.add",
                vec![edge("x", "n0", "y")],
                Unit::Ratio,
                "y",
            ),
        ],
        vec![output("o0", "n1", "y", Unit::Ratio)],
    );
    // n0 的输出单位与 n1 的端口单位不一致 ⇒ 边单位违规。
    assert!(graph
        .graph_violations()
        .iter()
        .any(|item| item.rule == RULE_UNIT));
    graph.nodes[1].outputs[0].identity.unit = Unit::Count;
    graph.outputs[0].unit = Some(Unit::Count);
    assert!(graph
        .graph_violations()
        .iter()
        .all(|item| item.rule != RULE_UNIT));
}

#[test]
fn core_op_vocabulary_has_no_action_semantics() {
    // 算子名单住在 IR 声明里：遍历声明表，逐个确认核心算子不带动作语义。
    // 读数 / 动作由 `@effect` 决定；公式背书的算子缺省 read，仅声明的内核算子必须写明。
    for decl in atlas_formula::library().ops() {
        let op = decl.op.as_str();
        assert!(
            !decl.is_action(),
            "内建算子 `{op}` 带动作语义；核心只做求值"
        );
        if decl.is_declare_only() {
            assert!(
                decl.effect.is_some(),
                "内核算子 `{op}` 的声明缺少 @effect=read|action"
            );
        }
        let _ = is_pure_arithmetic(op, atlas_formula::library());
    }
}

fn model_object(id: &str, tokenizer: &str) -> crate::identity::ComputationObject {
    use crate::identity::{ComputationObject, ObjectKind};
    let mut identity = Map::new();
    identity.insert("tokenizer".to_string(), Value::from(tokenizer));
    ComputationObject {
        id: id.to_string(),
        kind: ObjectKind::Model,
        identity,
        provenance: crate::identity::ObjectProvenance::default(),
        visibility: crate::identity::Visibility::Grey,
        meta: Map::new(),
    }
}

fn token_graph(second_tokenizer: &str, sum_unit: Unit, sum_op: &str) -> Computation {
    let token = Unit::from_name("nat/token");
    let mut ce_a = node("ce_a", "model.ce", vec![], token.clone(), "ce");
    ce_a.outputs[0]
        .identity
        .model
        .get_or_insert_with(|| "ia".to_string());
    let mut ce_b = node("ce_b", "model.ce", vec![], token.clone(), "ce");
    ce_b.outputs[0]
        .identity
        .model
        .get_or_insert_with(|| "ib".to_string());
    let sum = node(
        "sum",
        sum_op,
        vec![edge("x", "ce_a", "ce"), edge("y", "ce_b", "ce")],
        sum_unit.clone(),
        "y",
    );
    let mut graph = computation(
        vec![ce_a, ce_b, sum],
        vec![output("o0", "sum", "y", sum_unit)],
    );
    graph.inputs = vec![
        ComputationInput {
            id: "ia".to_string(),
            role: "model".to_string(),
            object: Some("oa".to_string()),
            uri: None,
            format: None,
            fingerprint: None,
            unit: None,
            value: None,
            tensor: None,
            uncertainty: None,
            meta: Map::new(),
        },
        ComputationInput {
            id: "ib".to_string(),
            role: "model".to_string(),
            object: Some("ob".to_string()),
            uri: None,
            format: None,
            fingerprint: None,
            unit: None,
            value: None,
            tensor: None,
            uncertainty: None,
            meta: Map::new(),
        },
    ];
    graph.objects = vec![
        model_object("oa", "gpt2"),
        model_object("ob", second_tokenizer),
    ];
    graph
            }

#[test]
fn different_tokenizers_are_not_comparable_without_normalization() {
    let token = Unit::from_name("nat/token");
    let conflict = token_graph("qwen", token.clone(), "atlas.add");
    assert!(conflict
        .graph_violations()
        .iter()
        .any(|item| item.rule == RULE_COMPARABILITY));

    // 同一 tokenizer：可以合并。
    let same = token_graph("gpt2", token.clone(), "atlas.add");
    assert!(!same
        .graph_violations()
        .iter()
        .any(|item| item.rule == RULE_COMPARABILITY));

    // 输出换成与 token 无关的单位：该节点就是归一化节点。
    let normalized = token_graph(
        "qwen",
        Unit::from_name("nat/char"),
        "atlas.normalize.per_char",
    );
    assert!(!normalized
        .graph_violations()
        .iter()
        .any(|item| item.rule == RULE_COMPARABILITY));
}
/// `graph.arg_ports`：元数 ≥ 2 的算子必须把操作数命名成声明的形参名。
///
/// 一元 op 保留开放角色名（`contract.rs` 对 `port` 的定义），因为一元没有顺序歧义；
/// 二元及以上才存在「名字写对、顺序写反 ⇒ 静默算成另一个量」这一类错误。
#[test]
fn unknown_arg_port_is_rejected_for_multi_operand_op() {
    let graph = computation(
        vec![node(
            "n0",
            "atlas.slice_diff",
            vec![arg("banana", "a"), arg("cherry", "b")],
            Unit::Count,
            "v",
        )],
        vec![output("o0", "n0", "v", Unit::Count)],
    );
    let violations = graph.graph_violations();
    assert!(
        violations
            .iter()
            .any(|item| item.rule == RULE_ARG_PORTS && item.message.contains("banana")),
        "二元 op 的不存在端口名必须被拒（曾经静默按位置绑定）：{violations:?}"
    );
    assert!(
        violations
            .iter()
            .any(|item| item.rule == RULE_ARG_PORTS && !item.unlock.is_empty()),
        "必须给出解锁条件"
    );
}

#[test]
fn free_role_labels_stay_valid_for_unary_ops() {
    // 既有文档与 migrate.rs 用 `corpus` 这类角色名；一元没有顺序歧义，不能被新规则判死。
    let graph = computation(
        vec![node("n0", "atlas.length", vec![arg("items", "a")], Unit::Count, "v")],
        vec![output("o0", "n0", "v", Unit::Count)],
    );
    assert!(
        !graph
            .graph_violations()
            .iter()
            .any(|item| item.rule == RULE_ARG_PORTS),
        "一元 op 的自由角色名是文档允许的写法"
    );
}

#[test]
fn duplicate_arg_ports_are_rejected() {
    let graph = computation(
        vec![node(
            "n0",
            "atlas.ratio",
            vec![arg("x", "a"), arg("x", "b")],
            Unit::from_name("ratio"),
            "v",
        )],
        vec![output("o0", "n0", "v", Unit::from_name("ratio"))],
    );
    assert!(
        graph
            .graph_violations()
            .iter()
            .any(|item| item.rule == RULE_ARG_PORTS && item.message.contains("两个操作数")),
        "一个形参不能接两个实参"
    );
}

#[test]
fn partial_operands_must_fill_the_declared_prefix() {
    // 只给第 1 个实参时必须占住形参 `x`（其余形参按名从 node.params 补）。
    let good = computation(
        vec![node("n0", "atlas.ratio", vec![arg("x", "a")], Unit::from_name("ratio"), "v")],
        vec![output("o0", "n0", "v", Unit::from_name("ratio"))],
    );
    assert!(
        !good
            .graph_violations()
            .iter()
            .any(|item| item.rule == RULE_ARG_PORTS),
        "按声明顺序给前缀是合法形状"
    );
    let bad = computation(
        vec![node("n0", "atlas.ratio", vec![arg("y", "a")], Unit::from_name("ratio"), "v")],
        vec![output("o0", "n0", "v", Unit::from_name("ratio"))],
    );
    assert!(
        bad.graph_violations()
            .iter()
            .any(|item| item.rule == RULE_ARG_PORTS && item.message.contains("前缀")),
        "只给一个实参却命名成第 2 个形参：位置绑定会把它接到 x，必须拒"
    );
}

#[test]
fn full_permutation_of_named_operands_is_accepted() {
    // 端口名排满整条签名时允许任意书写顺序：绑定按名归位（顺序不再决定语义）。
    let graph = computation(
        vec![node(
            "n0",
            "atlas.ratio",
            vec![arg("y", "a"), arg("x", "b")],
            Unit::from_name("ratio"),
            "v",
        )],
        vec![output("o0", "n0", "v", Unit::from_name("ratio"))],
    );
    assert!(
        !graph
            .graph_violations()
            .iter()
            .any(|item| item.rule == RULE_ARG_PORTS),
        "按名排满的书写顺序不是错误；求值会按名归位"
    );
}
