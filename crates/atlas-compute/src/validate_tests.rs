use super::*;
use crate::contract::{
    ComputationInput, ComputationNode, ComputationOutput, ComputationProvenance, ComputationResult,
    EvaluationProvenance, NodeArg, NodePort, OutputResult,
};
use crate::SCHEMA_COMPUTATION_RESULT;
use atlas_backend::BackendStatus;
use atlas_core::{Scope, Unit};
use serde_json::{json, Map};

fn input(id: &str) -> ComputationInput {
    ComputationInput {
        id: id.to_string(),
        role: "corpus".to_string(),
        object: None,
        uri: Some("/tmp/corpus.txt".to_string()),
        format: Some("text_utf8".to_string()),
        fingerprint: None,
        unit: None,
        value: None,
        tensor: None,
        uncertainty: None,
        meta: Map::new(),
    }
}

fn node(id: &str, op: &str, inputs: &[(&str, &str)]) -> ComputationNode {
    ComputationNode {
        id: id.to_string(),
        op: op.to_string(),
        level: if op.to_string().starts_with("atlas.") {
            crate::identity::Level::L2
        } else {
            crate::identity::Level::L1
        },
        operand_identity: None,
        args: inputs
            .iter()
            .map(|(port, input_id)| NodeArg {
                port: port.to_string(),
                input: Some(input_id.to_string()),
                node: None,
                object: None,
                output: String::new(),
                meta: Map::new(),
            })
            .collect(),
        params: Map::new(),
        outputs: vec![NodePort::new("y".to_string(), Unit::Count)],
        meta: Map::new(),
    }
}

fn output(id: &str, node: &str) -> ComputationOutput {
    ComputationOutput {
        id: id.to_string(),
        node: node.to_string(),
        port: String::new(),
        quantity: "corpus.line_count".to_string(),
        pathway: Some("file".to_string()),
        scope: Some(Scope::Train),
        unit: Some(Unit::Count),
        estimator: Some("atlas.internal.corpus.file".to_string()),
        model: None,
        corpus: Some("c0".to_string()),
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

fn computation() -> Computation {
    Computation {
        schema: SCHEMA_COMPUTATION.to_string(),
        id: "c".to_string(),
        inputs: vec![input("c0")],
        objects: Vec::new(),
        nodes: vec![node("n0", "corpus.line_count", &[("corpus", "c0")])],
        outputs: vec![output("o0", "n0")],
        provenance: ComputationProvenance::default(),
        meta: Map::new(),
    local_formulas: Vec::new(),
    }
            }

#[test]
fn a_grounded_dag_passes() {
    assert_eq!(computation().violations(), Vec::<String>::new());
}

#[test]
fn dangling_reference_is_a_violation() {
    let mut broken = computation();
    broken.nodes[0].args[0].input = Some("missing".to_string());
    assert!(broken
        .violations()
        .iter()
        .any(|item| item.contains("不存在") && item.contains("inputs")));
}

#[test]
fn cycles_are_rejected() {
    let mut broken = computation();
    let mut second = node("n1", "atlas.const", &[]);
    second.outputs[0].identity.unit = Unit::Count;
    second.args = vec![NodeArg {
        port: "x".to_string(),
        input: None,
        node: Some("n0".to_string()),
        object: None,
        output: String::new(),
        meta: Map::new(),
    }];
    broken.nodes[0].args = vec![NodeArg {
        port: "x".to_string(),
        input: None,
        node: Some("n1".to_string()),
        object: None,
        output: String::new(),
        meta: Map::new(),
    }];
    broken.nodes.push(second);
    assert!(broken.violations().iter().any(|item| item.contains("成环")));
}

#[test]
fn duplicate_output_id_and_port_are_rejected() {
    let mut broken = computation();
    broken.outputs.push(output("o0", "n0"));
    let violations = broken.violations();
    assert!(violations.iter().any(|item| item.contains("重复")));
    assert!(violations.iter().any(|item| item.contains("同一端口")));
}

#[test]
fn output_unit_must_match_the_port() {
    let mut broken = computation();
    broken.outputs[0].unit = Some(Unit::Ratio);
    assert!(broken
        .violations()
        .iter()
        .any(|item| item.contains("单位") && item.contains("不一致")));
}

#[test]
fn result_status_and_values_are_cross_checked() {
    let result = ComputationResult {
        schema: SCHEMA_COMPUTATION_RESULT.to_string(),
        computation: "c".to_string(),
        status: crate::contract::ComputeStatus::Ok,
        outputs: vec![OutputResult {
            id: "o0".to_string(),
            quantity: "q".to_string(),
            pathway: String::new(),
            scope: Scope::NotApplicable,
            unit: Some(Unit::Count),
            estimator: "e".to_string(),
            model: None,
            corpus: None,
            condition: None,
            variable: None,
            task: None,
            frame: None,
            level: crate::identity::Level::L2,
            reference: None,
            uncertainty: None,
            undetermined: None,
            derivation: Some(crate::contract::Derivation {
                local_formulas_digest: None,
                value: None,
                method: "test:missing-point-value".to_string(),
                inputs: Vec::new(),
                reference: None,
                uncertainty: None,
                provenance: crate::contract::DerivationProvenance {
                    computation: "c".to_string(),
                    node: "n0".to_string(),
                    port: "y".to_string(),
                    evaluator: "test".to_string(),
                },
                claim_boundary: crate::contract::ClaimBoundary {
                    level: crate::identity::Level::L2,
                    statement: "test fixture".to_string(),
                },
            }),
            status: BackendStatus::Ok,
            value: None,
            kind: crate::value::ValueKind::Point,
            values: Vec::new(),
            min: None,
            max: None,
            reason: None,
            meta: Map::new(),
        }],
        provenance: EvaluationProvenance {
            evaluator: "atlas.internal".to_string(),
            ..EvaluationProvenance::default()
        },
        meta: Map::new(),
    };
    let violations = result.violations();
    assert!(violations.iter().any(|item| item.contains("value 缺失")));
}

#[test]
fn result_must_echo_measurement_identity() {
    let computation = computation();
    let result = ComputationResult {
        schema: SCHEMA_COMPUTATION_RESULT.to_string(),
        computation: "c".to_string(),
        status: crate::contract::ComputeStatus::Ok,
        outputs: vec![OutputResult {
            id: "o0".to_string(),
            quantity: "other".to_string(),
            pathway: "file".to_string(),
            scope: Scope::Train,
            unit: Some(Unit::Count),
            estimator: "atlas.internal.corpus.file".to_string(),
            model: None,
            corpus: Some("c0".to_string()),
            condition: None,
            variable: None,
            task: None,
            frame: None,
            level: crate::identity::Level::L2,
            reference: None,
            uncertainty: None,
            undetermined: None,
            derivation: Some(crate::contract::Derivation {
                local_formulas_digest: None,
                value: Some(json!(3)),
                method: "test:identity".to_string(),
                inputs: Vec::new(),
                reference: None,
                uncertainty: None,
                provenance: crate::contract::DerivationProvenance {
                    computation: "c".to_string(),
                    node: "n0".to_string(),
                    port: "y".to_string(),
                    evaluator: "test".to_string(),
                },
                claim_boundary: crate::contract::ClaimBoundary {
                    level: crate::identity::Level::L2,
                    statement: "test fixture".to_string(),
                },
            }),
            status: BackendStatus::Ok,
            value: Some(json!(3)),
            kind: crate::value::ValueKind::Point,
            values: Vec::new(),
            min: None,
            max: None,
            reason: None,
            meta: Map::new(),
        }],
        provenance: EvaluationProvenance {
            evaluator: "atlas.internal".to_string(),
            ..EvaluationProvenance::default()
        },
        meta: Map::new(),
    };
    assert!(result
        .violations_against(&computation)
        .iter()
        .any(|item| item.contains("quantity")));
}

#[test]
fn result_must_echo_declared_task_and_frame_without_fabricating_identity() {
    let mut declared = computation();
    declared.inputs.push(input("task-a"));
    declared.outputs[0].task = Some("task-a".into());
    declared.outputs[0].frame = Some("frame-a".into());
    assert!(
        declared.violations().is_empty(),
        "{:?}",
        declared.violations()
    );

    let mut result: ComputationResult = serde_json::from_value(json!({
        "schema": SCHEMA_COMPUTATION_RESULT,
        "computation": "c",
        "status": "ok",
        "outputs": [{
            "id": "o0", "quantity": "corpus.line_count", "pathway": "file",
            "scope": "train", "unit": "count", "estimator": "atlas.internal.corpus.file",
            "corpus": "c0", "task": "task-a", "frame": "frame-a",
            "level": "l1", "status": "ok", "value": 3,
            "derivation": {
                "value": 3,
                "method": "fixture:identity",
                "inputs": [],
                "reference": null,
                "uncertainty": null,
                "provenance": {"computation": "c", "node": "n0", "port": "count", "evaluator": "test"},
                "claim_boundary": {"level": "l1", "statement": "fixture result"}
            }
        }]
    }))
    .unwrap();
    assert!(result.violations_against(&declared).is_empty());
    let mut empty_reference = result.clone();
    empty_reference.outputs[0].task = Some(" ".into());
    empty_reference.outputs[0].frame = Some(" ".into());
    let standalone = empty_reference.violations();
    for field in ["task", "frame"] {
        assert!(
            standalone.iter().any(|v| v.contains(field)),
            "{field}: {standalone:?}"
        );
    }
    for field in ["task", "frame"] {
        for value in [None, Some("forged".to_string())] {
            let saved = match field {
                "task" => std::mem::replace(&mut result.outputs[0].task, value),
                _ => std::mem::replace(&mut result.outputs[0].frame, value),
            };
            let violations = result.violations_against(&declared);
            assert!(
                violations.iter().any(|v| v.contains(field)),
                "{field}: {violations:?}"
            );
            match field {
                "task" => result.outputs[0].task = saved,
                _ => result.outputs[0].frame = saved,
            }
        }
    }
}

#[test]
fn task_and_frame_are_validated_in_the_output_contract() {
    let mut declared = computation();
    declared.outputs[0].task = Some("nonexistent-task".into());
    declared.outputs[0].frame = Some(" ".into());
    let violations = declared.contract_violations();
    assert!(
        violations.iter().any(|v| v.contains("task")),
        "{violations:?}"
    );
    assert!(
        violations.iter().any(|v| v.contains("frame")),
        "{violations:?}"
    );
}

#[test]
fn output_cannot_conflict_with_port_task_or_frame() {
    let mut declared = computation();
    declared.inputs.push(input("task-a"));
    declared.inputs.push(input("task-b"));
    declared.nodes[0].outputs[0].identity.task = Some("task-a".into());
    declared.nodes[0].outputs[0].identity.frame = Some("frame-a".into());
    declared.outputs[0].task = Some("task-b".into());
    declared.outputs[0].frame = Some("frame-b".into());
    let violations = declared.contract_violations();
    assert!(
        violations.iter().any(|v| v.contains("task")),
        "{violations:?}"
    );
    assert!(
        violations.iter().any(|v| v.contains("frame")),
        "{violations:?}"
    );
}

fn object_arg(port: &str, id: &str) -> NodeArg {
    NodeArg {
        port: port.to_string(),
        input: None,
        node: None,
        object: Some(id.to_string()),
        output: String::new(),
        meta: Map::new(),
    }
}

fn object_computation() -> Computation {
    let mut params = Map::new();
    params.insert("facet".to_string(), json!("modules"));
    let mut value = computation();
    value.objects = vec![crate::identity::ComputationObject {
        id: "m".to_string(),
        kind: crate::identity::ObjectKind::Model,
        identity: json!({"modules": ["a"]})
            .as_object()
            .cloned()
            .unwrap_or_default(),
        provenance: crate::identity::ObjectProvenance::default(),
        visibility: crate::identity::Visibility::White,
        meta: Map::new(),
    }];
    value.nodes = vec![ComputationNode {
        id: "n0".to_string(),
        op: "atlas.object.has".to_string(),
        level: crate::identity::Level::L1,
        operand_identity: None,
        args: vec![object_arg("model", "m")],
        params,
        outputs: vec![NodePort::new("present".to_string(), Unit::Boolean)],
        meta: Map::new(),
    }];
    value.outputs = vec![ComputationOutput {
        id: "o0".to_string(),
        node: "n0".to_string(),
        port: "present".to_string(),
        quantity: "model.has_modules".to_string(),
        pathway: Some("declaration".to_string()),
        scope: Some(Scope::NotApplicable),
        unit: Some(Unit::Boolean),
        estimator: Some("atlas.internal".to_string()),
        model: Some("m".to_string()),
        corpus: None,
        condition: None,
        variable: None,
        task: None,
        frame: None,
        require_reference: false,
        reference: None,
        uncertainty: None,
        meta: Map::new(),
    }];
    value
            }

#[test]
fn object_arguments_ground_to_declared_objects() {
    let value = object_computation();
    assert_eq!(value.violations(), Vec::<String>::new());
}

#[test]
fn dangling_object_reference_is_a_violation() {
    let mut broken = object_computation();
    broken.nodes[0].args[0].object = Some("missing".to_string());
    assert!(broken
        .violations()
        .iter()
        .any(|item| item.contains("objects") && item.contains("不存在")));
}

#[test]
fn multiple_argument_sources_are_rejected() {
    let mut broken = object_computation();
    broken.nodes[0].args[0].input = Some("c0".to_string());
    assert!(broken
        .violations()
        .iter()
        .any(|item| item.contains("多个来源")));
}

#[test]
fn object_arguments_have_no_output_port() {
    let mut broken = object_computation();
    broken.nodes[0].args[0].output = "modules".to_string();
    assert!(broken
        .violations()
        .iter()
        .any(|item| item.contains("对象没有输出端口")));
}

#[test]
fn object_only_inputs_are_grounded() {
    let mut value = object_computation();
    let mut input = input("bound");
    input.uri = None;
    input.format = None;
    input.object = Some("m".to_string());
    value.inputs.push(input);
    value.nodes[0].args = vec![NodeArg {
        port: "model".to_string(),
        input: Some("bound".to_string()),
        node: None,
        object: None,
        output: String::new(),
        meta: Map::new(),
    }];
    assert_eq!(value.violations(), Vec::<String>::new());
}

#[test]
fn object_ops_must_be_level_one() {
    let mut broken = object_computation();
    broken.nodes[0].level = crate::identity::Level::L2;
    assert!(broken
        .violations()
        .iter()
        .any(|item| item.contains("必须记 L1")));
}

fn shaped_result(
    kind: crate::value::ValueKind,
    value: Option<Value>,
    values: Vec<Value>,
    min: Option<f64>,
    max: Option<f64>,
    reason: Option<&str>,
) -> crate::contract::ComputationResult {
    let mut output = OutputResult {
        id: "o".to_string(),
        quantity: "q".to_string(),
        pathway: String::new(),
        scope: Scope::NotApplicable,
        unit: Some(Unit::Count),
        estimator: "e".to_string(),
        model: None,
        corpus: None,
        condition: None,
        variable: None,
        task: None,
        frame: None,
        level: crate::identity::Level::L2,
        reference: None,
        uncertainty: None,
        undetermined: None,
        derivation: Some(crate::contract::Derivation {
            local_formulas_digest: None,
            value: value.clone(),
            method: "test:shape".to_string(),
            inputs: Vec::new(),
            reference: None,
            uncertainty: None,
            provenance: crate::contract::DerivationProvenance {
                computation: "c".to_string(),
                node: "n".to_string(),
                port: "y".to_string(),
                evaluator: "test".to_string(),
            },
            claim_boundary: crate::contract::ClaimBoundary {
                level: crate::identity::Level::L2,
                statement: "shape fixture".to_string(),
            },
        }),
        status: BackendStatus::Ok,
        value,
        kind,
        values,
        min,
        max,
        reason: reason.map(str::to_string),
        meta: Map::new(),
    };
    if output.kind == crate::value::ValueKind::Region {
        // 区域解是 ok，但载荷为空；unit 已给出。
        output.status = BackendStatus::Ok;
    }
    crate::contract::ComputationResult {
        schema: crate::SCHEMA_COMPUTATION_RESULT.to_string(),
        computation: "c".to_string(),
        status: crate::contract::ComputeStatus::Ok,
        outputs: vec![output],
        provenance: EvaluationProvenance {
            evaluator: "test".to_string(),
            elapsed_ms: None,
            nodes_total: 1,
            nodes_evaluated: 1,
            needs_backend: Vec::new(),
            receipt: None,
            meta: Map::new(),
        },
        meta: Map::new(),
    }
}

#[test]
fn point_results_cannot_smuggle_set_payloads() {
    let result = shaped_result(
        crate::value::ValueKind::Point,
        Some(json!(3)),
        vec![json!(3), json!(4)],
        None,
        None,
        None,
    );
    assert!(result
        .violations()
        .iter()
        .any(|item| item.contains("kind=point 却带了 values")));
}

#[test]
fn sets_need_two_distinct_elements() {
    let singleton = shaped_result(
        crate::value::ValueKind::Set,
        None,
        vec![json!(3)],
        None,
        None,
        None,
    );
    assert!(singleton
        .violations()
        .iter()
        .any(|item| item.contains("至少要有两个候选")));

    let duplicate = shaped_result(
        crate::value::ValueKind::Set,
        None,
        vec![json!(3), json!(3)],
        None,
        None,
        None,
    );
    assert!(duplicate
        .violations()
        .iter()
        .any(|item| item.contains("有重复")));
}

#[test]
fn interval_bounds_are_ordered_and_finite() {
    let inverted = shaped_result(
        crate::value::ValueKind::Interval,
        None,
        Vec::new(),
        Some(2.0),
        Some(1.0),
        None,
    );
    assert!(inverted
        .violations()
        .iter()
        .any(|item| item.contains("大于")));

    let unbounded = shaped_result(
        crate::value::ValueKind::Interval,
        None,
        Vec::new(),
        None,
        Some(1.0),
        None,
    );
    assert!(unbounded
        .violations()
        .iter()
        .any(|item| item.contains("必须给两端")));
}

#[test]
fn cones_need_numeric_generators() {
    let bad = shaped_result(
        crate::value::ValueKind::Cone,
        None,
        vec![json!("north")],
        None,
        None,
        None,
    );
    assert!(bad
        .violations()
        .iter()
        .any(|item| item.contains("生成元必须逐个是数字")));

    let empty = shaped_result(
        crate::value::ValueKind::Cone,
        None,
        Vec::new(),
        None,
        None,
        None,
    );
    assert!(empty
        .violations()
        .iter()
        .any(|item| item.contains("至少需要一个生成元")));
}

#[test]
fn regions_must_explain_themselves() {
    let silent = shaped_result(
        crate::value::ValueKind::Region,
        None,
        Vec::new(),
        None,
        None,
        None,
    );
    assert!(silent
        .violations()
        .iter()
        .any(|item| item.contains("kind=region 但没有 reason")));

    let explained = shaped_result(
        crate::value::ValueKind::Region,
        None,
        Vec::new(),
        None,
        None,
        Some("目标只约束到凸区域，无法枚举"),
    );
    assert_eq!(explained.violations(), Vec::<String>::new());
}
