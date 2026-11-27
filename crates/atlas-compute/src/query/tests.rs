use super::*;
use crate::contract::{
    Computation, ComputationInput, ComputationNode, ComputationOutput, ComputationProvenance,
    NodeArg, NodePort,
};
use crate::solve::solve;
use atlas_core::{Scope, Unit};
use serde_json::json;
use std::sync::atomic::{AtomicUsize, Ordering};

static NEXT_QUERY: AtomicUsize = AtomicUsize::new(0);

fn temp_file(tag: &str, content: &[u8]) -> String {
    let path = std::env::temp_dir().join(format!("atlas-query-{tag}-{}.txt", std::process::id()));
    std::fs::write(&path, content).unwrap();
    path.to_string_lossy().to_string()
}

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

fn line_computation(uri: &str) -> Computation {
    Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "c".to_string(),
        inputs: vec![corpus_input("corpus", uri)],
        objects: Vec::new(),
        nodes: vec![ComputationNode {
            id: "n0".to_string(),
            op: "corpus.line_count".to_string(),
            level: if "corpus.line_count".to_string().starts_with("atlas.") {
                crate::identity::Level::L2
            } else {
                crate::identity::Level::L1
            },
            operand_identity: None,
            args: vec![NodeArg {
                port: "corpus".to_string(),
                input: Some("corpus".to_string()),
                node: None,
                object: None,
                output: String::new(),
                meta: Map::new(),
            }],
            params: Map::new(),
            outputs: vec![NodePort::new("count".to_string(), Unit::Count)],
            meta: Map::new(),
        }],
        outputs: vec![ComputationOutput {
            id: "lines".to_string(),
            node: "n0".to_string(),
            port: "count".to_string(),
            quantity: "corpus.line_count".to_string(),
            pathway: Some("file".to_string()),
            scope: Some(Scope::Train),
            unit: Some(Unit::Count),
            estimator: Some("atlas.internal.corpus.file".to_string()),
            model: None,
            corpus: Some("corpus".to_string()),
            condition: None,
            variable: None,
            task: None,
            frame: None,
            require_reference: false,
            reference: None,
            uncertainty: None,
            meta: Map::new(),
        }],
        provenance: ComputationProvenance::default(),
        meta: Map::new(),
    local_formulas: Vec::new(),
    }
            }

fn uri_candidate(uri: &str) -> BindingCandidate {
    BindingCandidate {
        uri: Some(uri.to_string()),
        format: Some("text_utf8".to_string()),
        value: None,
        unit: None,
        meta: Map::new(),
    }
}

fn query(computation: Computation) -> Query {
    Query {
        schema: SCHEMA_QUERY.to_string(),
        id: "q".to_string(),
        computation,
        bindings: Vec::new(),
        targets: Vec::new(),
        limits: QueryLimits { max_assignments: 8 },
        provenance: Map::new(),
        meta: Map::new(),
    }
}

fn eq_target(unit: Unit) -> QueryTarget {
    QueryTarget {
        output: "lines".to_string(),
        op: "eq".to_string(),
        value: Some(4.0),
        low: None,
        high: None,
        tolerance: Some(0.0),
        unit: Some(unit),
        meta: Map::new(),
    }
}

fn valid_query() -> Query {
    // 每个测试用独立文件：并行执行时同 tag 的写 / 读会互相截断。
    let seq = NEXT_QUERY.fetch_add(1, Ordering::Relaxed);
    let first = temp_file(&format!("valid-a-{seq}"), b"a\nb\nc\nd\n");
    let second = temp_file(&format!("valid-b-{seq}"), b"a\nb\nc\nd\ne\n");
    let mut query = query(line_computation(&first));
    query.bindings = vec![QueryBinding::Domain {
        input: "corpus".to_string(),
        candidates: vec![uri_candidate(&first), uri_candidate(&second)],
    }];
    query
}

#[test]
fn duplicate_binding_is_rejected() {
    let mut query = valid_query();
    query.bindings.push(query.bindings[0].clone());
    assert!(query
        .violations()
        .iter()
        .any(|message| message.contains("重复绑定")));
}

#[test]
fn target_unit_must_match_output() {
    let mut query = valid_query();
    query.targets = vec![eq_target(Unit::Ratio)];
    assert!(query
        .violations()
        .iter()
        .any(|message| message.contains("单位") && message.contains("不一致")));
}

#[test]
fn eq_without_tolerance_is_rejected() {
    let mut query = valid_query();
    let mut target = eq_target(Unit::Count);
    target.tolerance = None;
    query.targets = vec![target];
    assert!(query
        .violations()
        .iter()
        .any(|message| message.contains("tolerance") && message.contains("缺失")));
}

#[test]
fn zero_budget_is_rejected() {
    let mut query = valid_query();
    query.limits.max_assignments = 0;
    assert!(query
        .violations()
        .iter()
        .any(|message| message.contains("max_assignments")));
}

#[test]
fn candidate_cannot_be_both_uri_and_value() {
    let mut query = valid_query();
    let QueryBinding::Domain { candidates, .. } = &mut query.bindings[0] else {
        panic!("测试前提是 domain 绑定");
    };
    let mut broken = uri_candidate("/tmp/both.txt");
    broken.value = Some(json!(2.0));
    broken.unit = Some(Unit::Count);
    candidates.push(broken);
    assert!(query
        .violations()
        .iter()
        .any(|message| message.contains("同时")));
}

#[test]
fn well_formed_query_passes() {
    let query = valid_query();
    assert_eq!(query.violations(), Vec::<String>::new());
}

#[test]
fn result_validation_catches_missing_point_value() {
    let mut query = valid_query();
    query.targets = vec![QueryTarget {
        output: "lines".to_string(),
        op: "in_interval".to_string(),
        value: None,
        low: Some(3.9),
        high: Some(4.1),
        tolerance: None,
        unit: Some(Unit::Count),
        meta: Map::new(),
    }];
    let mut result = solve(&query).unwrap();
    assert_eq!(result.outputs[0].kind, SolutionKind::Point);
    assert_eq!(result.violations_against(&query), Vec::<String>::new());

    result.outputs[0].value = None;
    assert!(result
        .violations_against(&query)
        .iter()
        .any(|message| message.contains("point") && message.contains("value")));
}

#[test]
fn result_validation_catches_single_value_set() {
    let query = valid_query();
    let mut result = solve(&query).unwrap();
    assert_eq!(result.outputs[0].kind, SolutionKind::Set);
    assert_eq!(result.outputs[0].values, vec![json!(4), json!(5)]);
    assert_eq!(result.violations_against(&query), Vec::<String>::new());

    result.outputs[0].values.truncate(1);
    assert!(result
        .violations_against(&query)
        .iter()
        .any(|message| message.contains("至少")));
}

#[test]
fn result_validation_catches_wrong_unit() {
    let query = valid_query();
    let mut result = solve(&query).unwrap();
    result.outputs[0].unit = Unit::Ratio;
    assert!(result
        .violations_against(&query)
        .iter()
        .any(|message| message.contains("unit") && message.contains("声明单位")));
}

#[test]
fn result_self_check_runs_without_query_context() {
    let query = valid_query();
    let mut result = solve(&query).unwrap();
    assert_eq!(result.violations(), Vec::<String>::new());

    result.outputs[0].values.truncate(1);
    assert!(result
        .violations()
        .iter()
        .any(|message| message.contains("至少")));

    result.outputs[0].unit = Unit::Ratio;
    assert!(!result
        .violations()
        .iter()
        .any(|message| message.contains("声明单位")));
    assert!(result
        .violations_against(&query)
        .iter()
        .any(|message| message.contains("声明单位")));
}

// ---------------------------------------------------------------------------
// ML3：公式反演（线性点解）
// ---------------------------------------------------------------------------

fn formula_computation(source: &str, op: &str) -> Computation {
    let scalar = Unit::from_name("scalar");
    let mut meta = Map::new();
    meta.insert("formula_sources".into(), json!([source]));
    Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "formula".to_string(),
        inputs: vec![ComputationInput {
            id: "x".to_string(),
            role: "variable".to_string(),
            object: None,
            uri: None,
            format: None,
            fingerprint: None,
            unit: Some(scalar.clone()),
            value: Some(json!(0.0)),
            tensor: None,
            uncertainty: None,
            meta: Map::new(),
        }],
        objects: Vec::new(),
        nodes: vec![ComputationNode {
            id: "n0".to_string(),
            op: op.to_string(),
            level: crate::identity::Level::L2,
            operand_identity: None,
            args: vec![NodeArg {
                port: "x".to_string(),
                input: Some("x".to_string()),
                node: None,
                object: None,
                output: String::new(),
                meta: Map::new(),
            }],
            params: Map::new(),
            outputs: vec![NodePort::new("value".to_string(), scalar.clone())],
            meta: Map::new(),
        }],
        outputs: vec![ComputationOutput {
            id: "y".to_string(),
            node: "n0".to_string(),
            port: "value".to_string(),
            quantity: "formula".to_string(),
            pathway: None,
            scope: None,
            unit: Some(scalar.clone()),
            estimator: None,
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
        }],
        provenance: ComputationProvenance::default(),
        meta,
    local_formulas: Vec::new(),
    }
            }

fn formula_query(computation: Computation, target: f64) -> Query {
    Query {
        schema: SCHEMA_QUERY.to_string(),
        id: "qf".to_string(),
        computation,
        bindings: vec![QueryBinding::Free {
            input: "x".to_string(),
        }],
        targets: vec![QueryTarget {
            output: "y".to_string(),
            op: "eq".to_string(),
            value: Some(target),
            low: None,
            high: None,
            tolerance: Some(0.0),
            unit: Some(Unit::from_name("scalar")),
            meta: Map::new(),
        }],
        limits: QueryLimits { max_assignments: 16 },
        provenance: Map::new(),
        meta: Map::new(),
    }
}

#[test]
fn linear_formula_with_free_input_is_inverted_to_a_point() {
    let computation = formula_computation(
        "formula triple(x: scalar) -> scalar = 3 * x",
        "atlas.triple",
    );
    let result = solve(&formula_query(computation, 15.0)).expect("solver");
    assert_eq!(result.status, QueryStatus::Ok);
    assert_eq!(result.outputs[0].kind, SolutionKind::Point);
    assert_eq!(result.outputs[0].value, Some(json!(15.0)));
    assert!(result.identifiability.identified);
    assert_eq!(
        result.provenance.meta.get("inverse"),
        Some(&json!("linear_formula"))
    );
    assert_eq!(
        result.identifiability.bindings[0].remaining[0]["value"],
        json!(5.0)
    );
}

#[test]
fn nonlinear_formula_is_not_guessed() {
    // 局部公式叫 `quad` 而不叫 `square`：后者已是随包分发的公式，
    // 再在 meta.formula_sources 里定义一次会重复（shipped 库是同一命名空间）。
    let computation = formula_computation(
        "formula quad(x: scalar) -> scalar = x * x",
        "atlas.quad",
    );
    let result = solve(&formula_query(computation, 9.0)).expect("solver");
    assert_ne!(result.outputs[0].kind, SolutionKind::Point);
    assert!(result.provenance.meta.get("inverse").is_none());
}
