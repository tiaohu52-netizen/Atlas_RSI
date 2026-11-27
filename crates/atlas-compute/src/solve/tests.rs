use super::*;
use crate::contract::{
    Computation, ComputationInput, ComputationNode, ComputationOutput, ComputationProvenance,
    NodeArg, NodePort,
};
use crate::query::{BindingCandidate, QueryBinding, QueryLimits, QueryStatus, QueryTarget};
use atlas_core::{Scope, Unit};
use serde_json::json;

fn temp_file(tag: &str, content: &[u8]) -> String {
    let path = std::env::temp_dir().join(format!("atlas-solve-{tag}-{}.txt", std::process::id()));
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

fn node(id: &str, op: &str, args: Vec<NodeArg>, unit: Unit, port: &str) -> ComputationNode {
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
        params: Map::new(),
        outputs: vec![NodePort::new(port.to_string(), unit)],
        meta: Map::new(),
    }
}

fn arg_input(port: &str, input: &str) -> NodeArg {
    NodeArg {
        port: port.to_string(),
        input: Some(input.to_string()),
        node: None,
        object: None,
        output: String::new(),
        meta: Map::new(),
    }
}

fn arg_node(port: &str, node: &str, output: &str) -> NodeArg {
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
        quantity: id.to_string(),
        pathway: Some("file".to_string()),
        scope: Some(Scope::Train),
        unit: Some(unit),
        estimator: Some("atlas.internal.corpus.file".to_string()),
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

/// 一个 input `corpus`，输出 `bytes_per_line = utf8_bytes / line_count`。
fn bytes_per_line_computation(uri: &str) -> Computation {
    Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "bytes_per_line".to_string(),
        inputs: vec![corpus_input("corpus", uri)],
        objects: Vec::new(),
        nodes: vec![
            node(
                "lines",
                "corpus.line_count",
                vec![arg_input("corpus", "corpus")],
                Unit::Count,
                "count",
            ),
            node(
                "bytes",
                "corpus.utf8_bytes",
                vec![arg_input("corpus", "corpus")],
                Unit::Count,
                "count",
            ),
            node(
                "ratio",
                "atlas.ratio",
                vec![
                    arg_node("x", "bytes", "count"),
                    arg_node("y", "lines", "count"),
                ],
                Unit::Ratio,
                "ratio",
            ),
        ],
        outputs: vec![output("bytes_per_line", "ratio", "ratio", Unit::Ratio)],
        provenance: ComputationProvenance::default(),
        meta: Map::new(),
    local_formulas: Vec::new(),
    }
            }

/// 两条独立分支：`free.lines` 受 free input 影响，`domain.lines` 不受。
fn two_branch_computation(free_uri: &str, domain_uri: &str) -> Computation {
    Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "two_branch".to_string(),
        inputs: vec![
            corpus_input("free", free_uri),
            corpus_input("domain", domain_uri),
        ],
        objects: Vec::new(),
        nodes: vec![
            node(
                "n_free",
                "corpus.line_count",
                vec![arg_input("corpus", "free")],
                Unit::Count,
                "count",
            ),
            node(
                "n_domain",
                "corpus.line_count",
                vec![arg_input("corpus", "domain")],
                Unit::Count,
                "count",
            ),
        ],
        outputs: vec![
            output("free.lines", "n_free", "count", Unit::Count),
            output("domain.lines", "n_domain", "count", Unit::Count),
        ],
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

fn query(computation: Computation, max_assignments: usize) -> Query {
    Query {
        schema: crate::SCHEMA_QUERY.to_string(),
        id: "q".to_string(),
        computation,
        bindings: Vec::new(),
        targets: Vec::new(),
        limits: QueryLimits { max_assignments },
        provenance: Map::new(),
        meta: Map::new(),
    }
}

fn target(
    output: &str,
    op: &str,
    value: Option<f64>,
    low: Option<f64>,
    high: Option<f64>,
) -> QueryTarget {
    QueryTarget {
        output: output.to_string(),
        op: op.to_string(),
        value,
        low,
        high,
        tolerance: value.map(|_| 0.1),
        unit: Some(Unit::Ratio),
        meta: Map::new(),
    }
}

#[test]
fn finite_domain_enumerates_a_set() {
    // 23 字节 / 4 行 = 5.75；30 字节 / 5 行 = 6.0
    let four = temp_file("four", b"alpha\nbravo\ndelt\ndelta\n");
    let five = temp_file("five", b"aaaaa\nbbbbb\nccccc\nddddd\neeeee\n");
    let mut query = query(bytes_per_line_computation(&four), 8);
    query.bindings = vec![QueryBinding::Domain {
        input: "corpus".to_string(),
        candidates: vec![uri_candidate(&four), uri_candidate(&five)],
    }];

    let result = solve(&query).unwrap();
    assert_eq!(result.status, QueryStatus::Ok);
    let output = &result.outputs[0];
    assert_eq!(output.kind, SolutionKind::Set);
    assert_eq!(output.values, vec![json!(5.75), json!(6.0)]);
    assert_eq!(output.min, Some(5.75));
    assert_eq!(output.max, Some(6.0));
    assert_eq!(output.observed, 2);
    assert_eq!(output.unobserved, 0);
    assert_eq!(result.provenance.assignments_total, 2);
    assert_eq!(result.provenance.assignments_evaluated, 2);
    assert_eq!(result.provenance.assignments_surviving, 2);
    assert!(!result.provenance.truncated);
    assert!(result.violations_against(&query).is_empty());
}

#[test]
fn interval_target_pins_a_single_candidate() {
    let four = temp_file("pin-four", b"alpha\nbravo\ndelt\ndelta\n");
    let five = temp_file("pin-five", b"aaaaa\nbbbbb\nccccc\nddddd\neeeee\n");
    let mut query = query(bytes_per_line_computation(&four), 8);
    query.bindings = vec![QueryBinding::Domain {
        input: "corpus".to_string(),
        candidates: vec![uri_candidate(&four), uri_candidate(&five)],
    }];
    query.targets = vec![target(
        "bytes_per_line",
        "in_interval",
        None,
        Some(5.9),
        Some(6.1),
    )];

    let result = solve(&query).unwrap();
    assert_eq!(result.status, QueryStatus::Ok);
    assert_eq!(result.outputs[0].kind, SolutionKind::Point);
    assert_eq!(result.outputs[0].value, Some(json!(6.0)));
    assert_eq!(result.provenance.assignments_surviving, 1);
    let state = &result.identifiability.bindings[0];
    assert_eq!(state.kind, "domain");
    assert!(state.identified);
    assert_eq!(state.remaining.len(), 1);
    assert!(result.identifiability.identified);
    assert!(result.violations_against(&query).is_empty());
}

#[test]
fn unsatisfiable_eq_target_is_empty() {
    let four = temp_file("empty-four", b"alpha\nbravo\ndelt\ndelta\n");
    let five = temp_file("empty-five", b"aaaaa\nbbbbb\nccccc\nddddd\neeeee\n");
    let mut query = query(bytes_per_line_computation(&four), 8);
    query.bindings = vec![QueryBinding::Domain {
        input: "corpus".to_string(),
        candidates: vec![uri_candidate(&four), uri_candidate(&five)],
    }];
    query.targets = vec![target("bytes_per_line", "eq", Some(7.0), None, None)];

    let result = solve(&query).unwrap();
    assert_eq!(result.outputs[0].kind, SolutionKind::Empty);
    assert_eq!(result.status, QueryStatus::Empty);
    assert_eq!(result.provenance.assignments_surviving, 0);
    assert!(result.outputs[0].reason.is_some());
    assert!(result.violations_against(&query).is_empty());
}

#[test]
fn free_input_makes_its_output_a_region() {
    let free = temp_file("free", b"a\nb\n");
    let mut query = query(bytes_per_line_computation(&free), 8);
    query.bindings = vec![QueryBinding::Free {
        input: "corpus".to_string(),
    }];

    let result = solve(&query).unwrap();
    assert_eq!(result.outputs[0].kind, SolutionKind::Region);
    assert!(!result.identifiability.identified);
    assert_eq!(
        result.identifiability.free_inputs,
        vec!["corpus".to_string()]
    );
    assert_eq!(result.provenance.free_inputs, vec!["corpus".to_string()]);
    assert!(matches!(
        result.status,
        QueryStatus::Partial | QueryStatus::Unknown
    ));
    assert!(result.outputs[0]
        .reason
        .as_deref()
        .unwrap()
        .contains("corpus"));
    assert_eq!(result.provenance.assignments_total, 1);
    assert_eq!(result.provenance.assignments_evaluated, 1);
    assert_eq!(result.provenance.assignments_surviving, 1);
    assert!(result.violations_against(&query).is_empty());
}

#[test]
fn budget_truncates_deterministically() {
    let four = temp_file("trunc-four", b"alpha\nbravo\ndelt\ndelta\n");
    let five = temp_file("trunc-five", b"aaaaa\nbbbbb\nccccc\nddddd\neeeee\n");
    let mut query = query(bytes_per_line_computation(&four), 1);
    query.bindings = vec![QueryBinding::Domain {
        input: "corpus".to_string(),
        candidates: vec![uri_candidate(&four), uri_candidate(&five)],
    }];

    let result = solve(&query).unwrap();
    assert!(result.provenance.truncated);
    assert_eq!(result.provenance.assignments_total, 2);
    assert_eq!(result.provenance.assignments_evaluated, 1);
    assert_eq!(result.provenance.assignments_surviving, 1);
    // 行主序取第一个候选：23 / 4 = 5.75
    assert_eq!(result.outputs[0].kind, SolutionKind::Point);
    assert_eq!(result.outputs[0].value, Some(json!(5.75)));
    assert_eq!(result.status, QueryStatus::Partial);
    assert!(result.violations_against(&query).is_empty());
}

#[test]
fn free_branch_does_not_poison_an_independent_output() {
    let free = temp_file("branch-free", b"x\ny\n");
    let first = temp_file("branch-a", b"a\nb\nc\n");
    let second = temp_file("branch-b", b"d\ne\nf\n");
    let mut query = query(two_branch_computation(&free, &first), 8);
    query.bindings = vec![
        QueryBinding::Free {
            input: "free".to_string(),
        },
        QueryBinding::Domain {
            input: "domain".to_string(),
            candidates: vec![uri_candidate(&first), uri_candidate(&second)],
        },
    ];

    let result = solve(&query).unwrap();
    assert_eq!(result.outputs[0].kind, SolutionKind::Region);
    assert_eq!(result.outputs[1].kind, SolutionKind::Point);
    assert_eq!(result.outputs[1].value, Some(json!(3)));
    assert_eq!(result.outputs[1].observed, 2);
    assert_eq!(result.outputs[1].unobserved, 0);
    assert_eq!(result.status, QueryStatus::Partial);
    assert_eq!(result.identifiability.free_inputs, vec!["free".to_string()]);
    assert!(!result.identifiability.identified);
    assert!(result.violations_against(&query).is_empty());
}

#[test]
fn no_targets_and_free_representative_still_lists_free_inputs() {
    let free = temp_file("representative", b"only\n");
    let mut query = query(bytes_per_line_computation(&free), 8);
    query.bindings = vec![QueryBinding::Free {
        input: "corpus".to_string(),
    }];

    let result = solve(&query).unwrap();
    assert_eq!(result.provenance.free_inputs, vec!["corpus".to_string()]);
    let state = &result.identifiability.bindings[0];
    assert_eq!(state.kind, "free");
    assert!(!state.identified);
    assert_eq!(state.reason.as_deref(), Some("unbounded"));
    assert!(result.violations_against(&query).is_empty());
}
#[test]
fn unmeasurable_target_is_needs_backend_not_empty() {
    let computation = Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "unmeasurable".to_string(),
        inputs: Vec::new(),
        objects: Vec::new(),
        nodes: vec![node(
            "entropy",
            "probe.constant",
            Vec::new(),
            Unit::Count,
            "value",
        )],
        outputs: vec![output("entropy", "entropy", "value", Unit::Count)],
        provenance: ComputationProvenance::default(),
        meta: Map::new(),
    local_formulas: Vec::new(),
    };
    let mut query = query(computation, 8);
    query.targets = vec![QueryTarget {
        output: "entropy".to_string(),
        op: "in_interval".to_string(),
        value: None,
        low: Some(0.0),
        high: Some(1.0),
        tolerance: None,
        unit: Some(Unit::Count),
        meta: Map::new(),
    }];

    let result = solve(&query).unwrap();
    assert_eq!(result.status, QueryStatus::NeedsBackend);
    assert_eq!(result.outputs[0].kind, SolutionKind::Unknown);
    assert!(result.outputs[0]
        .reason
        .as_deref()
        .unwrap()
        .contains("needs_backend"));
}

fn object_input_computation() -> Computation {
    let mut params = Map::new();
    params.insert("facet".to_string(), json!("n_params"));
    let mut node = node(
        "n_params",
        "atlas.object.facet",
        vec![arg_input("model", "m")],
        Unit::Count,
        "n_params",
    );
    node.params = params;
    Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "obj".to_string(),
        inputs: vec![ComputationInput {
            id: "m".to_string(),
            role: "model".to_string(),
            object: Some("m".to_string()),
            uri: None,
            format: None,
            fingerprint: None,
            unit: None,
            value: None,
            tensor: None,
            uncertainty: None,
            meta: Map::new(),
        }],
        objects: vec![crate::identity::ComputationObject {
            id: "m".to_string(),
            kind: crate::identity::ObjectKind::Model,
            identity: json!({"n_params": {"value": 12, "unit": "count"}})
                .as_object()
                .cloned()
                .unwrap_or_default(),
            provenance: crate::identity::ObjectProvenance::default(),
            visibility: crate::identity::Visibility::White,
            meta: Map::new(),
        }],
        nodes: vec![node],
        outputs: vec![output("o0", "n_params", "n_params", Unit::Count)],
        provenance: ComputationProvenance::default(),
        meta: Map::new(),
    local_formulas: Vec::new(),
    }
            }

#[test]
fn a_declared_object_can_stand_alone_without_values() {
    let query = query(object_input_computation(), 8);
    let result = solve(&query).unwrap();
    assert_eq!(result.outputs[0].kind, SolutionKind::Point);
    assert_eq!(result.outputs[0].value, Some(json!(12)));
    assert!(result.violations_against(&query).is_empty());
}

#[test]
fn free_object_binding_turns_structural_facts_into_regions() {
    let mut query = query(object_input_computation(), 8);
    query.bindings = vec![QueryBinding::Free {
        input: "m".to_string(),
    }];
    let result = solve(&query).unwrap();
    assert_eq!(result.outputs[0].kind, SolutionKind::Region);
    assert!(!result.identifiability.identified);
    assert_eq!(result.identifiability.free_inputs, vec!["m".to_string()]);
    assert!(matches!(
        result.status,
        QueryStatus::Partial | QueryStatus::Unknown
    ));
}
