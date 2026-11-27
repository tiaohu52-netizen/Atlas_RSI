use super::*;
use crate::contract::{
    Computation, ComputationInput, ComputationNode, ComputationOutput, ComputationProvenance,
    NodeArg, NodePort,
};
use crate::identity::Level;
use crate::query::{BindingCandidate, QueryLimits, QueryTarget};
use atlas_core::Scope;
use serde_json::{json, Map};

fn numeric_input(id: &str, value: f64) -> ComputationInput {
    ComputationInput {
        id: id.to_string(),
        role: "variable".to_string(),
        object: None,
        uri: None,
        format: None,
        fingerprint: None,
        unit: Some(Unit::Count),
        value: Some(json!(value)),
        tensor: None,
        uncertainty: None,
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

fn node(
    id: &str,
    op: &str,
    args: Vec<NodeArg>,
    unit: Unit,
    port: &str,
    params: Map<String, Value>,
) -> ComputationNode {
    ComputationNode {
        id: id.to_string(),
        op: op.to_string(),
        level: if op.starts_with("atlas.") {
            Level::L2
        } else {
            Level::L1
        },
        operand_identity: None,
        args,
        params,
        outputs: vec![NodePort::new(port.to_string(), unit)],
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
        estimator: Some("atlas.internal".to_string()),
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

fn affine_params(a: f64, b: f64) -> Map<String, Value> {
    let mut params = Map::new();
    params.insert("a".to_string(), json!(a));
    params.insert("b".to_string(), json!(b));
    params
}

/// `y = 2*x + 1`，另有与 `y` 无关的 `z = w`，用来区分「被目标收窄」与「无界」。
fn affine_computation() -> Computation {
    Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "affine".to_string(),
        inputs: vec![numeric_input("x", 1.0), numeric_input("w", 1.0)],
        objects: Vec::new(),
        nodes: vec![
            node(
                "n.y",
                "atlas.affine",
                vec![arg_input("x", "x")],
                Unit::Count,
                "y",
                affine_params(2.0, 1.0),
            ),
            node(
                "n.z",
                "atlas.affine",
                vec![arg_input("x", "w")],
                Unit::Count,
                "z",
                affine_params(1.0, 0.0),
            ),
        ],
        outputs: vec![
            output("o.y", "n.y", "y", Unit::Count),
            output("o.z", "n.z", "z", Unit::Count),
        ],
        provenance: ComputationProvenance::default(),
        meta: Map::new(),
    local_formulas: Vec::new(),
    }
            }

fn query(computation: Computation, bindings: Vec<QueryBinding>) -> Query {
    Query {
        schema: crate::SCHEMA_QUERY.to_string(),
        id: "q".to_string(),
        computation,
        bindings,
        targets: Vec::new(),
        limits: QueryLimits { max_assignments: 8 },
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
        tolerance: value.map(|_| 0.0),
        unit: Some(Unit::Count),
        meta: Map::new(),
    }
}

fn free(input: &str) -> QueryBinding {
    QueryBinding::Free {
        input: input.to_string(),
    }
}

fn interval(input: &str, low: f64, high: f64) -> QueryBinding {
    QueryBinding::Interval {
        input: input.to_string(),
        low,
        high,
    }
}

fn output_of<'a>(result: &'a QueryResult, id: &str) -> &'a QueryOutput {
    result
        .outputs
        .iter()
        .find(|item| item.output == id)
        .unwrap_or_else(|| panic!("缺输出 {id}"))
}

fn assert_close(actual: Option<f64>, expected: f64, tolerance: f64) {
    let actual = actual.unwrap_or_else(|| panic!("端点缺失"));
    assert!(
        (actual - expected).abs() <= tolerance,
        "端点 {actual} 与期望 {expected} 相差超过 {tolerance}"
    );
}

#[test]
fn free_unknown_is_inverted_from_the_target_interval() {
    let mut query = query(affine_computation(), vec![free("x"), free("w")]);
    query.targets = vec![target("o.y", "in_interval", None, Some(10.0), Some(20.0))];

    let result = crate::solve::solve(&query).unwrap();
    assert_eq!(result.provenance.solver, "interval_propagation");
    let y = output_of(&result, "o.y");
    assert_eq!(y.kind, SolutionKind::Interval);
    assert_close(y.min, 10.0, 1e-12);
    assert_close(y.max, 20.0, 1e-12);
    let z = output_of(&result, "o.z");
    assert_eq!(z.kind, SolutionKind::Region);

    let state = &result.identifiability.bindings[0];
    assert_eq!(state.kind, "free");
    assert!(!state.identified);
    assert_close(state.low, 4.5, 1e-12);
    assert_close(state.high, 9.5, 1e-12);
    assert_eq!(result.status, crate::query::QueryStatus::Partial);
    assert!(result.violations_against(&query).is_empty());
}

#[test]
fn interval_binding_is_narrowed_by_both_sides() {
    let mut query = query(
        affine_computation(),
        vec![interval("x", 0.0, 10.0), interval("w", 0.0, 10.0)],
    );
    query.targets = vec![target("o.y", "in_interval", None, Some(10.0), Some(20.0))];

    let result = crate::solve::solve(&query).unwrap();
    let y = output_of(&result, "o.y");
    assert_eq!(y.kind, SolutionKind::Interval);
    assert_close(y.min, 10.0, 1e-12);
    assert_close(y.max, 20.0, 1e-12);
    // z 只受 w 影响，目标是 y 的，不该把 z 一起收窄。
    assert_eq!(output_of(&result, "o.z").kind, SolutionKind::Interval);
    assert_close(output_of(&result, "o.z").min, 0.0, 1e-12);
    assert_close(output_of(&result, "o.z").max, 10.0, 1e-12);

    let state = &result.identifiability.bindings[0];
    assert_eq!(state.kind, "interval");
    assert_close(state.low, 4.5, 1e-12);
    assert_close(state.high, 9.5, 1e-12);
    assert!(result.violations_against(&query).is_empty());
}

#[test]
fn eq_target_pins_an_invertible_input() {
    let mut query = query(affine_computation(), vec![free("x")]);
    query.targets = vec![target("o.y", "eq", Some(7.0), None, None)];

    let result = crate::solve::solve(&query).unwrap();
    let y = output_of(&result, "o.y");
    assert_eq!(y.kind, SolutionKind::Point);
    assert_eq!(y.value, Some(json!(7.0)));
    let state = &result.identifiability.bindings[0];
    assert!(state.identified);
    assert_eq!(state.low, Some(3.0));
    assert_eq!(state.high, Some(3.0));
    assert_eq!(result.status, crate::query::QueryStatus::Ok);
    assert!(result.violations_against(&query).is_empty());
}

#[test]
fn target_outside_reachable_range_is_empty() {
    let mut query = query(affine_computation(), vec![interval("x", 0.0, 1.0)]);
    query.targets = vec![target("o.y", "in_interval", None, Some(10.0), Some(20.0))];

    let result = crate::solve::solve(&query).unwrap();
    assert_eq!(result.status, crate::query::QueryStatus::Empty);
    assert_eq!(output_of(&result, "o.y").kind, SolutionKind::Empty);
    let state = &result.identifiability.bindings[0];
    assert!(!state.identified);
    assert_eq!(state.kind, "interval");
    assert!(state.low.is_none() && state.high.is_none());
    assert!(state.reason.as_deref().unwrap().contains("空"));
    assert!(result.violations_against(&query).is_empty());
}

#[test]
fn zero_slope_is_not_invertible_and_stays_a_region() {
    let computation = Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "flat".to_string(),
        inputs: vec![numeric_input("x", 1.0)],
        objects: Vec::new(),
        nodes: vec![node(
            "n.y",
            "atlas.affine",
            vec![arg_input("x", "x")],
            Unit::Count,
            "y",
            affine_params(0.0, 5.0),
        )],
        outputs: vec![output("o.y", "n.y", "y", Unit::Count)],
        provenance: ComputationProvenance::default(),
        meta: Map::new(),
    local_formulas: Vec::new(),
    };
    let mut query = query(computation, vec![free("x")]);
    query.targets = vec![target("o.y", "eq", Some(5.0), None, None)];

    let result = crate::solve::solve(&query).unwrap();
    let y = output_of(&result, "o.y");
    assert_eq!(y.kind, SolutionKind::Point);
    assert_eq!(y.value, Some(json!(5.0)));
    let state = &result.identifiability.bindings[0];
    assert!(!state.identified);
    assert!(state.low.is_none() && state.high.is_none());
    assert_eq!(state.reason.as_deref(), Some("unbounded"));
    assert!(result.violations_against(&query).is_empty());
}

#[test]
fn subtraction_is_inverted_as_addition_of_the_constant() {
    let computation = Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "shift".to_string(),
        inputs: vec![numeric_input("x", 1.0)],
        objects: Vec::new(),
        nodes: vec![
            node("three", "atlas.const", Vec::new(), Unit::Count, "value", {
                let mut params = Map::new();
                params.insert("value".to_string(), json!(3.0));
                params
            }),
            node(
                "shifted",
                "atlas.sub",
                vec![arg_input("x", "x"), arg_node("y", "three", "value")],
                Unit::Count,
                "value",
                Map::new(),
            ),
        ],
        outputs: vec![output("o", "shifted", "value", Unit::Count)],
        provenance: ComputationProvenance::default(),
        meta: Map::new(),
    local_formulas: Vec::new(),
    };
    let mut query = query(computation, vec![free("x")]);
    query.targets = vec![target("o", "in_interval", None, Some(2.0), Some(5.0))];

    let result = crate::solve::solve(&query).unwrap();
    let state = &result.identifiability.bindings[0];
    assert_close(state.low, 5.0, 1e-12);
    assert_close(state.high, 8.0, 1e-12);
    assert!(result.violations_against(&query).is_empty());
}

#[test]
fn unknown_op_with_a_target_is_needs_backend() {
    let computation = Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "opaque".to_string(),
        inputs: vec![numeric_input("x", 1.0)],
        objects: Vec::new(),
        nodes: vec![node(
            "entropy",
            "probe.constant",
            Vec::new(),
            Unit::Count,
            "value",
            Map::new(),
        )],
        outputs: vec![output("o", "entropy", "value", Unit::Count)],
        provenance: ComputationProvenance::default(),
        meta: Map::new(),
    local_formulas: Vec::new(),
    };
    let mut query = query(computation, vec![free("x")]);
    query.targets = vec![QueryTarget {
        output: "o".to_string(),
        op: "in_interval".to_string(),
        value: None,
        low: Some(0.0),
        high: Some(1.0),
        tolerance: None,
        unit: Some(Unit::Count),
        meta: Map::new(),
    }];

    let result = crate::solve::solve(&query).unwrap();
    assert_eq!(result.status, crate::query::QueryStatus::NeedsBackend);
    assert_eq!(output_of(&result, "o").kind, SolutionKind::Unknown);
    assert!(output_of(&result, "o")
        .reason
        .as_deref()
        .unwrap()
        .contains("needs_backend"));
    assert!(result.violations_against(&query).is_empty());
}

#[test]
fn mixing_domain_and_interval_bindings_is_rejected() {
    let mut query = query(affine_computation(), vec![interval("x", 0.0, 1.0)]);
    query.bindings.push(QueryBinding::Domain {
        input: "x".to_string(),
        candidates: vec![BindingCandidate {
            uri: Some("a.txt".to_string()),
            format: Some("text_utf8".to_string()),
            value: None,
            unit: None,
            meta: Map::new(),
        }],
    });
    assert!(crate::solve::solve(&query)
        .err()
        .unwrap()
        .contains("不能混用"));
}
