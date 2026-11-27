use super::*;
use crate::contract::{
    Computation, ComputationInput, ComputationOutput, ComputationProvenance, NodePort,
};
use crate::identity::{ComputationObject, ObjectKind, Visibility};
use atlas_core::{Scope, Unit};
use serde_json::Map;

fn identity(task: Option<&str>, frame: Option<&str>) -> ValueIdentity {
    ValueIdentity {
        quantity: None,
        pathway: String::new(),
        scope: Scope::Train,
        unit: Unit::Count,
        estimator: "measured".to_string(),
        model: Some("m".to_string()),
        corpus: Some("d".to_string()),
        condition: None,
        variable: None,
        task: task.map(str::to_string),
        frame: frame.map(str::to_string),
    }
}

fn facet_identity(condition: Option<&str>, corpus: Option<&str>) -> ValueIdentity {
    ValueIdentity {
        condition: condition.map(str::to_string),
        corpus: corpus.map(str::to_string),
        ..identity(None, None)
    }
}

fn object(id: &str, kind: ObjectKind, facets: &[(&str, Value)]) -> ComputationObject {
    ComputationObject {
        id: id.to_string(),
        kind,
        identity: facets
            .iter()
            .map(|(name, value)| ((*name).to_string(), value.clone()))
            .collect(),
        provenance: Default::default(),
        visibility: Visibility::Unknown,
        meta: Map::new(),
    }
}

fn input(id: &str, object: &str) -> ComputationInput {
    ComputationInput {
        id: id.to_string(),
        role: "condition".to_string(),
        object: Some(object.to_string()),
        uri: None,
        format: None,
        fingerprint: None,
        unit: None,
        value: None,
        tensor: None,
        uncertainty: None,
        meta: Map::new(),
    }
}

fn source(id: &str, port_identity: ValueIdentity) -> ComputationNode {
    ComputationNode {
        id: id.to_string(),
        op: "measure.synthetic".to_string(),
        level: crate::Level::L1,
        operand_identity: None,
        args: Vec::new(),
        params: Map::new(),
        outputs: vec![NodePort {
            name: "out".to_string(),
            identity: port_identity,
            meta: Map::new(),
        }],
        meta: Map::new(),
    }
}

fn arg(node: &str) -> NodeArg {
    NodeArg {
        port: "x".to_string(),
        input: None,
        node: Some(node.to_string()),
        object: None,
        output: "out".to_string(),
        meta: Map::new(),
    }
}

fn computation(
    left: ValueIdentity,
    right: ValueIdentity,
    objects: Vec<ComputationObject>,
    inputs: Vec<ComputationInput>,
) -> Computation {
    let merge = ComputationNode {
        id: "merge".to_string(),
        op: "atlas.add".to_string(),
        level: crate::Level::L2,
        operand_identity: None,
        args: vec![arg("a"), arg("b")],
        params: Map::new(),
        outputs: vec![NodePort {
            name: "sum".to_string(),
            identity: left.clone(),
            meta: Map::new(),
        }],
        meta: Map::new(),
    };
    Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "c".to_string(),
        objects,
        inputs,
        nodes: vec![source("a", left), source("b", right), merge],
        outputs: vec![ComputationOutput {
            id: "o".to_string(),
            node: "merge".to_string(),
            port: "sum".to_string(),
            quantity: "q".to_string(),
            pathway: Some(String::new()),
            scope: Some(Scope::Train),
            unit: Some(Unit::Count),
            estimator: Some("measured".to_string()),
            model: Some("m".to_string()),
            corpus: Some("d".to_string()),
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

fn comparison(
    task_a: Option<&str>,
    frame_a: Option<&str>,
    task_b: Option<&str>,
    frame_b: Option<&str>,
) -> Computation {
    computation(
        identity(task_a, frame_a),
        identity(task_b, frame_b),
        Vec::new(),
        Vec::new(),
    )
}

fn identity_violations(computation: &Computation) -> Vec<GraphViolation> {
    computation
        .graph_violations()
        .into_iter()
        .filter(|item| item.rule == RULE_IDENTITY_COMPARABILITY)
        .collect()
}

#[test]
fn task_or_frame_conflict_rejects_the_edge() {
    let task = comparison(Some("t1"), Some("f1"), Some("t2"), Some("f1"));
    assert_eq!(identity_violations(&task).len(), 1);
    let frame = comparison(Some("t1"), Some("f1"), Some("t1"), Some("f2"));
    assert_eq!(identity_violations(&frame).len(), 1);
}

#[test]
fn unknown_identity_is_not_treated_as_different() {
    let unknown = comparison(Some("t1"), None, None, Some("f1"));
    assert!(identity_violations(&unknown).is_empty());
    let equal = comparison(Some("t1"), Some("f1"), Some("t1"), Some("f1"));
    assert!(identity_violations(&equal).is_empty());
}

#[test]
fn literal_constants_do_not_import_an_estimator() {
    let mut fixture = computation(
        facet_identity(None, None),
        facet_identity(None, None),
        Vec::new(),
        Vec::new(),
    );
    fixture.nodes[0].op = "atlas.const".to_string();
    fixture.nodes[0].outputs[0].identity.estimator = "reference_recipe".to_string();
    fixture.nodes[1].outputs[0].identity.estimator = "derived_recipe".to_string();
    assert!(identity_violations(&fixture).is_empty());
}

#[test]
fn differing_estimators_between_measurements_still_reject() {
    let mut fixture = computation(
        facet_identity(None, None),
        facet_identity(None, None),
        Vec::new(),
        Vec::new(),
    );
    fixture.nodes[0].outputs[0].identity.estimator = "recipe_a".to_string();
    fixture.nodes[1].outputs[0].identity.estimator = "recipe_b".to_string();
    let violations = identity_violations(&fixture);
    assert_eq!(violations.len(), 1);
    assert!(violations[0].message.contains("estimator"));
}

#[test]
fn unknown_backend_ops_are_checked_only_when_declared() {
    let mut fixture = computation(
        facet_identity(None, None),
        facet_identity(None, None),
        Vec::new(),
        Vec::new(),
    );
    fixture.nodes[2].op = "vendor.poly".to_string();
    fixture.nodes[1].outputs[0].identity.scope = Scope::Generalization;

    // 省略 = 未知：不猜，也不声称检查过。
    assert!(identity_violations(&fixture).is_empty());

    fixture.nodes[2].operand_identity = Some(OperandIdentity::Independent);
    assert!(identity_violations(&fixture).is_empty());

    fixture.nodes[2].operand_identity = Some(OperandIdentity::SameQuantity);
    let violations = identity_violations(&fixture);
    assert_eq!(violations.len(), 1);
    assert!(violations[0].message.contains("scope"));
}

#[test]
fn differing_condition_facets_are_named_in_one_violation() {
    let computation = computation(
        facet_identity(Some("C1"), None),
        facet_identity(Some("C2"), None),
        vec![
            object(
                "C1",
                ObjectKind::Condition,
                &[("seed", Value::from("1")), ("alpha", Value::from(0.05))],
            ),
            object(
                "C2",
                ObjectKind::Condition,
                &[("seed", Value::from("2")), ("alpha", Value::from(0.1))],
            ),
        ],
        Vec::new(),
    );
    let violations = identity_violations(&computation);
    assert_eq!(violations.len(), 1);
    assert!(violations[0].message.contains("seed"));
    assert!(violations[0].message.contains("alpha"));
    assert!(violations[0].message.contains("condition"));
}

#[test]
fn corpus_split_conflict_is_reported_even_when_condition_ids_match() {
    let computation = computation(
        facet_identity(Some("C"), Some("D_train")),
        facet_identity(Some("C"), Some("D_eval")),
        vec![
            object("C", ObjectKind::Condition, &[("seed", Value::from("1"))]),
            object(
                "D_train",
                ObjectKind::Corpus,
                &[("split", Value::from("train"))],
            ),
            object(
                "D_eval",
                ObjectKind::Corpus,
                &[("split", Value::from("evaluation"))],
            ),
        ],
        Vec::new(),
    );
    let violations = identity_violations(&computation);
    assert_eq!(violations.len(), 1);
    assert!(violations[0].message.contains("split"));
    assert!(violations[0].message.contains("corpus `D_train`"));
    assert!(violations[0].message.contains("corpus `D_eval`"));
}

#[test]
fn matching_condition_facets_pass() {
    let computation = computation(
        facet_identity(Some("C"), Some("D")),
        facet_identity(Some("C"), Some("D")),
        vec![
            object("C", ObjectKind::Condition, &[("seed", Value::from("1"))]),
            object("D", ObjectKind::Corpus, &[("split", Value::from("holdout"))]),
        ],
        Vec::new(),
    );
    assert!(identity_violations(&computation).is_empty());
}

#[test]
fn condition_aliases_of_the_same_object_are_equal() {
    let computation = computation(
        facet_identity(Some("c1"), None),
        facet_identity(Some("c2"), None),
        vec![object(
            "C",
            ObjectKind::Condition,
            &[("seed", Value::from("1"))],
        )],
        vec![input("c1", "C"), input("c2", "C")],
    );
    assert!(identity_violations(&computation).is_empty());
}

#[test]
fn missing_facets_stay_unknown() {
    let computation = computation(
        facet_identity(Some("C"), Some("D_known")),
        facet_identity(Some("C"), Some("D_unknown")),
        vec![
            object("C", ObjectKind::Condition, &[("seed", Value::from("1"))]),
            object(
                "D_known",
                ObjectKind::Corpus,
                &[("split", Value::from("train"))],
            ),
            object("D_unknown", ObjectKind::Corpus, &[]),
        ],
        Vec::new(),
    );
    assert!(identity_violations(&computation).is_empty());
}

#[test]
fn a_formula_declares_whether_its_operands_are_the_same_quantity() {
    // 同一条冲突边：公式声明 same_quantity 就进入身份检查。
    let mut declared = comparison(Some("t1"), Some("f1"), Some("t2"), Some("f1"));
    declared.meta.insert(
        "formula_sources".to_string(),
        serde_json::json!(["formula user_same<u>(x: u, y: u) -> u same_quantity = x"]),
    );
    declared.nodes[2].op = "atlas.user_same".to_string();
    assert_eq!(identity_violations(&declared).len(), 1);

    // 不声明就不猜：同一张图不报身份违规。
    let mut silent = comparison(Some("t1"), Some("f1"), Some("t2"), Some("f1"));
    silent.meta.insert(
        "formula_sources".to_string(),
        serde_json::json!(["formula user_same<u>(x: u, y: u) -> u = x"]),
    );
    silent.nodes[2].op = "atlas.user_same".to_string();
    assert!(identity_violations(&silent).is_empty());
}
