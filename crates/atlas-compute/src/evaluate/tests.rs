use super::*;
use crate::contract::{
    Computation, ComputationInput, ComputationNode, ComputationOutput, ComputationProvenance,
    ComputeStatus, NodeArg, NodePort,
};
use atlas_core::Scope;
use serde_json::json;

mod execution;
mod honest_state;
mod numeric;
mod structural;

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

