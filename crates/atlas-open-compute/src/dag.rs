//! Validated exact-rational DAG execution with per-node receipts.

use std::collections::HashMap;

use serde_json::{Map, Value};

use crate::contract::{ComputeRequest, ComputeResult, ComputeStatus};
use crate::rational::{parse, wire};

#[derive(Debug)]
struct Node {
    id: String,
    op: String,
    args: Vec<String>,
    value: Option<Value>,
}

/// 本能力的算术数值域：精确有理数（`num_rational::BigRational`），不是 f64。
pub const NUMERIC_DOMAIN: &str = "exact_rational";

/// 公式库关系：DAG 的算术实现是**独立参照**，不是 `atlas-formula` 的生产方。
///
/// `atlas-formula` 的 `add` / `sub`（`crates/atlas-formula/formulas/structural.atlas`）
/// 是单位多态的量纲公式，值域为 f64；本 DAG 的同名 operation 在 `BigRational` 上精确
/// 运算，例如 `1/10 + 2/10` 精确给出 `3/10`，而 f64 给出 `0.30000000000000004`。
/// 两条路径同代数、不同数值域，所以显式声明 `independent_reference`，不记
/// `formula_bindings`（不冒充公式绑定）。
pub const FORMULA_RELATIONS: [(&str, &str); 2] = [
    ("add", "independent_reference"),
    ("sub", "independent_reference"),
];

fn issue(request: &ComputeRequest, kind: &str, message: impl Into<String>) -> ComputeResult {
    request.issue("atlas.structural.dag", ComputeStatus::Error, kind, message)
}

/// Execute a validated exact-rational DAG: topological order, per-node receipts, and named rejection of cycles, duplicate ids and division by zero.
pub fn execute(request: &ComputeRequest) -> ComputeResult {
    let nodes_value = match request.inputs.get("nodes") {
        Some(Value::Array(nodes)) => nodes,
        _ => {
            return request.issue(
                "atlas.structural.dag",
                ComputeStatus::NeedsInput,
                "invalid_input",
                "nodes and outputs are required",
            )
        }
    };
    let outputs = match request.inputs.get("outputs") {
        Some(Value::Array(outputs)) => outputs,
        _ => {
            return request.issue(
                "atlas.structural.dag",
                ComputeStatus::NeedsInput,
                "invalid_input",
                "nodes and outputs are required",
            )
        }
    };

    let mut nodes: Vec<Node> = Vec::with_capacity(nodes_value.len());
    let mut index: HashMap<String, usize> = HashMap::with_capacity(nodes_value.len());
    for raw in nodes_value {
        let object = match raw.as_object() {
            Some(object) => object,
            None => return issue(request, "invalid_node", "every node must be an object"),
        };
        let id = match object.get("id").and_then(Value::as_str) {
            Some(id) => id.to_string(),
            None => return issue(request, "invalid_node", "every node needs a string id"),
        };
        if index.contains_key(&id) {
            return issue(request, "duplicate_node", id);
        }
        let op = match object.get("op").and_then(Value::as_str) {
            Some(op) => op.to_string(),
            None => {
                return issue(
                    request,
                    "invalid_node",
                    format!("node {id} needs a string op"),
                )
            }
        };
        let args = match object.get("args") {
            None => Vec::new(),
            Some(Value::Array(args)) => {
                let mut parsed = Vec::with_capacity(args.len());
                for arg in args {
                    match arg.as_str() {
                        Some(arg) => parsed.push(arg.to_string()),
                        None => {
                            return issue(
                                request,
                                "invalid_node",
                                format!("node {id} arguments must be strings"),
                            )
                        }
                    }
                }
                parsed
            }
            _ => {
                return issue(
                    request,
                    "invalid_node",
                    format!("node {id} args must be an array"),
                )
            }
        };
        index.insert(id.clone(), nodes.len());
        nodes.push(Node {
            id,
            op,
            args,
            value: object.get("value").cloned(),
        });
    }

    for node in &nodes {
        for arg in &node.args {
            if !index.contains_key(arg) {
                return issue(request, "unknown_input", arg);
            }
        }
    }
    let mut output_names = Vec::with_capacity(outputs.len());
    for output in outputs {
        match output.as_str() {
            Some(output) if index.contains_key(output) => output_names.push(output.to_string()),
            Some(output) => return issue(request, "unknown_output", output),
            None => return issue(request, "unknown_output", "outputs must be strings"),
        }
    }

    let mut state = vec![0u8; nodes.len()];
    let mut order = Vec::with_capacity(nodes.len());
    for start in 0..nodes.len() {
        if state[start] != 0 {
            continue;
        }
        state[start] = 1;
        let mut stack = vec![(start, 0usize)];
        while let Some((current, next_arg)) = stack.last_mut() {
            let node = &nodes[*current];
            if *next_arg < node.args.len() {
                let arg = &node.args[*next_arg];
                *next_arg += 1;
                let target = index[arg];
                match state[target] {
                    0 => {
                        state[target] = 1;
                        stack.push((target, 0));
                    }
                    1 => return issue(request, "invalid_dag", "cycle detected"),
                    _ => {}
                }
            } else {
                state[*current] = 2;
                order.push(*current);
                stack.pop();
            }
        }
    }

    let mut values: Vec<Option<num_rational::BigRational>> = vec![None; nodes.len()];
    let mut receipts = Vec::with_capacity(order.len());
    for &current in &order {
        let node = &nodes[current];
        let result = match node.op.as_str() {
            "const" => match &node.value {
                Some(value) => parse(value),
                None => Err("const node requires a value".to_string()),
            },
            "add" | "sub" | "mul" | "div" => {
                if node.args.len() != 2 {
                    Err(format!("{} expects two arguments", node.op))
                } else {
                    let left = match values[index[&node.args[0]]].as_ref() {
                        Some(value) => value,
                        None => return issue(request, "execution_failure", "missing left operand"),
                    };
                    let right = match values[index[&node.args[1]]].as_ref() {
                        Some(value) => value,
                        None => {
                            return issue(request, "execution_failure", "missing right operand")
                        }
                    };
                    match node.op.as_str() {
                        "add" => Ok(left + right),
                        "sub" => Ok(left - right),
                        "mul" => Ok(left * right),
                        "div"
                            if right
                                == &num_rational::BigRational::from_integer(
                                    num_bigint::BigInt::from(0),
                                ) =>
                        {
                            Err("division by zero".to_string())
                        }
                        "div" => Ok(left / right),
                        _ => unreachable!(),
                    }
                }
            }
            other => Err(format!("unknown structural operator {other:?}")),
        };
        let value = match result {
            Ok(value) => value,
            Err(message) => {
                let mut failure = issue(request, "execution_failure", message);
                failure.issues[0]
                    .details
                    .insert("node".to_string(), Value::String(node.id.clone()));
                return failure;
            }
        };
        values[current] = Some(value.clone());
        let mut receipt = Map::new();
        receipt.insert("node".to_string(), Value::String(node.id.clone()));
        receipt.insert("op".to_string(), Value::String(node.op.clone()));
        receipt.insert("value".to_string(), Value::String(wire(&value)));
        receipts.push(Value::Object(receipt));
    }

    let mut result_values = Map::new();
    for output in output_names {
        let current = index[&output];
        let value = match values[current].as_ref() {
            Some(value) => value,
            None => return issue(request, "execution_failure", "missing output value"),
        };
        result_values.insert(output, Value::String(wire(value)));
    }
    let mut value = Map::new();
    value.insert("values".to_string(), Value::Object(result_values));
    let mut provenance = request.provenance.clone();
    provenance.insert("backend".to_string(), Value::String("rust".to_string()));
    provenance.insert(
        "numeric_domain".to_string(),
        Value::String(NUMERIC_DOMAIN.to_string()),
    );
    provenance.insert(
        "formula_relations".to_string(),
        Value::Object(
            FORMULA_RELATIONS
                .iter()
                .map(|(operation, relation)| {
                    (operation.to_string(), Value::String(relation.to_string()))
                })
                .collect(),
        ),
    );
    provenance.insert(
        "topological_order".to_string(),
        Value::Array(
            order
                .iter()
                .map(|current| Value::String(nodes[*current].id.clone()))
                .collect(),
        ),
    );
    provenance.insert("receipts".to_string(), Value::Array(receipts));
    ComputeResult {
        request_id: request.id.clone(),
        provider_id: "atlas.structural.dag".to_string(),
        capability: request.capability.clone(),
        status: ComputeStatus::Ready,
        value: Some(Value::Object(value)),
        evidence_level: "P0".to_string(),
        provenance,
        issues: Vec::new(),
    }
}

#[cfg(test)]
mod tests;
