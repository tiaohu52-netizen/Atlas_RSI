//! An exact symbolic graph with named symbols, its forward-mode derivative, and its
//! evaluation through this workspace's own exact DAG kernel.
//!
//! The graph is the continuous substrate of the F3 calibration standard: a constant plus
//! one weighted term per wired axis. Derivatives are taken by the sum, product and
//! quotient rules over the graph itself, never by finite differences, so a placebo
//! reading is an exact rational rather than a small float.

use std::collections::BTreeSet;

use atlas_open_compute::{
    parse_rational, wire_rational, ComputeRequest, ComputeResult, ComputeStatus,
};
use num_bigint::BigInt;
use num_rational::BigRational;
use serde_json::{json, Map, Value};

/// One node of the symbolic graph.
#[derive(Debug, Clone, PartialEq)]
pub enum Node {
    /// An exact rational constant.
    Constant(BigRational),
    /// A named knob symbol.
    Symbol(String),
    /// The sum of two nodes.
    Add(usize, usize),
    /// The difference of two nodes.
    Sub(usize, usize),
    /// The product of two nodes.
    Mul(usize, usize),
    /// The quotient of two nodes.
    Div(usize, usize),
}

/// A straight-line graph: nodes are appended and referenced by index.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Graph {
    nodes: Vec<Node>,
}

/// What folding a graph to a constant found.
#[derive(Debug, Clone, PartialEq)]
pub enum Folded {
    /// No symbol is left and the exact value is this.
    Constant(BigRational),
    /// A symbol survives, so the graph has no constant value.
    Symbolic,
}

/// The exact zero.
pub fn zero() -> BigRational {
    BigRational::from_integer(BigInt::from(0))
}

/// The exact one.
pub fn one() -> BigRational {
    BigRational::from_integer(BigInt::from(1))
}

/// The exact rational a text names.
pub fn parse_text(text: &str) -> Result<BigRational, String> {
    parse_rational(&Value::String(text.to_string()))
        .map_err(|error| format!("{text:?} is not an exact rational: {error}"))
}

/// The issues a kernel reply carries, as one line.
pub fn describe_issues(result: &ComputeResult) -> String {
    if result.issues.is_empty() {
        return format!("the kernel answered {:?}", result.status);
    }
    result
        .issues
        .iter()
        .map(|issue| format!("{}: {}", issue.kind, issue.message))
        .collect::<Vec<String>>()
        .join("; ")
}

impl Graph {
    /// An empty graph.
    pub fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    /// Append a constant node and return its index.
    pub fn constant(&mut self, value: BigRational) -> usize {
        self.push(Node::Constant(value))
    }

    /// Append a symbol node and return its index.
    pub fn symbol(&mut self, name: &str) -> usize {
        self.push(Node::Symbol(name.to_string()))
    }

    /// Append a sum node and return its index.
    pub fn add(&mut self, left: usize, right: usize) -> usize {
        self.push(Node::Add(left, right))
    }

    /// Append a difference node and return its index.
    pub fn sub(&mut self, left: usize, right: usize) -> usize {
        self.push(Node::Sub(left, right))
    }

    /// Append a product node and return its index.
    pub fn mul(&mut self, left: usize, right: usize) -> usize {
        self.push(Node::Mul(left, right))
    }

    /// Append a quotient node and return its index.
    pub fn div(&mut self, left: usize, right: usize) -> usize {
        self.push(Node::Div(left, right))
    }

    fn push(&mut self, node: Node) -> usize {
        self.nodes.push(node);
        self.nodes.len() - 1
    }

    /// Every symbol the output structurally depends on.
    pub fn support(&self, output: usize) -> BTreeSet<String> {
        let mut names = BTreeSet::new();
        let mut seen = vec![false; self.nodes.len()];
        let mut stack = vec![output];
        while let Some(index) = stack.pop() {
            if seen[index] {
                continue;
            }
            seen[index] = true;
            match &self.nodes[index] {
                Node::Constant(_) => {}
                Node::Symbol(name) => {
                    names.insert(name.clone());
                }
                Node::Add(left, right)
                | Node::Sub(left, right)
                | Node::Mul(left, right)
                | Node::Div(left, right) => {
                    stack.push(*left);
                    stack.push(*right);
                }
            }
        }
        names
    }

    /// The forward-mode derivative of `output` with respect to `symbol`.
    pub fn derivative(&self, output: usize, symbol: &str) -> (Graph, usize) {
        let mut result = Graph::new();
        let mut derivatives = vec![None; self.nodes.len()];
        let mut values = vec![None; self.nodes.len()];
        let node =
            self.derivative_node(output, symbol, &mut result, &mut derivatives, &mut values);
        (result, node)
    }

    fn derivative_node(
        &self,
        index: usize,
        symbol: &str,
        result: &mut Graph,
        derivatives: &mut Vec<Option<usize>>,
        values: &mut Vec<Option<usize>>,
    ) -> usize {
        if let Some(mapped) = derivatives[index] {
            return mapped;
        }
        let built = match &self.nodes[index] {
            Node::Constant(_) => result.constant(zero()),
            Node::Symbol(name) => result.constant(if name == symbol { one() } else { zero() }),
            Node::Add(left, right) => {
                let left_derivative =
                    self.derivative_node(*left, symbol, result, derivatives, values);
                let right_derivative =
                    self.derivative_node(*right, symbol, result, derivatives, values);
                result.add(left_derivative, right_derivative)
            }
            Node::Sub(left, right) => {
                let left_derivative =
                    self.derivative_node(*left, symbol, result, derivatives, values);
                let right_derivative =
                    self.derivative_node(*right, symbol, result, derivatives, values);
                result.sub(left_derivative, right_derivative)
            }
            Node::Mul(left, right) => {
                let left_derivative =
                    self.derivative_node(*left, symbol, result, derivatives, values);
                let right_derivative =
                    self.derivative_node(*right, symbol, result, derivatives, values);
                let left_value = self.copy_node(*left, result, values);
                let right_value = self.copy_node(*right, result, values);
                let first = result.mul(left_derivative, right_value);
                let second = result.mul(left_value, right_derivative);
                result.add(first, second)
            }
            Node::Div(left, right) => {
                let left_derivative =
                    self.derivative_node(*left, symbol, result, derivatives, values);
                let right_derivative =
                    self.derivative_node(*right, symbol, result, derivatives, values);
                let left_value = self.copy_node(*left, result, values);
                let right_value = self.copy_node(*right, result, values);
                let first = result.mul(left_derivative, right_value);
                let second = result.mul(left_value, right_derivative);
                let numerator = result.sub(first, second);
                let denominator = result.mul(right_value, right_value);
                result.div(numerator, denominator)
            }
        };
        derivatives[index] = Some(built);
        built
    }

    fn copy_node(
        &self,
        index: usize,
        result: &mut Graph,
        values: &mut Vec<Option<usize>>,
    ) -> usize {
        if let Some(mapped) = values[index] {
            return mapped;
        }
        let built = match &self.nodes[index] {
            Node::Constant(value) => result.constant(value.clone()),
            Node::Symbol(name) => result.symbol(name),
            Node::Add(left, right) => {
                let left_value = self.copy_node(*left, result, values);
                let right_value = self.copy_node(*right, result, values);
                result.add(left_value, right_value)
            }
            Node::Sub(left, right) => {
                let left_value = self.copy_node(*left, result, values);
                let right_value = self.copy_node(*right, result, values);
                result.sub(left_value, right_value)
            }
            Node::Mul(left, right) => {
                let left_value = self.copy_node(*left, result, values);
                let right_value = self.copy_node(*right, result, values);
                result.mul(left_value, right_value)
            }
            Node::Div(left, right) => {
                let left_value = self.copy_node(*left, result, values);
                let right_value = self.copy_node(*right, result, values);
                result.div(left_value, right_value)
            }
        };
        values[index] = Some(built);
        built
    }

    /// The graph rooted at `output` with every zero factor folded away, so a derivative
    /// whose value is a constant carries no symbol left for the kernel to refuse.
    pub fn folded(&self, output: usize) -> Result<(Graph, usize), String> {
        let mut result = Graph::new();
        let mut memo = vec![None; self.nodes.len()];
        let node = self.fold_into(output, &mut result, &mut memo)?;
        Ok((result, node))
    }

    fn fold_into(
        &self,
        index: usize,
        result: &mut Graph,
        memo: &mut Vec<Option<usize>>,
    ) -> Result<usize, String> {
        if let Some(mapped) = memo[index] {
            return Ok(mapped);
        }
        let built = match &self.nodes[index] {
            Node::Constant(value) => result.constant(value.clone()),
            Node::Symbol(name) => result.symbol(name),
            Node::Add(left, right) => {
                let left_node = self.fold_into(*left, result, memo)?;
                let right_node = self.fold_into(*right, result, memo)?;
                result.add(left_node, right_node)
            }
            Node::Sub(left, right) => {
                let left_node = self.fold_into(*left, result, memo)?;
                let right_node = self.fold_into(*right, result, memo)?;
                result.sub(left_node, right_node)
            }
            Node::Mul(left, right) => {
                let left_node = self.fold_into(*left, result, memo)?;
                let right_node = self.fold_into(*right, result, memo)?;
                let left_zero = result.constant_value(left_node) == Some(zero());
                let right_zero = result.constant_value(right_node) == Some(zero());
                if left_zero || right_zero {
                    result.constant(zero())
                } else {
                    result.mul(left_node, right_node)
                }
            }
            Node::Div(left, right) => {
                let left_node = self.fold_into(*left, result, memo)?;
                let right_node = self.fold_into(*right, result, memo)?;
                if result.constant_value(right_node) == Some(zero()) {
                    return Err(format!("node {index} divides by the exact zero"));
                }
                result.div(left_node, right_node)
            }
        };
        memo[index] = Some(built);
        Ok(built)
    }

    /// The exact value of a node that is a constant.
    fn constant_value(&self, index: usize) -> Option<BigRational> {
        match &self.nodes[index] {
            Node::Constant(value) => Some(value.clone()),
            _ => None,
        }
    }

    /// Fold the graph rooted at `output` to a constant when it has one.
    pub fn fold(&self, output: usize) -> Result<Folded, String> {
        let mut memo: Vec<Option<Result<Folded, String>>> = vec![None; self.nodes.len()];
        self.fold_node(output, &mut memo)
    }

    fn fold_node(
        &self,
        index: usize,
        memo: &mut Vec<Option<Result<Folded, String>>>,
    ) -> Result<Folded, String> {
        if let Some(cached) = &memo[index] {
            return cached.clone();
        }
        let folded = match &self.nodes[index] {
            Node::Constant(value) => Ok(Folded::Constant(value.clone())),
            Node::Symbol(_) => Ok(Folded::Symbolic),
            Node::Add(left, right) => {
                let left_folded = self.fold_node(*left, memo)?;
                let right_folded = self.fold_node(*right, memo)?;
                match (left_folded, right_folded) {
                    (Folded::Constant(a), Folded::Constant(b)) => Ok(Folded::Constant(a + b)),
                    _ => Ok(Folded::Symbolic),
                }
            }
            Node::Sub(left, right) => {
                let left_folded = self.fold_node(*left, memo)?;
                let right_folded = self.fold_node(*right, memo)?;
                match (left_folded, right_folded) {
                    (Folded::Constant(a), Folded::Constant(b)) => Ok(Folded::Constant(a - b)),
                    _ => Ok(Folded::Symbolic),
                }
            }
            Node::Mul(left, right) => {
                let left_folded = self.fold_node(*left, memo)?;
                let right_folded = self.fold_node(*right, memo)?;
                match (left_folded, right_folded) {
                    (Folded::Constant(a), _) if a == zero() => Ok(Folded::Constant(zero())),
                    (_, Folded::Constant(b)) if b == zero() => Ok(Folded::Constant(zero())),
                    (Folded::Constant(a), Folded::Constant(b)) => Ok(Folded::Constant(a * b)),
                    _ => Ok(Folded::Symbolic),
                }
            }
            Node::Div(left, right) => {
                let left_folded = self.fold_node(*left, memo)?;
                let right_folded = self.fold_node(*right, memo)?;
                match (left_folded, right_folded) {
                    (_, Folded::Constant(b)) if b == zero() => {
                        Err(format!("node {index} divides by the exact zero"))
                    }
                    (Folded::Constant(a), Folded::Constant(b)) => Ok(Folded::Constant(a / b)),
                    _ => Ok(Folded::Symbolic),
                }
            }
        };
        memo[index] = Some(folded.clone());
        folded
    }

    /// Evaluate a symbol-free graph through this workspace's exact DAG kernel.
    pub fn evaluate(&self, output: usize) -> Result<BigRational, String> {
        if !self.support(output).is_empty() {
            return Err(format!("graph node {output} still carries a symbol"));
        }
        let mut reachable = Vec::new();
        let mut seen = vec![false; self.nodes.len()];
        let mut stack = vec![output];
        while let Some(index) = stack.pop() {
            if seen[index] {
                continue;
            }
            seen[index] = true;
            reachable.push(index);
            match &self.nodes[index] {
                Node::Constant(_) | Node::Symbol(_) => {}
                Node::Add(left, right)
                | Node::Sub(left, right)
                | Node::Mul(left, right)
                | Node::Div(left, right) => {
                    stack.push(*left);
                    stack.push(*right);
                }
            }
        }
        let mut nodes = Vec::new();
        for index in &reachable {
            let id = format!("n{index}");
            let node = match &self.nodes[*index] {
                Node::Constant(value) => {
                    json!({"id": id, "op": "const", "value": wire_rational(value)})
                }
                Node::Symbol(name) => return Err(format!("symbol {name} reached the kernel")),
                Node::Add(left, right) => {
                    json!({"id": id, "op": "add", "args": [format!("n{left}"), format!("n{right}")]})
                }
                Node::Sub(left, right) => {
                    json!({"id": id, "op": "sub", "args": [format!("n{left}"), format!("n{right}")]})
                }
                Node::Mul(left, right) => {
                    json!({"id": id, "op": "mul", "args": [format!("n{left}"), format!("n{right}")]})
                }
                Node::Div(left, right) => {
                    json!({"id": id, "op": "div", "args": [format!("n{left}"), format!("n{right}")]})
                }
            };
            nodes.push(node);
        }
        let mut inputs = Map::new();
        inputs.insert("nodes".to_string(), Value::Array(nodes));
        inputs.insert("outputs".to_string(), json!([format!("n{output}")]));
        let request = ComputeRequest {
            id: "atlas.instrument.recompute".to_string(),
            capability: "dag.execute".to_string(),
            inputs,
            params: Map::new(),
            provenance: Map::new(),
        };
        let result = atlas_open_compute::dag::execute(&request);
        if result.status != ComputeStatus::Ready {
            return Err(describe_issues(&result));
        }
        let value = result
            .value
            .ok_or_else(|| "the dag kernel returned no value".to_string())?;
        let text = value
            .get("values")
            .and_then(|values| values.get(format!("n{output}")))
            .ok_or_else(|| format!("the dag kernel returned no value for node n{output}"))?;
        parse_rational(text)
    }
}
