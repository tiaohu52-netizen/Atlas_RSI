//! 区间求解：目标区间与输入区间在同一张算术 DAG 上双向收缩。
//!
//! 与有限域枚举相对，这里不做候选表、不采样：
//!
//! 1. 每个内联数值输入有一个区间；`interval` 绑定给出有限端点，`free` 给出
//!    无界区间，未绑定的输入是声明值的单点。引用输入（语料 / 模型）没有区间，
//!    只能由内建求值器按点读出来。
//! 2. 目标（`eq` ± tolerance / `in_interval`）被译成输出端的约束区间。
//! 3. 每轮先沿拓扑序正向算可达区间（**逐 AST 节点**推导，见 [`ops`]），再把目标交到
//!    输出端；随后逆序做解析反演，把输出区间推回操作数。所有交集只会变窄，收缩到
//!    不动点为止。
//! 4. 反演覆盖两类：可分离（单变量仿射、`c * x`、`x / c`，精确）与**单调但非仿射**
//!    （bisection 可靠收缩，sound & incomplete）。判定不成立时不产出计划：输入保持
//!    原区间并记 `region`，未知 op 记 `needs_backend`，绝不用采样冒充一个值。
//! 5. 一个点解只有当它**由操作数区间推出来**时才报 `point`；仅仅被目标的边界钉住、
//!    而算术本身说不出这个点（例如非线性公式的自由输入）时如实记 `region`——
//!    区间可分析不等于问题可解（不猜）。
//!
//! 结果仍用同一套 `point / interval / region / empty / unknown`：端点有限的
//! 连续解记 `interval`，收不住的无界解记 `region`，目标不相交记 `empty`。
//! 点语义直接复用 [`crate::evaluate::evaluate_node`]，保证点运算只有一份实现。

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use atlas_backend::BackendStatus;
use atlas_core::Unit;
use serde_json::{Map, Number, Value};

use super::interval::Interval;
use super::{derive_status, input_value};

mod ops;
mod report;

use ops::{forward_interval, inverse_plans, literal_interval};
use crate::contract::{Computation, ComputationInput, ComputationNode, NodeArg};
use crate::evaluate::{evaluate_node, topological_order, Env, Failure};
use crate::identity::ComputationObject;
use crate::query::{
    BindingState, Identifiability, Query, QueryBinding, QueryOutput, QueryProvenance, QueryResult,
    SolutionKind,
};

/// 收缩轮数上限：单调收缩必然收敛，这里只防浮点抖动造成的不动点漂移。
const MAX_ITERATIONS: u64 = 64;

/// 求解一次连续查询。
pub fn solve(query: &Query) -> Result<QueryResult, String> {
    let started = Instant::now();
    let mut engine = Engine::new(query)?;
    engine.run();
    let (outputs, dominant) = engine.finalize(query);
    let bindings = engine.binding_states(query);
    let identified = outputs.iter().all(|item| item.kind == SolutionKind::Point)
        && bindings.iter().all(|state| state.identified);
    let status = derive_status(&outputs, &dominant, false, false);
    let mut meta = Map::new();
    meta.insert("iterations".to_string(), Value::from(engine.iterations));
    meta.insert("contractions".to_string(), Value::from(engine.contractions));
    let provenance = QueryProvenance {
        solver: "interval_propagation".to_string(),
        // 一次传播是一个解状态；这不是枚举次数，区间求解不枚举候选。
        assignments_total: 1,
        assignments_evaluated: 1,
        assignments_surviving: u64::from(engine.feasible),
        truncated: false,
        elapsed_ms: Some(started.elapsed().as_millis() as u64),
        free_inputs: engine.free_inputs.clone(),
        meta,
    };
    Ok(QueryResult {
        schema: crate::SCHEMA_QUERY_RESULT.to_string(),
        id: query.id.clone(),
        status,
        outputs,
        identifiability: Identifiability {
            identified,
            bindings,
            free_inputs: engine.free_inputs.clone(),
        },
        provenance,
        meta: Map::new(),
    })
}

/// 节点求值结果：产出端口区间，或记录它为什么拦断。
enum Outcome {
    Port(String, Interval),
    Failed(Failure),
}

/// 传播引擎的完整状态。
struct Engine<'a> {
    computation: &'a Computation,
    formulas: crate::formulas::FormulaLibrary,
    inputs: BTreeMap<&'a str, &'a ComputationInput>,
    objects: BTreeMap<&'a str, &'a ComputationObject>,
    input_index: BTreeMap<&'a str, usize>,
    node_index: BTreeMap<&'a str, usize>,
    order: Vec<usize>,
    input_intervals: Vec<Option<Interval>>,
    ports: Vec<BTreeMap<String, Interval>>,
    /// 只由**操作数**推出来的可达区间（不掺「目标自己给的边界」）。
    ///
    /// 一个端口收成点，可能是算术推出来的（`2*x+1` 在 `x=3` 时就是 7），也可能只是
    /// 目标把无界的可达集切到一个点上（非线性公式 + 自由输入）。前者能报 `point`，
    /// 后者不能——那等于把问题的写法当成答案（不猜）。
    derived: Vec<BTreeMap<String, Interval>>,
    issues: Vec<Option<Failure>>,
    targets: BTreeMap<(usize, String), Interval>,
    free_indices: BTreeSet<usize>,
    free_inputs: Vec<String>,
    feasible: bool,
    empty_reason: Option<String>,
    changes: u64,
    contractions: u64,
    iterations: u64,
}

impl<'a> Engine<'a> {
    fn new(query: &'a Query) -> Result<Self, String> {
        let computation = &query.computation;
        let inputs: BTreeMap<&str, &ComputationInput> = computation
            .inputs
            .iter()
            .map(|input| (input.id.as_str(), input))
            .collect();
        let objects: BTreeMap<&str, &ComputationObject> = computation
            .objects
            .iter()
            .map(|object| (object.id.as_str(), object))
            .collect();
        let input_index: BTreeMap<&str, usize> = computation
            .inputs
            .iter()
            .enumerate()
            .map(|(index, input)| (input.id.as_str(), index))
            .collect();
        let node_index: BTreeMap<&str, usize> = computation
            .nodes
            .iter()
            .enumerate()
            .map(|(index, node)| (node.id.as_str(), index))
            .collect();
        let order = topological_order(computation)?;
        let mut input_intervals: Vec<Option<Interval>> = computation
            .inputs
            .iter()
            .map(|input| match &input.value {
                Some(Value::Number(number)) => number.as_f64().map(Interval::point),
                _ => None,
            })
            .collect();
        let mut free_inputs = Vec::new();
        let mut free_indices = BTreeSet::new();
        for binding in &query.bindings {
            let Some(index) = input_index.get(binding.input()).copied() else {
                continue;
            };
            match binding {
                QueryBinding::Interval { low, high, .. } => {
                    input_intervals[index] = Some(Interval::new(*low, *high));
                }
                QueryBinding::Free { .. } => {
                    free_inputs.push(binding.input().to_string());
                    free_indices.insert(index);
                    if input_intervals[index].is_some() {
                        input_intervals[index] = Some(Interval::unbounded());
                    }
                }
                QueryBinding::Domain { .. } => {}
            }
        }
        let mut targets = BTreeMap::new();
        for target in &query.targets {
            let Some(declared) = computation
                .outputs
                .iter()
                .find(|output| output.id == target.output)
            else {
                continue;
            };
            let Some(port) = computation.output_port(declared) else {
                continue;
            };
            let Some(position) = node_index.get(declared.node.as_str()).copied() else {
                continue;
            };
            // 约束种类与缺字段一律如实报错（`QueryTarget::bounds`）：
            // 过去 `unwrap_or_default()` 把「没声明目标值」解成「等于 0.0」，
            // 未实现的 op 被 `continue` 静默丢掉 —— 两种都会让结果声称满足了
            // 一条根本不存在或被放弃的约束。
            let [low, high] = target.bounds()?;
            let interval = Interval::new(low, high);
            targets
                .entry((position, port.name.clone()))
                .and_modify(|existing: &mut Interval| *existing = existing.intersect(&interval))
                .or_insert(interval);
        }
        Ok(Self {
            computation,
            formulas: computation.formula_library()?,
            inputs,
            objects,
            input_index,
            node_index,
            order,
            input_intervals,
            ports: vec![BTreeMap::new(); computation.nodes.len()],
            derived: vec![BTreeMap::new(); computation.nodes.len()],
            issues: vec![None; computation.nodes.len()],
            targets,
            free_indices,
            free_inputs,
            feasible: true,
            empty_reason: None,
            changes: 0,
            contractions: 0,
            iterations: 0,
        })
    }

    fn run(&mut self) {
        for iteration in 1..=MAX_ITERATIONS {
            self.iterations = iteration;
            self.changes = 0;
            for index in 0..self.order.len() {
                let position = self.order[index];
                self.forward(position);
            }
            self.apply_targets();
            for index in (0..self.order.len()).rev() {
                let position = self.order[index];
                self.backward(position);
            }
            if self.changes == 0 || !self.feasible {
                break;
            }
        }
    }

    /// 正向：从操作数区间算节点输出区间；点操作数直接复用内建求值器。
    fn forward(&mut self, position: usize) {
        if self.issues[position].is_some() {
            return;
        }
        let outcome = {
            let node = &self.computation.nodes[position];
            let intervals: Vec<Option<Interval>> =
                node.args.iter().map(|arg| self.arg_interval(arg)).collect();
            let literal = literal_interval(node, &self.formulas);
            let derived = if literal.is_some() {
                literal.map(Ok)
            } else {
                self.derived_interval(position, &intervals)
            };
            if let Some(result) = derived {
                match result {
                    Ok(interval) => Outcome::Port(node.outputs[0].name.clone(), interval),
                    Err(failure) => Outcome::Failed(failure),
                }
            } else if (crate::op_meta::is_declared(&node.op, &self.formulas)
                || crate::formulas::contains_formula(&self.formulas, &node.op))
                && self.point_ready(node)
            {
                let values = self.point_values();
                // 区间收窄成点后，以实际点值求值；不能继续读输入最初的代表值。
                let point_inputs = self.point_inputs();
                let point_refs: BTreeMap<&str, &ComputationInput> = point_inputs
                    .iter()
                    .map(|input| (input.id.as_str(), input))
                    .collect();
                let env = Env::new(&point_refs, &values, &self.objects, &self.formulas);
                match evaluate_node(node, &env) {
                    Ok((value, _unit)) => match value.as_f64() {
                        Some(number) if number.is_finite() => {
                            Outcome::Port(node.outputs[0].name.clone(), Interval::point(number))
                        }
                        Some(_) => Outcome::Failed(Failure {
                            status: BackendStatus::Error,
                            reason: format!(
                                "节点 `{}` 的结果不是有限数；区间求解无法表示",
                                node.id
                            ),
                        }),
                        None => Outcome::Failed(Failure {
                            status: BackendStatus::Error,
                            reason: format!(
                                "节点 `{}` 的结果不是标量数值；区间求解不支持数组",
                                node.id
                            ),
                        }),
                    },
                    Err(failure) => Outcome::Failed(failure),
                }
            } else if crate::formulas::contains_formula(&self.formulas, &node.op)
                || crate::op_meta::slice_operator(&node.op, &self.formulas).is_some()
            {
                Outcome::Failed(Failure {
                    status: BackendStatus::NeedsBackend,
                    reason: format!(
                        "公式 `{}` 已定义；区间求解器在这一组实参下推不出区间\
                         （秩标量区间需要每条边的区间都齐），需要相应的区间能力",
                        node.op
                    ),
                })
            } else {
                Outcome::Failed(Failure {
                    status: BackendStatus::NeedsBackend,
                    reason: format!(
                        "Atlas 内部求值器没有实现 op `{}`；区间求解不能反演未知语义",
                        node.op
                    ),
                })
            }
        };
        match outcome {
            Outcome::Port(name, interval) => {
                self.merge_port(position, &name, interval);
                self.merge_derived(position, &name, interval);
            }
            Outcome::Failed(failure) => self.issues[position] = Some(failure),
        }
    }

    /// 从 IR 推导这个节点的区间：公式体（含 `@fold=` 变长折叠）逐 AST 节点组合。
    ///
    /// 返回 `None` 表示这里**没有可推导的公式体**（结构读数：语料 / 对象 / 形状事实），
    /// 或某条边的区间还不知道——两种情况都交给点求值路径或 `needs_backend`，不猜。
    fn derived_interval(
        &self,
        position: usize,
        intervals: &[Option<Interval>],
    ) -> Option<Result<Interval, Failure>> {
        let node = &self.computation.nodes[position];
        let call = match ops::call(node, &self.formulas) {
            Ok(call) => call,
            Err(failure) => {
                // 结构读数没有公式体：不是错误，交回点求值；其余（元数不符）如实带出。
                if failure.status == BackendStatus::NeedsBackend {
                    return None;
                }
                return Some(Err(failure));
            }
        };
        if intervals.iter().any(Option::is_none) {
            return None;
        }
        let operands: Vec<Interval> = intervals.iter().filter_map(|item| *item).collect();
        Some(forward_interval(node, &call, &operands, &self.formulas))
    }

    /// 把纯由操作数推出来的像并进 `derived`（只收窄，不判空）。
    fn merge_derived(&mut self, position: usize, name: &str, interval: Interval) {
        let next = match self.derived[position].get(name).copied() {
            Some(current) => current.intersect(&interval),
            None => interval,
        };
        self.derived[position].insert(name.to_string(), next);
    }

    /// 反向：从输出区间解析反演到操作数。
    fn backward(&mut self, position: usize) {
        if self.issues[position].is_some() {
            return;
        }
        let plans: Vec<(usize, Interval)> = {
            let node = &self.computation.nodes[position];
            let Some(port) = node.outputs.first() else {
                return;
            };
            let Some(output) = self.ports[position].get(&port.name).copied() else {
                return;
            };
            if output.is_empty() {
                return;
            }
            // 没有可推导公式体的节点（结构读数）不参与反演：它的值来自产物本身。
            let Ok(call) = ops::call(node, &self.formulas) else {
                return;
            };
            inverse_plans(node, output, &call, |arg| self.arg_interval(arg), &self.formulas)
        };
        for (arg_index, derived) in plans {
            if !self.feasible {
                break;
            }
            self.contract_arg(position, arg_index, derived);
        }
    }

    /// 把目标区间交到输出端。
    fn apply_targets(&mut self) {
        for position in 0..self.computation.nodes.len() {
            if self.issues[position].is_some() {
                continue;
            }
            let entries: Vec<(String, Interval)> = self
                .targets
                .iter()
                .filter(|((index, _), _)| *index == position)
                .map(|((_, name), interval)| (name.clone(), *interval))
                .collect();
            for (name, target) in entries {
                let Some(current) = self.ports[position].get(&name).copied() else {
                    continue;
                };
                let next = current.intersect(&target);
                if next == current {
                    continue;
                }
                self.ports[position].insert(name.clone(), next);
                self.changes += 1;
                if next.is_empty() {
                    self.mark_empty(position, &name, "目标区间与可达区间不相交");
                }
            }
        }
    }

    /// 点求值只在引用已绑定、或数字输入和上游端口已收成有限单点时使用。
    fn point_ready(&self, node: &ComputationNode) -> bool {
        node.args.iter().all(|arg| {
            if arg.object.is_some() {
                // 对象坐标是已声明的真实对象，不参与区间收窄。
                return true;
            }
            if let Some(input) = arg.input.as_deref() {
                let Some(index) = self.input_index.get(input).copied() else {
                    return false;
                };
                let Some(item) = self.inputs.get(input) else {
                    return false;
                };
                match &item.value {
                    Some(Value::Number(_)) => self.input_intervals[index]
                        .is_some_and(|interval| interval.is_point() && interval.low.is_finite()),
                    Some(Value::Array(_)) => !self.free_indices.contains(&index),
                    _ => {
                        !self.free_indices.contains(&index)
                            && (item.uri.is_some() || item.object.is_some())
                    }
                }
            } else {
                self.arg_interval(arg)
                    .map(|interval| interval.is_point())
                    .unwrap_or(false)
            }
        })
    }

    /// 点求值时构造当前输入：收窄的数字用当前区间端点，其余声明原样保留。
    fn point_inputs(&self) -> Vec<ComputationInput> {
        self.computation
            .inputs
            .iter()
            .enumerate()
            .map(|(index, input)| {
                let mut current = input.clone();
                if current.value.as_ref().is_some_and(Value::is_number) {
                    if let Some(interval) = self.input_intervals[index] {
                        if interval.is_point() && interval.low.is_finite() {
                            current.value = Number::from_f64(interval.low).map(Value::Number);
                        }
                    }
                }
                current
            })
            .collect()
    }

    /// 操作数的当前区间：内联输入或上游端口。
    fn arg_interval(&self, arg: &NodeArg) -> Option<Interval> {
        if let Some(input) = arg.input.as_deref() {
            let index = *self.input_index.get(input)?;
            return self.input_intervals[index];
        }
        let node_id = arg.node.as_deref()?;
        let index = *self.node_index.get(node_id)?;
        let ports = &self.ports[index];
        if arg.output.trim().is_empty() {
            (ports.len() == 1)
                .then(|| ports.values().next().copied())
                .flatten()
        } else {
            ports.get(arg.output.as_str()).copied()
        }
    }

    /// 全部点端口的数值表，供内建求值器复用点语义。
    fn point_values(&self) -> BTreeMap<(String, String), (Value, Unit)> {
        let mut values = BTreeMap::new();
        for (position, node) in self.computation.nodes.iter().enumerate() {
            for port in &node.outputs {
                let Some(interval) = self.ports[position].get(&port.name) else {
                    continue;
                };
                if !interval.is_point() || !interval.low.is_finite() {
                    continue;
                }
                let Some(number) = Number::from_f64(interval.low) else {
                    continue;
                };
                values.insert(
                    (node.id.clone(), port.name.clone()),
                    (Value::Number(number), port.identity.unit.clone()),
                );
            }
        }
        values
    }

    fn merge_port(&mut self, position: usize, name: &str, interval: Interval) {
        match self.ports[position].get(name).copied() {
            Some(current) => {
                let next = current.intersect(&interval);
                if next == current {
                    return;
                }
                self.ports[position].insert(name.to_string(), next);
                self.changes += 1;
                if next.is_empty() {
                    self.mark_empty(position, name, "正反向传播的区间不相交");
                }
            }
            None => {
                self.ports[position].insert(name.to_string(), interval);
                self.changes += 1;
                if interval.is_empty() {
                    self.mark_empty(position, name, "正向可达区间为空");
                }
            }
        }
    }

    /// 把反推出的区间交到操作数来源上。
    fn contract_arg(&mut self, position: usize, arg_index: usize, derived: Interval) {
        enum End {
            Input(usize),
            Port(usize, String),
            Missing,
        }
        let end = {
            let arg = &self.computation.nodes[position].args[arg_index];
            if let Some(input) = arg.input.as_deref() {
                match self.input_index.get(input).copied() {
                    Some(index) => End::Input(index),
                    None => End::Missing,
                }
            } else if let Some(node_id) = arg.node.as_deref() {
                match self.node_index.get(node_id).copied() {
                    Some(index) => {
                        let name = if arg.output.trim().is_empty() {
                            self.computation.nodes[index]
                                .outputs
                                .first()
                                .map(|port| port.name.clone())
                        } else {
                            Some(arg.output.clone())
                        };
                        match name {
                            Some(name) => End::Port(index, name),
                            None => End::Missing,
                        }
                    }
                    None => End::Missing,
                }
            } else {
                End::Missing
            }
        };
        match end {
            End::Input(index) => {
                let Some(current) = self.input_intervals[index] else {
                    return;
                };
                let next = current.intersect(&derived);
                if next == current {
                    return;
                }
                self.input_intervals[index] = Some(next);
                self.changes += 1;
                self.contractions += 1;
                if next.is_empty() {
                    let name = self.computation.inputs[index].id.clone();
                    self.feasible = false;
                    if self.empty_reason.is_none() {
                        self.empty_reason = Some(format!(
                            "输入 `{name}` 的可行区间为空：目标与可达范围不相交"
                        ));
                    }
                }
            }
            End::Port(index, name) => self.merge_port(index, &name, derived),
            End::Missing => {}
        }
    }

    fn mark_empty(&mut self, position: usize, name: &str, reason: &str) {
        eprintln!(
            "DEBUG mark_empty node={} port={name} reason={reason}",
            self.computation.nodes[position].id
        );
        self.feasible = false;
        if self.empty_reason.is_none() {
            let node = &self.computation.nodes[position];
            self.empty_reason = Some(format!("节点 `{}` 的端口 `{name}`：{reason}", node.id));
        }
    }

}

#[cfg(test)]
mod tests;
