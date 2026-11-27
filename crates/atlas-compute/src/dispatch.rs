//! 整包派发与内外合并（`atlas.computation_dispatch/2`）。
//!
//! 算术层真正端到端可用，需要一个明确的交换契约：Atlas 把**整包**
//! `atlas.computation/2` 交给外部执行器，而不是逐条 quantity 请求；同时把
//! 内部已经算出的节点值放进 `resolved`，让外部可以直接消费上游，不必重算。
//!
//! 外部执行器必须回传 `atlas.computation_result/2`，且覆盖计算包里的每一条
//! 输出：算不了的输出写 `needs_backend`，不能省略（省略会让「没回答」看起来
//! 像「没有这个测量」）。
//!
//! 合并规则：
//! - 内部 `ok`、外部也 `ok` → 逐值比对；不一致记 `error`，不静默采信任一方；
//! - 内部非 `ok`、外部 `ok` → 采用外部的值；
//! - 两侧都非 `ok` → 保留更具体的原因（`error` > `needs_backend` > `missing`）；
//! - 最终整包状态仍由逐输出状态推出，不手写。
//!
//! `resolved`、`needs_backend` 与合并后的 provenance 都是可审计的：谁算了哪一段、
//! 哪一段被交出去、哪一段由外部补上，都留痕。

use std::collections::{BTreeMap, BTreeSet};

use atlas_backend::BackendStatus;
use atlas_core::Unit;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::contract::{
    Computation, ComputationResult, EvaluationProvenance, NeedsBackend, OutputResult,
};
use crate::evaluate::Evaluation;
use crate::validate::{port_names, resolve_port};
use crate::SCHEMA_COMPUTATION_DISPATCH;

/// 一个已由内部算出的节点端口值。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResolvedValue {
    /// 真实数值（标量或数组）。
    pub value: Value,
    /// 单位；必须等于节点端口声明的单位。
    pub unit: Unit,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 一个可独立执行的分片。
///
/// 分片只含内部不接的节点，且把已由内部算出的直接上游值放在
/// `resolved_inputs` 里：外部执行器拿到一个分片就能跑，不必自己回溯整包，
/// 也不会重复测量内部已经完成的量。分片之间没有未解析的相互依赖。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DispatchShard {
    /// 分片 id；按最小节点 id 排序后编号，输入顺序不影响结果。
    pub id: String,
    /// 分片内的节点 id（升序）。
    pub nodes: Vec<String>,
    /// 分片内出现的算子（去重升序），供能力选择使用。
    pub ops: Vec<String>,
    /// 直接被这些节点消费的内部已有值：node → port → value/unit。
    #[serde(default)]
    pub resolved_inputs: BTreeMap<String, BTreeMap<String, ResolvedValue>>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 动作请求的裁定权归属。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProposalAuthority {
    /// 谁提出（`atlas` / `user` / `model` / 工具名；开放词表）。
    pub proposer: String,
    /// 需要谁裁定（`user` / `owner` / 具体角色）；空 = 未说明，检定不通过。
    pub requires: String,
}

/// 一个动作 proposal。
///
/// Atlas 只在派发产物里**登记**动作请求：它不执行、不训练、不干预。
/// 没有 `executed` 字段——因为本契约没有「已执行」这个状态；落不落地
/// 是消费方在拿到用户裁定之后的事。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Proposal {
    /// proposal id；在派发产物内唯一。
    pub id: String,
    /// 动作意图（`train` / `intervene` / `judge` / 任意开放名字）。
    pub intent: String,
    /// 相关节点 id；空 = 与算术包无关的纯建议。
    #[serde(default)]
    pub nodes: Vec<String>,
    /// 为什么提出；必须说明依据，不把猜测写成理由。
    pub rationale: String,
    /// 裁定权归属。
    pub authority: ProposalAuthority,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 派发溯源。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DispatchProvenance {
    /// 谁打包的（`atlas.compute`）。
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub dispatcher: String,
    /// 内部求值耗时（毫秒）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elapsed_ms: Option<u64>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// `atlas.computation_dispatch/2`：交给外部执行器的整包算术。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ComputationDispatch {
    /// schema 标识（必须是 `atlas.computation_dispatch/2`）。
    pub schema: String,
    /// 完整算术包（原样，不裁剪）。
    pub computation: Computation,
    /// 内部已算出的节点端口值：node → port → value/unit。
    #[serde(default)]
    pub resolved: BTreeMap<String, BTreeMap<String, ResolvedValue>>,
    /// 内部不接、需要外部执行的节点。
    #[serde(default)]
    pub needs_backend: Vec<NeedsBackend>,
    /// 按连通关系切好的可执行分片；覆盖全部 needs_backend 节点。
    #[serde(default)]
    pub shards: Vec<DispatchShard>,
    /// 动作请求区；只登记 proposal，不执行。
    #[serde(default)]
    pub proposals: Vec<Proposal>,
    /// 派发溯源。
    #[serde(default)]
    pub provenance: DispatchProvenance,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 把内部求值结果打包成派发产物。
pub fn build(computation: &Computation, evaluation: &Evaluation) -> ComputationDispatch {
    let mut resolved: BTreeMap<String, BTreeMap<String, ResolvedValue>> = BTreeMap::new();
    for ((node, port), (value, unit)) in &evaluation.resolved {
        resolved.entry(node.clone()).or_default().insert(
            port.clone(),
            ResolvedValue {
                value: value.clone(),
                unit: unit.clone(),
                meta: evaluation.resolved_meta.get(&(node.clone(), port.clone())).cloned().unwrap_or_default(),
            },
        );
    }
    let needs_backend = evaluation.result.provenance.needs_backend.clone();
    let shards = build_shards(computation, &needs_backend, &resolved);
    ComputationDispatch {
        schema: SCHEMA_COMPUTATION_DISPATCH.to_string(),
        // 派发包必须自包含：输出身份可以省略声明，但外部后端拿到的包里要写全，
        // 否则它读到的单位 / 口径是空的。原始计算包保持不变。
        computation: identity::materialize(computation),
        resolved,
        needs_backend,
        shards,
        proposals: Vec::new(),
        provenance: DispatchProvenance {
            dispatcher: "atlas.compute".to_string(),
            elapsed_ms: evaluation.result.provenance.elapsed_ms,
            meta: Map::new(),
        },
        meta: Map::new(),
    }
}

/// 把缺失节点按无向连通关系切成分片。
///
/// 只连 missing ↔ missing 的依赖：上游已由内部算出的值作为 `resolved_inputs`
/// 预置；因此分片之间没有未解析依赖，可并行执行。
pub(crate) fn build_shards(
    computation: &Computation,
    needs: &[NeedsBackend],
    resolved: &BTreeMap<String, BTreeMap<String, ResolvedValue>>,
) -> Vec<DispatchShard> {
    let missing: BTreeSet<&str> = needs.iter().map(|item| item.node.as_str()).collect();
    let nodes: BTreeMap<&str, &crate::contract::ComputationNode> = computation
        .nodes
        .iter()
        .map(|node| (node.id.as_str(), node))
        .collect();
    let mut adjacency: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for &id in &missing {
        let Some(node) = nodes.get(id) else {
            continue;
        };
        for arg in &node.args {
            if let Some(dependency) = arg.node.as_deref() {
                if missing.contains(dependency) {
                    adjacency.entry(id).or_default().insert(dependency);
                    adjacency.entry(dependency).or_default().insert(id);
                }
            }
        }
    }

    let mut visited: BTreeSet<&str> = BTreeSet::new();
    let mut components: Vec<Vec<&str>> = Vec::new();
    for &start in &missing {
        if visited.contains(start) {
            continue;
        }
        let mut stack = vec![start];
        let mut component = Vec::new();
        while let Some(current) = stack.pop() {
            if !visited.insert(current) {
                continue;
            }
            component.push(current);
            if let Some(neighbours) = adjacency.get(current) {
                stack.extend(neighbours.iter().copied());
            }
        }
        component.sort_unstable();
        components.push(component);
    }
    components.sort_by(|left, right| left[0].cmp(right[0]));

    components
        .into_iter()
        .enumerate()
        .map(|(index, nodes_in_shard)| {
            let mut ops: Vec<String> = nodes_in_shard
                .iter()
                .filter_map(|id| nodes.get(id).map(|node| node.op.clone()))
                .collect();
            ops.sort();
            ops.dedup();
            let mut resolved_inputs: BTreeMap<String, BTreeMap<String, ResolvedValue>> =
                BTreeMap::new();
            for id in &nodes_in_shard {
                let Some(node) = nodes.get(id) else {
                    continue;
                };
                for arg in &node.args {
                    let Some(upstream) = arg.node.as_deref() else {
                        continue;
                    };
                    if missing.contains(upstream) {
                        continue;
                    }
                    let Some(ports) = resolved.get(upstream) else {
                        continue;
                    };
                    let entry = if arg.output.trim().is_empty() {
                        if ports.len() == 1 {
                            ports
                                .iter()
                                .next()
                                .map(|(port, value)| (port.clone(), value.clone()))
                        } else {
                            None
                        }
                    } else {
                        ports
                            .get(&arg.output)
                            .map(|value| (arg.output.clone(), value.clone()))
                    };
                    if let Some((port, value)) = entry {
                        resolved_inputs
                            .entry(upstream.to_string())
                            .or_default()
                            .insert(port, value);
                    }
                }
            }
            DispatchShard {
                id: format!("shard.{}", index + 1),
                nodes: nodes_in_shard.iter().map(|id| (*id).to_string()).collect(),
                ops,
                resolved_inputs,
                meta: Map::new(),
            }
        })
        .collect()
}

impl ComputationDispatch {
    /// 校验派发产物是否自洽；返回全部违规。
    pub fn violations(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.schema != SCHEMA_COMPUTATION_DISPATCH {
            out.push(format!(
                "schema 必须是 `{SCHEMA_COMPUTATION_DISPATCH}`，收到 `{}`",
                self.schema
            ));
        }
        for violation in self.computation.violations() {
            out.push(format!("computation.{violation}"));
        }
        if self.provenance.dispatcher.trim().is_empty() {
            out.push("provenance.dispatcher 为空；派发必须说明是谁打包的".to_string());
        }
        let nodes: BTreeMap<&str, &crate::contract::ComputationNode> = self
            .computation
            .nodes
            .iter()
            .map(|node| (node.id.as_str(), node))
            .collect();

        let mut needs_nodes = BTreeSet::new();
        for (index, item) in self.needs_backend.iter().enumerate() {
            let at = format!("needs_backend[{index}]");
            if item.node.trim().is_empty() {
                out.push(format!("{at}.node 为空；交出去的节点必须可定位"));
            } else if !needs_nodes.insert(item.node.as_str()) {
                out.push(format!(
                    "{at}.node `{}` 重复登记；一个节点只交出去一次",
                    item.node
                ));
            }
            if item.unlock.is_empty() {
                out.push(format!(
                    "{at}.unlock 为空；延迟状态必须写明补什么才能继续，不能只给一句原因"
                ));
            }
            match nodes.get(item.node.as_str()) {
                None => out.push(format!("{at}.node `{}` 不存在；引用必须 ground", item.node)),
                Some(node) => {
                    if item.op != node.op {
                        out.push(format!(
                            "{at}.op `{}` 与节点 `{}` 的 op `{}` 不一致",
                            item.op, node.id, node.op
                        ));
                    }
                    for port in &item.ports {
                        if !node.outputs.iter().any(|declared| declared.name == *port) {
                            out.push(format!(
                                "{at}.ports 含 `{port}`，但节点 `{}` 没有该端口；可用：{}",
                                node.id,
                                port_names(node)
                            ));
                        }
                    }
                }
            }
            if item.reason.trim().is_empty() {
                out.push(format!("{at}.reason 为空；需要后端的节点必须说明原因"));
            }
        }

        for (node_id, ports) in &self.resolved {
            let Some(node) = nodes.get(node_id.as_str()) else {
                out.push(format!(
                    "resolved.`{node_id}` 不存在；只能登记已声明节点的值"
                ));
                continue;
            };
            for (port_name, item) in ports {
                let Some(port) = resolve_port(node, port_name) else {
                    out.push(format!(
                        "resolved.`{node_id}`.`{port_name}` 不是该节点的端口；可用：{}",
                        port_names(node)
                    ));
                    continue;
                };
                if item.unit != port.identity.unit {
                    out.push(format!(
                        "resolved.`{node_id}`.`{port_name}` 的单位 `{}` 与端口 `{}` 不一致",
                        item.unit.as_str(),
                        port.identity.unit.as_str()
                    ));
                }
                if item.value.is_null() {
                    out.push(format!(
                        "resolved.`{node_id}`.`{port_name}` 是 null；没有值就不要登记"
                    ));
                }
            }
        }
        for node_id in &needs_nodes {
            if self.resolved.contains_key(*node_id) {
                out.push(format!(
                    "needs_backend 把 `{node_id}` 交出去，但 resolved 里已有它的值；一个节点不能既算完又待外部执行"
                ));
            }
        }
        check_shards_and_proposals(self, &nodes, &needs_nodes, &mut out);
        for key in self.meta.keys() {
            if key.trim().is_empty() {
                out.push("meta 含空键名；请给出真实键".to_string());
            }
        }
        out
    }
}

/// 分片与 proposal 的结构校验（不触碰模型，只核对引用是否 ground）。
fn check_shards_and_proposals(
    dispatch: &ComputationDispatch,
    nodes: &BTreeMap<&str, &crate::contract::ComputationNode>,
    needs_nodes: &BTreeSet<&str>,
    out: &mut Vec<String>,
) {
    // 分片：id 唯一、节点 ground、全部是待外部执行的节点、无待执行依赖缺失。
    let mut shard_ids = BTreeSet::new();
    for (index, shard) in dispatch.shards.iter().enumerate() {
        let at = format!("shards[{index}]");
        if shard.id.trim().is_empty() {
            out.push(format!("{at}.id 为空；分片必须可定位"));
        } else if !shard_ids.insert(shard.id.as_str()) {
            out.push(format!("{at}.id `{}` 重复；分片 id 必须唯一", shard.id));
        }
        if shard.nodes.is_empty() {
            out.push(format!("{at}.nodes 为空；空分片没有消费方"));
            continue;
        }
        let mut in_shard = BTreeSet::new();
        let mut ops = BTreeSet::new();
        for id in &shard.nodes {
            if needs_nodes.contains(id.as_str()) {
                ops.insert(
                    nodes
                        .get(id.as_str())
                        .map(|node| node.op.as_str())
                        .unwrap_or("?"),
                );
            } else {
                out.push(format!(
                    "{at}.nodes 含 `{id}`，但它不是 needs_backend 里的待执行节点；\
                     分片只装缺失节点"
                ));
            }
            if !in_shard.insert(id.as_str()) {
                out.push(format!("{at}.nodes 含重复 `{id}`；分片节点必须互异"));
            }
        }
        let declared_ops: BTreeSet<&str> = shard.ops.iter().map(String::as_str).collect();
        if declared_ops != ops {
            out.push(format!(
                "{at}.ops 与分片节点实际算子不一致；去了重也必须与 nodes 精确对应"
            ));
        }
        for (upstream, ports) in &shard.resolved_inputs {
            match nodes.get(upstream.as_str()) {
                None => out.push(format!("{at}.resolved_inputs.`{upstream}` 不是已声明节点")),
                Some(node) => {
                    for port in ports.keys() {
                        if resolve_port(node, port).is_none() {
                            out.push(format!(
                                "{at}.resolved_inputs.`{upstream}`.`{port}` 不是该节点的端口"
                            ));
                        }
                    }
                }
            }
            if needs_nodes.contains(upstream.as_str()) {
                out.push(format!(
                    "{at}.resolved_inputs.`{upstream}` 也是待执行节点；分片间不得有未解析依赖"
                ));
            }
        }
    }

    // proposal：id 唯一、nodes ground、authority 完整、依据非空。
    let mut proposal_ids = BTreeSet::new();
    for (index, proposal) in dispatch.proposals.iter().enumerate() {
        let at = format!("proposals[{index}]");
        if proposal.id.trim().is_empty() {
            out.push(format!("{at}.id 为空；proposal 必须可定位"));
        } else if !proposal_ids.insert(proposal.id.as_str()) {
            out.push(format!(
                "{at}.id `{}` 重复；proposal id 必须唯一",
                proposal.id
            ));
        }
        if proposal.authority.proposer.trim().is_empty() {
            out.push(format!("{at}.authority.proposer 为空；必须说明是谁提出的"));
        }
        if proposal.authority.requires.trim().is_empty() {
            out.push(format!(
                "{at}.authority.requires 为空；没有裁定归属的提案不得落地"
            ));
        }
        if proposal.intent.trim().is_empty() {
            out.push(format!("{at}.intent 为空；动作意图必须可读"));
        }
        if proposal.rationale.trim().is_empty() {
            out.push(format!(
                "{at}.rationale 为空；提案必须给出依据，不把猜测写成理由"
            ));
        }
        for id in &proposal.nodes {
            if !nodes.contains_key(id.as_str()) {
                out.push(format!(
                    "{at}.nodes 含 `{id}`，但它不是已声明节点；提案不得引虚拟节点"
                ));
            }
        }
    }
}

fn context_known(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Array(items) => items.iter().all(context_known),
        Value::Object(items) => items.values().all(context_known),
        _ => true,
    }
}

pub(crate) fn external_context_state(ours: &OutputResult, other: &OutputResult) -> Option<&'static str> {
    match (ours.meta.get("measurement_context"), other.meta.get("measurement_context")) {
        (None, None) => None,
        (Some(a), Some(b)) if a == b && a.as_object().is_some_and(|m| !m.is_empty()) && context_known(a) => None,
        (Some(a), Some(b)) if a != b => Some("different"),
        _ => Some("missing_or_unknown"),
    }
}

pub(crate) fn external_receipt_verified(
    result: &ComputationResult,
    backend: &str,
    request_digest: &str,
    inputs_digest: &str,
    shard: Option<&str>,
) -> bool {
    let Some(receipt) = result.provenance.receipt.as_ref() else {
        return false;
    };
    receipt.backend == backend
        && receipt.computation == result.computation
        && receipt.request_digest == request_digest
        && receipt.inputs_digest == inputs_digest
        && receipt.outputs_digest == crate::contract::ExecutionReceipt::outputs_digest(&result.outputs)
        && receipt.shard.as_deref() == shard
        && receipt.violations().is_empty()
}

pub(crate) fn mark_external_execution(meta: &mut Map<String, Value>, other: &OutputResult) {
    if let Some(context) = meta.get_mut("measurement_context").and_then(Value::as_object_mut) {
        context.insert("external_execution".into(), Value::Null);
        if let Some(claim) = other.meta.get("measurement_context") {
            meta.insert("external_measurement_context_claim".into(), claim.clone());
        }
    }
    if !other.meta.is_empty() { meta.insert("external_metadata".into(), Value::Object(other.meta.clone())); }
}


mod merge;
pub use merge::merge;
pub(crate) use merge::{display_shape, rank, shape_agree};


mod identity;

#[cfg(test)]
mod tests;
