//! 分片派发（`atlas.computation_shard/1`）：把待外部执行的子图切成可独立执行的分片。
//!
//! 整包派发（[`crate::dispatch`]）回答「把哪些节点交给外部」；分片派发回答
//! 「交给外部时，怎么把待执行节点切成几片、每片自己跑」。一个分片只带：
//!
//! - **子图节点**：这片负责的 `needs_backend` 节点（互不重叠，并集覆盖全部
//!   待执行节点）；
//! - **`resolved_inputs`**：这些节点真正依赖、且已由内部求值出的输入 / 中间值；
//! - **子输出**：落在这片节点上的声明输出（派发时给出完整声明，身份不裁剪）。
//!
//! 计算包本身仍是完整的 `atlas.computation/2`：分片不复制、不裁剪算术，只是
//! 给外部执行器一个「这段你可以直接跑」的边界说明。
//!
//! # 切法
//!
//! 按「只连 `needs_backend ↔ needs_backend` 依赖」的无向连通分量切：同一分量
//! 里的节点可能互相依赖，必须一起执行；不同分量之间没有待执行依赖，因此
//! **片间不存在未解析依赖**。分量按最小节点 id 排序后编号（`shard.1`…），
//! 同一份派发永远切出同一份计划。
//!
//! # 合并
//!
//! [`merge_shards`] 逐片校验（schema、回显的计算包 id、逐输出身份）+ 逐输出
//! 合并，并把每片的 backend / 耗时 / evaluator 记进 `meta` 与 `provenance`。
//! 片与片、内与外的规则与整包 [`crate::dispatch::merge`] 一致：
//!
//! - 内外都 `ok` 且一致 → 保留内部值（外部是复核）；
//! - 内外都 `ok` 但不一致 → 该输出记 `error`，不静默采信任何一方；
//! - 内部非 `ok`、外部 `ok` → 采用外部值；
//! - 两侧都非 `ok` → 保留更具体原因（`error` > `needs_backend` > `missing`）；
//! - 某片缺结果、或结果缺这条输出 → 该输出记 `error` 并指名缺哪条，**不会
//!   因为其它片成功了就静默通过**；
//! - 整包状态始终由逐输出状态重新推出（[`crate::ComputationResult::status_of`]）。
//!
//! 分片回传**越界**（回传不属于本片的输出、发明输出）是协议破口，直接 `Err`；
//! 缺输出 / 不一致是「结果不合格」，记 `error` 而不是丢片。

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::contract::{Computation, ComputationOutput, ComputationResult};
use crate::dispatch::{ComputationDispatch, DispatchProvenance, DispatchShard, ResolvedValue};
use crate::SCHEMA_COMPUTATION_SHARD;

mod merge;
pub use merge::merge_shards;

/// 分片计划里的一项：哪片、装哪些节点、这片负责哪些子输出。
///
/// 与 [`DispatchShard`] 同形，另外补上「子输出 id」：外部的消费方拿到分片包
/// 时，既要知道跑哪些节点，也要知道该为哪些测量身份回传结果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ShardSpec {
    /// 分片 id；`shard.1` 起，按最小节点 id 排序后编号。
    pub id: String,
    /// 分片内的节点 id（升序）。
    pub nodes: Vec<String>,
    /// 分片内出现的算子（去重升序）。
    pub ops: Vec<String>,
    /// 落在这片节点上的声明输出 id（升序）；可能为空（只做中间量的片）。
    #[serde(default)]
    pub outputs: Vec<String>,
    /// 直接被这些节点消费、且已由内部算出的上游值：node → port → value/unit。
    #[serde(default)]
    pub resolved_inputs: BTreeMap<String, BTreeMap<String, ResolvedValue>>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

impl ShardSpec {
    /// 由派发包里的分片形状转换；子输出由计划另行补齐。
    fn from_dispatch_shard(shard: DispatchShard) -> Self {
        Self {
            id: shard.id,
            nodes: shard.nodes,
            ops: shard.ops,
            outputs: Vec::new(),
            resolved_inputs: shard.resolved_inputs,
            meta: shard.meta,
        }
    }
}

/// 一次分片计划的完整结果。
///
/// `shards` 是确定的：同一份派发（同一组 `needs_backend` + 已解值）永远切出
/// 同一份计划；`needs_backend` 是计划覆盖的待执行节点全集（升序），可供调用方
/// 直接核对覆盖率。
#[derive(Debug, Clone, PartialEq)]
pub struct ShardPlan {
    /// 计算包 id（回显）。
    pub computation: String,
    /// 分片列表（按 id 升序）。
    pub shards: Vec<ShardSpec>,
    /// 计划覆盖的待执行节点（升序）；等于各片 `nodes` 的并集。
    pub needs_backend: Vec<String>,
}

/// `atlas.computation_shard/1`：交给外部执行器的一片算术。
///
/// 计算包本身是完整的 `/2`（不裁剪）；分片只是「这段由你跑」的边界。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ComputationShard {
    /// schema 标识（必须是 `atlas.computation_shard/1`）。
    pub schema: String,
    /// 完整算术包（原样，不裁剪）。
    pub computation: Computation,
    /// 本片的子图 + 需要的已解输入 + 子输出 id。
    pub shard: ShardSpec,
    /// 本片负责的子输出声明（身份逐字段完整，供外部回显）。
    #[serde(default)]
    pub outputs: Vec<ComputationOutput>,
    /// 派发溯源（含分片在计划里的位置）。
    #[serde(default)]
    pub provenance: DispatchProvenance,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 一个分片的外部执行结果。
///
/// `result` 是外部回传的 `atlas.computation_result/2`，它**只需要**覆盖本片的
/// 子输出；多回传本片之外的输出是越界（[`merge_shards`] 直接拒绝）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShardOutcome {
    /// 执行这片的后端 id。
    pub backend: String,
    /// 回传的是哪个分片。
    pub shard_id: String,
    /// 外部结果。
    pub result: ComputationResult,
    /// 外部自报耗时（毫秒）；与结果里的 `provenance.elapsed_ms` 二选一。
    #[serde(default)]
    pub elapsed_ms: Option<u64>,
}

// ---------------------------------------------------------------------------
// 计划
// ---------------------------------------------------------------------------

/// 把派发包切成可独立执行的分片计划。
///
/// 切法见模块文档；任何结构不自洽（派发包违规、分片覆盖不全 / 重叠、
/// 片间存在未解析依赖）都返回 `Err`，不猜一个计划出来。
pub fn shard(dispatch: &ComputationDispatch) -> Result<ShardPlan, String> {
    if dispatch.schema != crate::SCHEMA_COMPUTATION_DISPATCH {
        return Err(format!(
            "派发的 schema 是 `{}`，不是 `{}`；分片只能在整包派发上切",
            dispatch.schema,
            crate::SCHEMA_COMPUTATION_DISPATCH
        ));
    }
    let violations = dispatch.violations();
    if !violations.is_empty() {
        return Err(format!("派发包不合格，拒绝切分：{}", violations.join("；")));
    }

    let computation = &dispatch.computation;
    let nodes: BTreeMap<&str, &crate::contract::ComputationNode> = computation
        .nodes
        .iter()
        .map(|node| (node.id.as_str(), node))
        .collect();
    let needs: BTreeSet<&str> = dispatch
        .needs_backend
        .iter()
        .map(|item| item.node.as_str())
        .collect();
    let mut needs_sorted: Vec<String> = needs.iter().map(|id| (*id).to_string()).collect();
    needs_sorted.sort();

    if needs.is_empty() {
        if !dispatch.shards.is_empty() {
            return Err(format!(
                "派发没有 needs_backend 节点，却登记了 {} 个分片；没有待执行节点就不该有分片",
                dispatch.shards.len()
            ));
        }
        return Ok(ShardPlan {
            computation: computation.id.clone(),
            shards: Vec::new(),
            needs_backend: Vec::new(),
        });
    }

    // 派发包自带的分片是权威计划（外部看到的就是它）；手写 / 旧派发没带分片时
    // 按同一算法确定性地重算一份，两条路径共用同一套覆盖与依赖校验。
    let mut specs: Vec<ShardSpec> = if dispatch.shards.is_empty() {
        crate::dispatch::build_shards(computation, &dispatch.needs_backend, &dispatch.resolved)
            .into_iter()
            .map(ShardSpec::from_dispatch_shard)
            .collect()
    } else {
        dispatch
            .shards
            .iter()
            .cloned()
            .map(ShardSpec::from_dispatch_shard)
            .collect()
    };
    specs.sort_by(|left, right| left.id.cmp(&right.id));

    // 覆盖：每个待执行节点恰好属于一片。
    let mut covered: BTreeSet<&str> = BTreeSet::new();
    for spec in &specs {
        if spec.nodes.is_empty() {
            return Err(format!("分片 `{}` 没有节点；空分片没有消费方", spec.id));
        }
        for id in &spec.nodes {
            if !needs.contains(id.as_str()) {
                return Err(format!(
                    "分片 `{}` 含节点 `{id}`，但它不在 needs_backend 里；分片只装待执行节点",
                    spec.id
                ));
            }
            if !covered.insert(id.as_str()) {
                return Err(format!(
                    "节点 `{id}` 同时出现在多个分片里；分片节点必须互不重叠"
                ));
            }
        }
    }
    let uncovered: Vec<&str> = needs.difference(&covered).copied().collect();
    if !uncovered.is_empty() {
        return Err(format!(
            "待执行节点 {} 没有被任何分片覆盖；分片并集必须覆盖全部 needs_backend 节点",
            uncovered.join(", ")
        ));
    }

    // 依赖：片内互相依赖可以；片外依赖必须已经由内部算完（在 resolved 里）。
    // 待执行节点跨片依赖就是「片间未解析依赖」，直接拒绝——分片不能靠执行顺序
    // 互相补值，否则失败一片就会让另一片拿着残缺输入继续算。
    for spec in &specs {
        for id in &spec.nodes {
            let Some(node) = nodes.get(id.as_str()) else {
                return Err(format!(
                    "分片 `{}` 含未声明节点 `{id}`；分片节点必须 ground",
                    spec.id
                ));
            };
            for arg in &node.args {
                let Some(dependency) = arg.node.as_deref() else {
                    continue;
                };
                if dependency.trim().is_empty() || spec.nodes.iter().any(|item| item == dependency) {
                    continue;
                }
                if needs.contains(dependency) {
                    return Err(format!(
                        "片间存在未解析依赖：分片 `{}` 的节点 `{id}` 依赖待执行节点 `{dependency}`，它不在同一片",
                        spec.id
                    ));
                }
                if !dispatch.resolved.contains_key(dependency) {
                    return Err(format!(
                        "分片 `{}` 的节点 `{id}` 依赖节点 `{dependency}`：既不在片内，也没有内部已解值；片内不允许未解析依赖",
                        spec.id
                    ));
                }
                let available = spec
                    .resolved_inputs
                    .get(dependency)
                    .map(|ports| {
                        arg.output.trim().is_empty() || ports.contains_key(arg.output.as_str())
                    })
                    .unwrap_or(false);
                if !available {
                    return Err(format!(
                        "分片 `{}` 没有带上节点 `{dependency}` 的已解值（端口 `{}`）；外部拿不到就转不了这一片",
                        spec.id,
                        if arg.output.trim().is_empty() {
                            "<唯一端口>"
                        } else {
                            arg.output.as_str()
                        }
                    ));
                }
            }
        }
    }

    // 子输出：落在片内节点上的声明输出。
    for spec in &mut specs {
        spec.outputs = computation
            .outputs
            .iter()
            .filter(|declared| spec.nodes.iter().any(|id| id == &declared.node))
            .map(|declared| declared.id.clone())
            .collect();
    }

    Ok(ShardPlan {
        computation: computation.id.clone(),
        shards: specs,
        needs_backend: needs_sorted,
    })
}

/// 按分片 id 打出一片可执行的包（`atlas.computation_shard/1`）。
pub fn build_shard(dispatch: &ComputationDispatch, shard_id: &str) -> Result<ComputationShard, String> {
    let plan = shard(dispatch)?;
    let index = plan
        .shards
        .iter()
        .position(|spec| spec.id == shard_id)
        .ok_or_else(|| {
            format!(
                "派发里没有分片 `{shard_id}`；可用：{}",
                plan.shards
                    .iter()
                    .map(|spec| spec.id.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })?;
    let spec = plan.shards[index].clone();
    let outputs = dispatch
        .computation
        .outputs
        .iter()
        .filter(|declared| spec.outputs.iter().any(|id| id == &declared.id))
        .cloned()
        .collect::<Vec<_>>();
    let mut meta = Map::new();
    meta.insert("shard".to_string(), Value::String(spec.id.clone()));
    meta.insert("shards_total".to_string(), Value::from(plan.shards.len()));
    meta.insert(
        "needs_backend_total".to_string(),
        Value::from(plan.needs_backend.len()),
    );
    let mut provenance = DispatchProvenance {
        dispatcher: "atlas.compute.shard".to_string(),
        elapsed_ms: dispatch.provenance.elapsed_ms,
        meta: Map::new(),
    };
    provenance.meta.insert(
        "parent".to_string(),
        Value::String(dispatch.provenance.dispatcher.clone()),
    );
    provenance
        .meta
        .insert("shard_index".to_string(), Value::from(index + 1));
    provenance
        .meta
        .insert("shards_total".to_string(), Value::from(plan.shards.len()));
    let packet = ComputationShard {
        schema: SCHEMA_COMPUTATION_SHARD.to_string(),
        computation: dispatch.computation.clone(),
        shard: spec,
        outputs,
        provenance,
        meta,
    };
    let violations = packet.violations();
    if !violations.is_empty() {
        return Err(format!(
            "分片包自检失败（这是 Atlas 的 bug）：{}",
            violations.join("；")
        ));
    }
    Ok(packet)
}

impl ComputationShard {
    /// 校验分片包是否自洽；返回全部违规（空 = 通过）。
    ///
    /// 只查引用与覆盖，不执行任何算术：外部执行器可以先用它确认「我拿到的
    /// 这一段是可以独立跑的」，而不是跑到一半才发现缺上游。
    pub fn violations(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.schema != SCHEMA_COMPUTATION_SHARD {
            out.push(format!(
                "schema 必须是 `{SCHEMA_COMPUTATION_SHARD}`，收到 `{}`",
                self.schema
            ));
        }
        for violation in self.computation.violations() {
            out.push(format!("computation.{violation}"));
        }
        if self.provenance.dispatcher.trim().is_empty() {
            out.push("provenance.dispatcher 为空；分片包必须说明是谁切出来的".to_string());
        }
        if self.shard.id.trim().is_empty() {
            out.push("shard.id 为空；分片必须可定位".to_string());
        }
        if self.shard.nodes.is_empty() {
            out.push("shard.nodes 为空；空分片没有消费方".to_string());
        }
        let nodes: BTreeMap<&str, &crate::contract::ComputationNode> = self
            .computation
            .nodes
            .iter()
            .map(|node| (node.id.as_str(), node))
            .collect();
        let mut in_shard = BTreeSet::new();
        for id in &self.shard.nodes {
            match nodes.get(id.as_str()) {
                None => out.push(format!("shard.nodes 含 `{id}`，但它不是已声明节点")),
                Some(node) => {
                    if !self.shard.ops.iter().any(|op| op == &node.op) {
                        out.push(format!(
                            "shard.ops 缺 `{}`（节点 `{id}` 的算子）；ops 必须与 nodes 对应",
                            node.op
                        ));
                    }
                }
            }
            if !in_shard.insert(id.as_str()) {
                out.push(format!("shard.nodes 含重复 `{id}`；分片节点必须互异"));
            }
        }
        for (upstream, ports) in &self.shard.resolved_inputs {
            match nodes.get(upstream.as_str()) {
                None => out.push(format!("shard.resolved_inputs.`{upstream}` 不是已声明节点")),
                Some(node) => {
                    for port in ports.keys() {
                        if crate::validate::resolve_port(node, port).is_none() {
                            out.push(format!(
                                "shard.resolved_inputs.`{upstream}`.`{port}` 不是该节点的端口"
                            ));
                        }
                    }
                }
            }
            if in_shard.contains(upstream.as_str()) {
                out.push(format!(
                    "shard.resolved_inputs.`{upstream}` 也在本片里；片内值不能同时当成已解输入"
                ));
            }
        }
        let declared: BTreeMap<&str, &ComputationOutput> = self
            .computation
            .outputs
            .iter()
            .map(|output| (output.id.as_str(), output))
            .collect();
        for output in &self.outputs {
            match declared.get(output.id.as_str()) {
                None => out.push(format!(
                    "outputs 含 `{}`，但计算包里没有这条输出声明",
                    output.id
                )),
                Some(declaration) if !in_shard.contains(declaration.node.as_str()) => {
                    out.push(format!(
                        "outputs 含 `{}`，但它落在节点 `{}` 上，不在本片",
                        output.id, declaration.node
                    ));
                }
                _ => {}
            }
        }
        for id in &self.shard.outputs {
            if !self.outputs.iter().any(|output| &output.id == id) {
                out.push(format!(
                    "shard.outputs 含 `{id}`，但 outputs 里没有它的完整声明"
                ));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests;

