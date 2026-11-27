//! 图闭包与旁路规则：**这个观测值有消费方吗**。
//!
//! 算术包里「没有消费方的值」是装饰（`graph.orphan_value`），因为算术 DAG 的
//! 每个节点都该被下一步消费。观测包里不能照搬这条：
//!
//! - **primary** 是观测的主值，必须有人接住（下游 `args` 引用，或登记为最终输出）；
//! - **side / event / artifact** 是**合法 sink**：旁路统计、事件信号、落盘附件
//!   天生就不需要下游消费者。报它们孤儿，等于要求「诊断必须被使用」，
//!   那就没人敢写诊断了 —— 而旁路结果合法正是本 crate 存在的理由之一。
//!
//! ## 「登记为最终输出」怎么表达
//!
//! 观测计划没有单独的 `outputs` 列表（观测节点之间大多是并行的，不是算术链）。
//! 所以最终输出用计划 `meta` 里的一项显式登记：
//!
//! ```json
//! { "meta": { "primary_outputs": ["attn_norm", "mlp_norm#stats"] } }
//! ```
//!
//! 每项是 `节点id`（该节点只有一个端口时）或 `节点id#端口名`。没有这项登记时，
//! **只有一个节点的计划**默认把该节点的 primary 当作交付物；多节点计划里
//! 没有下游、也没有登记的 primary 就是孤儿。
//!
//! 这条规则只读计划本身，不访问模型、不需要 GPU，可以在产物门离线跑。
//! 消息统一带**阈值**与**修法**（[`message`] 负责拼前缀）。

use std::collections::BTreeSet;

use serde_json::Value;

use crate::plan::{ObservationNode, ObservationPlan, ObservationPort};

/// 规则 id：primary 端口既没有下游引用，也没有登记为最终输出。
pub const RULE_ORPHAN: &str = "observe.orphan_value";
/// 规则 id：级别与观测来源不符（L1 无 target / L2 有 target 或处于 backward）。
pub const RULE_LEVEL: &str = "observe.level";
/// 规则 id：目标缺失或寻址为空。
pub const RULE_TARGET: &str = "observe.target";
/// 规则 id：采样参数非法（every / window / count）。
pub const RULE_SAMPLING: &str = "observe.sampling";
/// 规则 id：状态声明非法（空 shape / 空 id / retain_graph 阶段不符）。
pub const RULE_STATE: &str = "observe.state";
/// 规则 id：成本声明非法（负数 / 空声明）。
pub const RULE_COST: &str = "observe.cost";
/// 规则 id：transform 模式约束（无 target / 阶段不符 / 写状态）。
pub const RULE_TRANSFORM: &str = "observe.transform";

/// 计划 `meta` 里登记最终输出的键名：`["节点id", "节点id#端口名", ...]`。
pub const META_PRIMARY_OUTPUTS: &str = "primary_outputs";

/// 按 `[rule] message` 拼一条规则消息。
pub fn message(rule: &str, body: impl AsRef<str>) -> String {
    format!("[{rule}] {}", body.as_ref())
}

/// 一条图级违规：规则 id + 可读原因（带阈值与修法）。
///
/// 同时实现 `Serialize`：`atlas check --json` 可以直接透传结构化违规
/// （`{rule, subject, message}`），不必再拆字段。
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ClosureViolation {
    /// 规则 id（`observe.*`）。
    pub rule: &'static str,
    /// 涉及的对象（`节点#端口` 或节点 id）。
    pub subject: String,
    /// 具体原因与修法。
    pub message: String,
}

impl std::fmt::Display for ClosureViolation {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "[{}] {}: {}", self.rule, self.subject, self.message)
    }
}

fn violation(
    rule: &'static str,
    subject: impl Into<String>,
    body: impl AsRef<str>,
) -> ClosureViolation {
    ClosureViolation {
        rule,
        subject: subject.into(),
        message: body.as_ref().to_string(),
    }
}

/// 该端口是否被别的节点的 `args` 引用。
///
/// 引用规则与 [`atlas_compute::NodeArg`] 一致：`arg.node` 指向本节点；
/// `arg.output` 为空时只在该节点恰好一个端口时命中，否则必须精确匹配端口名。
fn consumed_by_downstream(
    node: &ObservationNode,
    port: &ObservationPort,
    nodes: &[&ObservationNode],
) -> bool {
    nodes.iter().any(|consumer| {
        consumer.id != node.id
            && consumer.args.iter().any(|arg| {
                arg.node.as_deref() == Some(node.id.as_str())
                    && if arg.output.trim().is_empty() {
                        node.outputs.len() == 1
                    } else {
                        arg.output == port.name
                    }
            })
    })
}

/// 读出计划 `meta.primary_outputs` 的登记集合 `(节点 id, 端口名)`。
///
/// 端口的三种写法：`"node"`（唯一端口）、`"node#port"`、`"node:port"`。
/// 无法解析的项原样忽略 —— 契约层不因为一句写错的 meta 就拒收整包。
fn registered_primary(plan: &ObservationPlan) -> BTreeSet<(String, String)> {
    let mut out = BTreeSet::new();
    let Some(Value::Array(items)) = plan.meta.get(META_PRIMARY_OUTPUTS) else {
        return out;
    };
    for item in items {
        let Some(text) = item.as_str() else {
            continue;
        };
        let text = text.trim();
        if text.is_empty() {
            continue;
        }
        match text.split_once('#').or_else(|| text.split_once(':')) {
            Some((node, port)) if !node.is_empty() && !port.is_empty() => {
                out.insert((node.to_string(), port.to_string()));
            }
            _ => {
                // 只写节点 id：绑定到该节点的唯一端口（没有则不登记）。
                if let Some(node) = plan.nodes.iter().find(|node| node.id == text) {
                    if let [only] = node.outputs.as_slice() {
                        out.insert((node.id.clone(), only.name.clone()));
                    }
                }
            }
        }
    }
    out
}

/// 图闭包 / 旁路规则；返回空表示没有孤儿主值。
///
/// - primary 端口：既没有被下游 `args` 引用、也没有登记为最终输出 → 孤儿
///   （`observe.orphan_value`）；
/// - side / event / artifact 端口：合法 sink，**永远不报孤儿**；
/// - 未知端口种类：不猜，不报。
///
/// 「登记为最终输出」的口径见模块文档：`meta.primary_outputs` 显式登记，
/// 或整份计划只有一个节点（此时它的 primary 就是交付物）。
///
/// 孤儿不是 `missing`，它不影响 [`ObservationPlan::status_of`] 的状态推导，
/// 只说明「这个主值没人用」。
pub fn closure_violations(plan: &ObservationPlan) -> Vec<ClosureViolation> {
    let nodes: Vec<&ObservationNode> = plan.nodes.iter().collect();
    let registered = registered_primary(plan);
    let single_node_plan = nodes.len() == 1;
    let mut out = Vec::new();
    for node in &nodes {
        for port in &node.outputs {
            if !port.kind.requires_consumer() {
                continue;
            }
            if single_node_plan {
                continue;
            }
            if registered.contains(&(node.id.clone(), port.name.clone())) {
                continue;
            }
            if consumed_by_downstream(node, port, &nodes) {
                continue;
            }
            out.push(violation(
                RULE_ORPHAN,
                format!("{}#{}", node.id, port.name),
                format!(
                    "节点 `{}` 的 primary 端口 `{}` 既没有下游 args 引用，也不在 \
                     `meta.{META_PRIMARY_OUTPUTS}` 里（阈值：下游引用数 ≥ 1 或登记 1 次，当前为 0）；\
                     把下游节点接上，或在该节点写出 `{}#{}`，\
                     或把端口 kind 改为 side / event / artifact（旁路 sink 合法）",
                    node.id, port.name, node.id, port.name
                ),
            ));
        }
    }
    out
}

#[cfg(test)]
mod tests;
