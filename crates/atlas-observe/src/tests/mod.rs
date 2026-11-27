//! 集成式单元测试：计划 / 记录 / 闭环 / 状态推导 / 流式状态。
//!
//! 测试数据刻意全部用真正的 JSON 往返（`serde_json::to_value` /
//! `from_value`），因为这里守的是 **wire 契约**：字段改名、默认值变化、
//! open_enum 的 wire 值变化都应该在这里炸出来，而不是等到 Python 侧接不上。
//!
//! 本模块只放公共夹具；用例按主题拆在子模块里（wire 往返 / 计划结构规则 /
//! 闭包与旁路 / 状态推导 / 记录与产物校验）。

mod closure_rules;
mod plan_rules;
mod records;
mod roundtrip;
mod status;

// 用 `pub(crate) use`：子模块靠 `use super::*;` 复用这些名字，私有 `use`
// 不会被 glob 带出去。
pub(crate) use atlas_compute::{NodeArg, ValueIdentity};
pub(crate) use atlas_core::Unit;
pub(crate) use serde_json::{json, Map};

pub(crate) use crate::observation::ObservationRecord;
pub(crate) use crate::plan::{NodeTarget, ObservationNode, ObservationPlan, ObservationPort};
pub(crate) use crate::violation::Violation;

// ---------------------------------------------------------------------------
// 测试夹具
// ---------------------------------------------------------------------------

pub(crate) fn identity(unit: Unit, quantity: Option<&str>) -> ValueIdentity {
    let mut identity = ValueIdentity::bare(unit);
    identity.quantity = quantity.map(str::to_string);
    identity.estimator = "observe.activation_norm".to_string();
    identity
}

pub(crate) fn primary(name: &str, unit: Unit) -> ObservationPort {
    ObservationPort::new(name, identity(unit, None))
}

pub(crate) fn minimal_plan() -> ObservationPlan {
    let mut plan = ObservationPlan::empty("plan-1");
    plan.model = Some("model-1".to_string());
    plan.nodes.push(ObservationNode::l1(
        "attn_norm",
        "observe.activation_norm",
        NodeTarget::new("module", "blocks.0.attn"),
        primary("stats", Unit::Norm),
    ));
    plan
}

pub(crate) fn assert_has_code(items: &[Violation], code: &str) {
    let texts: Vec<String> = items.iter().map(|item| item.render()).collect();
    assert!(
        texts.iter().any(|text| text.contains(&format!("[{code}]"))),
        "期望出现规则 `{code}`，实际：{texts:#?}"
    );
}

pub(crate) fn ok_record(node: &str, port: &str) -> ObservationRecord {
    ObservationRecord::ok(
        node,
        port,
        json!({"mean": 1.0, "norm": 2.0}),
        Unit::Norm,
    )
}

pub(crate) fn two_node_plan(second_port: ObservationPort, link: bool) -> ObservationPlan {
    let mut plan = ObservationPlan::empty("plan-2");
    plan.nodes.push(ObservationNode::l1(
        "upstream",
        "observe.activation_norm",
        NodeTarget::new("module", "blocks.0.attn"),
        primary("stats", Unit::Norm),
    ));
    let mut downstream = ObservationNode::l1(
        "downstream",
        "observe.ratio",
        NodeTarget::new("module", "blocks.0.attn"),
        second_port,
    );
    if link {
        downstream.args.push(NodeArg {
            port: "x".to_string(),
            input: None,
            node: Some("upstream".to_string()),
            object: None,
            output: "stats".to_string(),
            meta: Map::new(),
        });
    }
    plan.nodes.push(downstream);
    plan
}
