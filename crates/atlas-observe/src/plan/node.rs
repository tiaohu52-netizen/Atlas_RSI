//! 观测节点 [`ObservationNode`] 及其单节点结构校验。

use std::collections::BTreeSet;

use atlas_compute::{Level, NodeArg};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::defaults::{
    default_capture, default_every, default_mode, default_phase, default_window,
};
use super::enums::{CapturePolicy, ObservationMode, ObservationPhase};
use super::policy::{CostSpec, SamplingPolicy, StateSpec};
use super::port::ObservationPort;
use super::target::NodeTarget;
use super::CODE_ID;
use crate::closure::{
    RULE_COST, RULE_LEVEL, RULE_SAMPLING, RULE_STATE, RULE_TARGET, RULE_TRANSFORM,
};
use crate::violation::Violation;

/// 观测节点：一条「在哪个阶段、对哪个对象、做什么」的声明。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ObservationNode {
    /// 节点 id；在整包内唯一。
    pub id: String,
    /// 观测算子；开放词表（`observe.activation_norm` / 任意）。
    pub op: String,
    /// 级别：L1 原始测量 / L2 派生 / L3 复合 / unknown。
    pub level: Level,
    /// 观测目标；L1 与 transform 必须有。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<NodeTarget>,
    /// 观测模式；默认 `observe`。
    #[serde(default = "default_mode")]
    pub mode: ObservationMode,
    /// 阶段；默认 `forward`。
    #[serde(default = "default_phase")]
    pub phase: ObservationPhase,
    /// 采集 / 保留策略；默认 `stats_only`。
    #[serde(default = "default_capture")]
    pub capture: CapturePolicy,
    /// 每几拍观测一次；默认 1。必须 > 0。
    #[serde(default = "default_every")]
    pub every: u64,
    /// 窗口长度；默认 1。必须 > 0。
    #[serde(default = "default_window")]
    pub window: u64,
    /// 采样策略；不采样时省略。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampling: Option<SamplingPolicy>,
    /// 状态声明；读 / 写流式状态时给出。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<StateSpec>,
    /// 成本声明；省略 = 未声明（不等于免费）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost: Option<CostSpec>,
    /// 输出端口；至少一个。
    #[serde(default)]
    pub outputs: Vec<ObservationPort>,
    /// 操作数绑定；复用 [`atlas_compute::NodeArg`]（引用输入 / 节点 / L0 对象）。
    #[serde(default)]
    pub args: Vec<NodeArg>,
    /// 算子参数（开放）。
    #[serde(default)]
    pub params: Map<String, Value>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

impl ObservationNode {
    /// 最小可用的 L1 观测节点：目标 + 一个 primary 端口，其余取默认值。
    pub fn l1(
        id: impl Into<String>,
        op: impl Into<String>,
        target: NodeTarget,
        port: ObservationPort,
    ) -> Self {
        Self {
            id: id.into(),
            op: op.into(),
            level: Level::L1,
            target: Some(target),
            mode: ObservationMode::Observe,
            phase: ObservationPhase::Forward,
            capture: CapturePolicy::StatsOnly,
            every: 1,
            window: 1,
            sampling: None,
            state: None,
            cost: None,
            outputs: vec![port],
            args: Vec::new(),
            params: Map::new(),
            meta: Map::new(),
        }
    }

    /// 单个节点的结构违规；`at` 是产物里的位置（如 `nodes[0]`）。
    pub fn violations(&self, at: &str) -> Vec<Violation> {
        let mut out = Vec::new();
        if self.id.trim().is_empty() {
            out.push(Violation::new(
                CODE_ID,
                format!("{at}.id"),
                "为空；节点 id 必须非空",
            ));
        }
        if self.op.trim().is_empty() {
            out.push(Violation::new(
                RULE_TARGET,
                format!("{at}.op"),
                "为空；观测节点必须说明观测什么（例如 `observe.activation_norm`）",
            ));
        }
        if let Some(target) = &self.target {
            out.extend(target.violations(&format!("{at}.target")));
        }
        self.level_violations(at, &mut out);
        self.transform_violations(at, &mut out);
        self.port_violations(at, &mut out);
        self.sampling_violations(at, &mut out);
        self.state_violations(at, &mut out);
        self.cost_violations(at, &mut out);
        for (index, arg) in self.args.iter().enumerate() {
            if arg.port.trim().is_empty() {
                out.push(Violation::new(
                    RULE_TARGET,
                    format!("{at}.args[{index}].port"),
                    "为空；操作数必须有角色名",
                ));
            }
        }
        out
    }

    /// 级别纪律：L1 必须有目标、L2 必须离线、retain_graph 只在反向 / 步进。
    fn level_violations(&self, at: &str, out: &mut Vec<Violation>) {
        if self.level == Level::L2 {
            if let Some(target) = &self.target {
                out.push(Violation::new(
                    RULE_LEVEL,
                    at,
                    format!(
                        "（`{}`）声明 L2 却带 target `{}`（阈值：L2 的 target 数为 0）；\
                         L2 必须离线可复算、不得触及真实对象 —— 删掉 target，\
                         或改成 L1（触及模型 / 硬件）或 L3（消费已存在的值）",
                        self.op,
                        target.locator()
                    ),
                ));
            }
            if self.phase == ObservationPhase::Backward {
                out.push(Violation::new(
                    RULE_LEVEL,
                    at,
                    format!(
                        "（`{}`）声明 L2 却在 backward 阶段（阈值：L2 的 phase ≠ backward）；\
                         L2 不读反向图 —— 把 phase 改为 pre / forward / step",
                        self.op
                    ),
                ));
            }
        }
        if self.level == Level::L1 && self.target.is_none() {
            out.push(Violation::new(
                RULE_LEVEL,
                at,
                format!(
                    "（`{}`）声明 L1 却没有 target（阈值：L1 的 target 数为 1）；\
                     原始测量必须触及真实对象 —— 补上 target，或降级为 L2 派生量",
                    self.op
                ),
            ));
        }
        if self.capture == CapturePolicy::RetainGraph
            && !matches!(self.phase, ObservationPhase::Backward | ObservationPhase::Step)
        {
            out.push(Violation::new(
                RULE_STATE,
                format!("{at}.capture"),
                format!(
                    "为 retain_graph，但 phase 为 `{}`（阈值：phase ∈ {{backward, step}}）；\
                     保留计算图只对反向 / 优化步有意义 —— 改 phase 或改 capture",
                    self.phase.as_str()
                ),
            ));
        }
    }

    /// transform 模式：必须有 target、只能在 pre / forward、不得声明 state。
    fn transform_violations(&self, at: &str, out: &mut Vec<Violation>) {
        if self.mode != ObservationMode::Transform {
            return;
        }
        if self.target.is_none() {
            out.push(Violation::new(
                RULE_TRANSFORM,
                at,
                "是 transform 模式却没有 target（阈值：transform 的 target 数为 1）；\
                 改写必须指向真实对象 —— 补上 target，或改为 observe 只读模式",
            ));
        }
        if !matches!(
            self.phase,
            ObservationPhase::Pre | ObservationPhase::Forward
        ) {
            out.push(Violation::new(
                RULE_TRANSFORM,
                format!("{at}.phase"),
                format!(
                    "为 `{}`（阈值：transform 的 phase ∈ {{pre, forward}}）；\
                     改写只允许在 pre / forward 发生 —— 改 phase，或改为 observe 模式",
                    self.phase.as_str()
                ),
            ));
        }
        if let Some(state) = &self.state {
            out.push(Violation::new(
                RULE_TRANSFORM,
                format!("{at}.state"),
                format!(
                    "声明了 state `{}`（阈值：transform 的 state 数为 0）；\
                     transform 只改写当前张量、不得写流式状态 —— 删掉 state，\
                     或把状态写入拆成一个独立的 observe 节点",
                    state.id
                ),
            ));
        }
        for port in &self.outputs {
            let is_state_output = port
                .identity
                .as_ref()
                .and_then(|identity| identity.quantity.as_deref())
                == Some("state")
                || port.name == "state";
            if is_state_output {
                out.push(Violation::new(
                    RULE_TRANSFORM,
                    format!("{at}.outputs.{}", port.name),
                    "被声明为 state 输出（阈值：transform 的 state 输出数为 0）；\
                     改写不得持久化状态 —— 换个端口名 / 删掉该端口，或改为 observe 模式",
                ));
            }
        }
    }

    /// 端口：至少一个、名字唯一、逐个合法。
    fn port_violations(&self, at: &str, out: &mut Vec<Violation>) {
        if self.outputs.is_empty() {
            out.push(Violation::new(
                RULE_TARGET,
                format!("{at}.outputs"),
                "为空（阈值：≥ 1）；每个观测节点至少要有一个端口 —— \
                 给 primary / side / event / artifact 中的一种",
            ));
        }
        let mut names: BTreeSet<&str> = BTreeSet::new();
        for (index, port) in self.outputs.iter().enumerate() {
            let port_at = format!("{at}.outputs[{index}]");
            if !names.insert(port.name.as_str()) {
                out.push(Violation::new(
                    RULE_TARGET,
                    format!("{port_at}.name"),
                    format!(
                        "`{}` 重复（阈值：节点内端口名唯一）；端口名在同一节点内必须唯一 —— 改名或合并",
                        port.name
                    ),
                ));
            }
            out.extend(port.violations(&port_at));
        }
    }

    /// 采样：every / window / count 必须 > 0，method 非空。
    fn sampling_violations(&self, at: &str, out: &mut Vec<Violation>) {
        if self.every == 0 {
            out.push(Violation::new(
                RULE_SAMPLING,
                format!("{at}.every"),
                "为 0（阈值：≥ 1）；每 0 拍观测一次没有意义 —— 设为 ≥ 1",
            ));
        }
        if self.window == 0 {
            out.push(Violation::new(
                RULE_SAMPLING,
                format!("{at}.window"),
                "为 0（阈值：≥ 1）；窗口长度必须 ≥ 1 —— 设为 ≥ 1",
            ));
        }
        let Some(sampling) = &self.sampling else {
            return;
        };
        if sampling.count == 0 {
            out.push(Violation::new(
                RULE_SAMPLING,
                format!("{at}.sampling.count"),
                "为 0（阈值：≥ 1）；采样条数必须 ≥ 1 —— 删掉 sampling 表示全量，或给 count ≥ 1",
            ));
        }
        if sampling.method.trim().is_empty() {
            out.push(Violation::new(
                RULE_SAMPLING,
                format!("{at}.sampling.method"),
                "为空（阈值：非空）；采样必须说明方法 —— 写 `uniform` / `every_n` / `reservoir`，或整段删掉",
            ));
        }
    }

    /// 状态：id 非空、shape 显式声明。
    fn state_violations(&self, at: &str, out: &mut Vec<Violation>) {
        let Some(state) = &self.state else {
            return;
        };
        if state.id.trim().is_empty() {
            out.push(Violation::new(
                RULE_STATE,
                format!("{at}.state.id"),
                "为空（阈值：非空）；状态必须有稳定名字 —— 给出 id",
            ));
        }
        if state.shape.is_empty() {
            out.push(Violation::new(
                RULE_STATE,
                format!("{at}.state.shape"),
                "为空（阈值：≥ 1 维）；状态必须显式声明形状 —— 标量写 `[1]`，整段删掉表示不使用状态",
            ));
        }
    }

    /// 成本：estimated / budget 非负有限；空成本声明不算「免费」。
    fn cost_violations(&self, at: &str, out: &mut Vec<Violation>) {
        let Some(cost) = &self.cost else {
            return;
        };
        if let Some(estimated) = cost.estimated {
            if !estimated.is_finite() || estimated < 0.0 {
                out.push(Violation::new(
                    RULE_COST,
                    format!("{at}.cost.estimated"),
                    format!(
                        "为 {estimated}（阈值：≥ 0 的有限数）；预估成本不能为负或非有限 —— 未知请省略该字段"
                    ),
                ));
            }
        }
        if let Some(budget) = cost.budget {
            if !budget.is_finite() || budget < 0.0 {
                out.push(Violation::new(
                    RULE_COST,
                    format!("{at}.cost.budget"),
                    format!(
                        "为 {budget}（阈值：≥ 0 的有限数）；预算不能为负或非有限 —— 不限预算请省略该字段"
                    ),
                ));
            }
        }
        if cost.estimated.is_none() && cost.budget.is_none() {
            out.push(Violation::new(
                RULE_COST,
                format!("{at}.cost"),
                "既无 estimated 也无 budget（阈值：至少 1 项）；\
                 空成本声明不等于免费 —— 给出预估 / 预算，或整段省略",
            ));
        }
    }
}
