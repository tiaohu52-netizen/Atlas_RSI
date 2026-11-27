//! 观测计划类型：计划项、预算与产物。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value as JsonValue};

use atlas_core::{Scope, Unit};

/// 观测计划的格式版本（SELFMEASURE §3：声明 ⇒ 计划）。
///
/// **为什么不复用 `atlas.plan/1`**：`atlas.plan/1` 已经是作业图（执行流图）的
/// 契约，两者内容不同、消费方不同。同名不同义会让 `atlas check` 把观测计划
/// 当成作业图来校验 —— 这正是入口混淆。
pub const SCHEMA_OBSERVATION_PLAN: &str = "atlas.observation_plan/1";

/// 计划项的状态。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PlanStatus {
    /// 可以执行。
    Ready,
    /// **取不到**：声明了，但该通路不提供此量。
    Missing,
}

/// 一条观测计划项：量 × 通路 × 口径。
///
/// 计划项**必须参数化**（哪条通路、哪一层、什么口径），
/// 不能是"现象名" —— 否则换模型家族就得改代码（SELFMEASURE §3）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PlanItem {
    /// 量的名字（如 `attn.entropy`）。
    pub quantity: String,
    /// 声明里写的通路模式（如 `attention-like:L`）。
    pub path: String,
    /// 展开到的具体通路 id（如 `model.layers.3.attn`）。
    ///
    /// 为空表示「模式没匹配到任何通路」⇒ 这一项是 `missing`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pathway_id: Option<String>,
    /// 同一通路在一次前向中的调用序号；缺省时要求该通路恰好调用一次。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub invocation: Option<u64>,
    /// 开放执行参数：未知参数原样保留，不能因控制面不认识而丢失。
    #[serde(default, flatten)]
    pub extensions: Map<String, JsonValue>,
    /// 人话：怎么算。
    pub computes: String,
    /// 单位。
    pub unit: Unit,
    /// 轴。
    #[serde(default)]
    pub axis: Vec<String>,
    /// 估计器（口径的一部分）。
    pub estimator: String,
    /// 作用域（口径的一部分）。
    pub scope: Scope,
    /// 依赖的前置量。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub depends_on: Vec<String>,
    /// 状态。
    pub status: PlanStatus,
    /// 取不到时的原因。**必含「该通路不提供此量」**。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 变量 `A` 的 id；未指定表示基座。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variable: Option<String>,
    /// 数据条件 `D` 的 id；未指定表示声明默认条件。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub condition: Option<String>,
}

impl PlanItem {
    /// 是否可执行。
    pub fn is_ready(&self) -> bool {
        self.status == PlanStatus::Ready
    }

    /// 是否取不到。
    pub fn is_missing(&self) -> bool {
        self.status == PlanStatus::Missing
    }

    /// 给 worker 的 `measure` 载荷（SELFMEASURE §4）。
    ///
    /// 为什么自己拼而不是直接序列化整个计划项：worker 要的是**取量所需**的字段，
    /// 计划项上的 `status`/`reason` 是给人看的，混进请求里只会让协议含糊。
    pub fn measure_payload(&self) -> JsonValue {
        let mut payload = json!({
            "quantity": self.quantity,
            "path": self.path,
            "pathway_id": self.pathway_id,
            "invocation": self.invocation,
            "computes": self.computes,
            "unit": self.unit,
            "axis": self.axis,
            "estimator": self.estimator,
            "scope": self.scope,
            "variable": self.variable,
            "condition": self.condition,
        });
        if let Some(map) = payload.as_object_mut() {
            for (key, value) in &self.extensions {
                // These typed plan fields intentionally do not belong in the
                // worker payload; extensions cannot smuggle replacements.
                if matches!(key.as_str(), "status" | "reason" | "depends_on") {
                    continue;
                }
                map.entry(key.clone()).or_insert_with(|| value.clone());
            }
        }
        payload
    }
}

/// 本轮的预算：切哪些计划项跑、哪些先不跑（SELFMEASURE §3「预算切分」）。
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PlanBudget {
    /// 本轮最多执行多少个计划项。
    pub max_items: Option<usize>,
    /// 每个量最多保留几个实例（多层展开时的取舍）。
    pub max_per_quantity: Option<usize>,
}

/// `selfmeasure.plan` 的 `budget` 端口载荷标识，契约即上面的 [`PlanBudget`]。
pub const SCHEMA_PLAN_BUDGET: &str = "atlas.selfmeasure_plan_budget/1";

/// 一轮观测计划的产物：计划项 + 被截掉的项。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PlanReport {
    /// 本轮的计划项（依赖序在前）。
    pub items: Vec<PlanItem>,
    /// 被预算截掉的项（不跑，但保留可查 —— 截断必须是看得见的）。
    pub dropped: Vec<PlanItem>,
    /// 可执行的项数。
    pub n_ready: usize,
    /// 缺失项数（`status == Missing`）。
    pub n_missing: usize,
}

/// 观测计划产物：`atlas.observation_plan/1`。
///
/// 这是 Rust 控制面交给 Python 通用执行器的**唯一**计划格式。
/// `items` 与 `dropped` 都保留：预算截断必须看得见（SELFMEASURE §3）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ObservationPlan {
    /// 格式版本（`atlas.observation_plan/1`）。
    #[serde(default = "default_observation_plan_schema")]
    pub schema: String,
    /// 声明里的模型 spec（计划要发给谁）。
    #[serde(default)]
    pub model: String,
    /// 本轮计划项总数。
    pub n_items: usize,
    /// 可执行项数。
    pub n_ready: usize,
    /// 缺失项数（`status == missing`）。
    pub n_missing: usize,
    /// 计划项（依赖序在前）。
    pub items: Vec<PlanItem>,
    /// 被预算截掉的项。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dropped: Vec<PlanItem>,
}

fn default_observation_plan_schema() -> String {
    SCHEMA_OBSERVATION_PLAN.to_string()
}

impl ObservationPlan {
    /// 由一份 [`PlanReport`] 组装产物。
    pub fn from_report(model: &str, report: PlanReport) -> Self {
        Self {
            schema: SCHEMA_OBSERVATION_PLAN.to_string(),
            model: model.to_string(),
            n_items: report.items.len(),
            n_ready: report.n_ready,
            n_missing: report.n_missing,
            items: report.items,
            dropped: report.dropped,
        }
    }

    /// 计划项的总数是否与计数一致。
    pub fn counts_are_consistent(&self) -> bool {
        self.n_ready + self.n_missing == self.n_items && self.items.len() == self.n_items
    }
}
