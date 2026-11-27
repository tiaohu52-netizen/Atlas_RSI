//! 版本化数据模型：预算问题、条目、求解结果。
//!
//! 新前缀 `atlas.budget_*`（提交前全仓 grep `atlas.budget_` 命中 0）：
//!
//! | kind | 回答什么 |
//! |---|---|
//! | `budget_problem` | 输入：预算、条目成本/收益、精确 DP 的状态上限 |
//! | `budget_item` | 一个可选条目 |
//! | `budget_solution` | 解：选中/排除、下界、LP 上界、间隙、方法 |
//!
//! 成本是 `u64` 字节，不做单位换算；收益是 `f64`（ΔNLL 等），
//! 非有限值直接拒绝，负收益按「有代价的条目」排除而不是静默累加。

use schemars::{schema_for, JsonSchema};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// 问题 schema 标识。
pub const SCHEMA_PROBLEM: &str = "atlas.budget_problem/1";
/// 条目 schema 标识。
pub const SCHEMA_ITEM: &str = "atlas.budget_item/1";
/// 解 schema 标识。
pub const SCHEMA_SOLUTION: &str = "atlas.budget_solution/1";

/// 可导出的 kind 名单。
pub const SCHEMA_KINDS: [&str; 3] = ["budget_problem", "budget_item", "budget_solution"];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 3] = [
    ("budget_problem", SCHEMA_PROBLEM),
    ("budget_item", SCHEMA_ITEM),
    ("budget_solution", SCHEMA_SOLUTION),
];

/// 由 `schema` 反查 kind。
pub fn kind_of_schema(schema: &str) -> Option<&'static str> {
    SCHEMA_IDS
        .iter()
        .find(|(_, id)| *id == schema)
        .map(|(kind, _)| *kind)
}

/// 生成 schema；未知 kind 返回 `None`。
pub fn schema_of(kind: &str) -> Option<Value> {
    match kind {
        "budget_problem" => serde_json::to_value(schema_for!(BudgetProblem)).ok(),
        "budget_item" => serde_json::to_value(schema_for!(BudgetItem)).ok(),
        "budget_solution" => serde_json::to_value(schema_for!(BudgetSolution)).ok(),
        _ => None,
    }
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

/// 一个可选条目。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BudgetItem {
    /// 契约标识。
    pub schema: String,
    /// 条目 id（在问题内唯一）。
    pub id: String,
    /// 成本（字节）。
    pub cost_bytes: u64,
    /// 收益；正值表示值得选，负值/0 表示不值得选。
    pub benefit: f64,
    /// 可选分组（例如层、模块族）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
    /// 可选证据引用（账本 key、日志路径）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<String>,
}

impl BudgetItem {
    /// 构造条目。
    pub fn new(id: impl Into<String>, cost_bytes: u64, benefit: f64) -> Self {
        Self {
            schema: SCHEMA_ITEM.to_string(),
            id: id.into(),
            cost_bytes,
            benefit,
            group: None,
            evidence: None,
        }
    }
}

/// 预算问题。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BudgetProblem {
    /// 契约标识。
    pub schema: String,
    /// 主体（模型 / 实验名）。
    pub subject: String,
    /// 总预算（字节）。
    pub budget_bytes: u64,
    /// 成本单位名，默认 `byte`。
    #[serde(default = "default_unit")]
    pub unit: String,
    /// 条目。
    pub items: Vec<BudgetItem>,
    /// 精确 DP 的状态上限 `n × capacity`；默认 20_000_000。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_exact_states: Option<u64>,
}

fn default_unit() -> String {
    "byte".to_string()
}

impl BudgetProblem {
    /// 构造问题。
    pub fn new(subject: impl Into<String>, budget_bytes: u64, items: Vec<BudgetItem>) -> Self {
        Self {
            schema: SCHEMA_PROBLEM.to_string(),
            subject: subject.into(),
            budget_bytes,
            unit: default_unit(),
            items,
            max_exact_states: None,
        }
    }

    /// 覆盖精确 DP 的状态上限。
    pub fn with_max_exact_states(mut self, max_exact_states: u64) -> Self {
        self.max_exact_states = Some(max_exact_states);
        self
    }
}

/// 求解状态。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SolveStatus {
    /// 已证明最优（精确 DP，或无需权衡的直选）。
    Optimal,
    /// 只给出可行解与上界，未证明最优。
    Heuristic,
    /// 没有可选中的条目。
    Empty,
}

/// 求解方法。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SolveMethod {
    /// 精确 0/1 DP。
    DpExact,
    /// 比值贪心 + LP 松弛。
    GreedyPlusLp,
    /// 无需权衡（例如只有零成本正收益条目）。
    Trivial,
}

/// 选中条目。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SelectedItem {
    /// 条目 id。
    pub id: String,
    /// 成本（字节）。
    pub cost_bytes: u64,
    /// 收益。
    pub benefit: f64,
    /// 收益/成本；零成本条目为 `None`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ratio: Option<f64>,
}

/// 排除原因。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ExcludeReason {
    /// `benefit <= 0`：选了不会更好。
    NonPositiveBenefit,
    /// 单件成本超过总预算。
    OverBudget,
    /// 有正收益、也未超预算，但未被解选中。
    NotSelected,
}

/// 被排除条目。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ExcludedItem {
    /// 条目 id。
    pub id: String,
    /// 原因。
    pub reason: ExcludeReason,
}

/// 下界/上界/间隙。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BudgetBound {
    /// 可行解收益（下界）。
    pub lower: f64,
    /// LP 松弛收益（上界）。
    pub lp_upper: f64,
    /// `lp_upper - lower`，不会为负。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gap: Option<f64>,
    /// `gap / lp_upper`；上界为 0 时为 `None`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gap_ratio: Option<f64>,
}

/// 求解结果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BudgetSolution {
    /// 契约标识。
    pub schema: String,
    /// 主体。
    pub subject: String,
    /// 总预算。
    pub budget_bytes: u64,
    /// 选中条目的成本合计。
    pub total_cost_bytes: u64,
    /// 选中条目的收益合计。
    pub total_benefit: f64,
    /// 状态。
    pub status: SolveStatus,
    /// 方法。
    pub method: SolveMethod,
    /// 选中条目（零成本条目在前，其后按比值降序）。
    pub selected: Vec<SelectedItem>,
    /// 被排除条目。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub excluded: Vec<ExcludedItem>,
    /// 下界/上界/间隙。
    pub bound: BudgetBound,
    /// DP 使用的成本单位（所有成本的最大公约数）；启发路径为 `None`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scaled_unit_bytes: Option<u64>,
    /// DP 使用的容量刻度 `budget_bytes / scaled_unit_bytes`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scaled_capacity: Option<u64>,
}

#[cfg(test)]
mod tests;
