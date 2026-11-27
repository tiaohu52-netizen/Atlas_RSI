//! atlas-uncertainty —— 误差预算与不确定性组合。
//!
//! Atlas 的每个值都要能回到 `(value, reference, uncertainty, provenance)`。各组件
//! 各自带 uncertainty 字段，但缺一件把测量误差、采样误差、数值误差、模型随机性与
//! **不可识别项**沿推导 DAG 组合起来、并指出主导来源的组件。本 crate 补这一段。
//!
//! 算术不重造：
//! - 表达式解析、单位代数、区间规则、导数全部复用 `atlas-formula`
//!   （[`atlas_formula::interval::eval`] 沿 AST 逐节点求区间、[`atlas_formula::ad::partial`]
//!   从同一棵 AST 出一阶敏感度）；新增一条公式定义就多出对应的传播能力，
//!   本 crate 里没有按算子名的分支。
//! - 不确定性声明沿用 `atlas-compute` 的 `Uncertainty` 口径（`Sd` / `Interval` /
//!   `Quantiles` / `External`），不另立第二套字段。
//!
//! 误差预算及相关性约束。
//! - **未声明相关性就不假设独立**：缺成对相关系数时不给「平方和开根」，只给
//!   对任意相关结构都成立的 Minkowski 上界，并点名缺哪几对。
//! - **没有分布就不编造标准差**：只有定性等级 / 只有区间时，标准差保持 `missing`。
//! - **缺分量时整体不能升级成精确值**：任何输入没有声明误差分量，结论最多 `partial`。
//! - **不可组合就 `undetermined`**：区间规则覆盖不到（数组归约、分母跨 0……）时
//!   点名缺什么，不给伪精确。
//!
//! 本组件不做概率编程、不引入未声明先验、不把采样噪声当机制不确定性。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod schema;
mod bound;
mod contract;
mod declare;
mod explain;
mod from_randomized;
mod propagate;
mod propagate_names;
mod propagate_support;

pub use bound::Bound;
pub use contract::*;
pub use declare::*;
pub use explain::*;
pub use from_randomized::*;
pub use propagate::*;

#[cfg(test)]
mod tests;

/// 误差预算契约。
pub const SCHEMA_ERROR_BUDGET: &str = "atlas.error_budget/1";
/// 声明与传播共用的请求契约。
pub const SCHEMA_REQUEST: &str = "atlas.error_budget_request/1";
/// 解释产物契约。
pub const SCHEMA_EXPLANATION: &str = "atlas.uncertainty_explanation/1";
