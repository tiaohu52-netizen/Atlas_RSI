//! atlas-errorbudget —— 随机化判定的错误预算（M 系列 M19 裁决的接入）。
//!
//! M19 的裁决是 `组件`（候选名 `error_budget`）：Atlas 里所有「随机化」的结论
//! 今天都没有错误概率——`provenance` 只按摘要长度分级，却从未给出「两个不同对象
//! 被判为同一」的概率。本 crate 把那句话变成可计算的：
//!
//! - 两份 kind：[`schema::SCHEMA_ERROR_BUDGET_REQUEST`]（输入端口）与
//!   [`schema::SCHEMA_ERROR_BUDGET`]（产物）；
//! - 三个 operation：`error_budget.hash` / `error_budget.concentration` /
//!   `error_budget.yao`；
//! - 一组纯函数（[`errorbudget::evaluate`]）。
//!
//! # 与既有 `atlas.error_budget/1` 的划界
//!
//! `atlas.error_budget/1` 这个 kind **已经存在**，由 `atlas-uncertainty` 拥有
//! （数值误差沿推导 DAG 的组合，未声明相关性不假设独立）。本 crate **不重新声明**
//! 该 kind（registry 的全局唯一性会拒绝重复），而是补上它的**随机化判定**一侧：
//! 通用哈希碰撞概率、集中不等式、Yao 极小极大。两者是同一族预算的数值层与判定层。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的哈希族声明、采样方案与目标误差。本 crate 不读任何模型
//! payload，不加载任何模型，不生成采样。真实模型摘要 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! `CertKind` 的三分（proven / conjectured / sampled）是类型的一部分：同一个数字，
//! 来源强度不同，绝不能混。未声明独立时**拒绝使用需要独立的定理**（Hoeffding /
//! Bernstein / Bennett），可以改用 Markov / Chebyshev / Azuma（更松但不需要独立）。
//! 目标误差 ≤ 0、键数 < 2、非有限参数 ⇒ `undetermined`。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod errorbudget;
pub mod schema;

pub use errorbudget::{
    evaluate, ConcentrationDecl, ErrorBudgetError, ErrorBudgetReading, ErrorBudgetRequest,
    HashDecl, SchemeDecl, YaoDecl, MODE_CONCENTRATION, MODE_HASH, MODE_YAO,
};

/// 请求端口的载荷标识。
pub const SCHEMA_ERROR_BUDGET_REQUEST: &str = "atlas.error_budget_randomized_request/1";
/// 读数的 schema 标识。
pub const SCHEMA_ERROR_BUDGET: &str = "atlas.error_budget_randomized/1";

#[cfg(test)]
mod tests;
