//! 投影问题：`atlas.projection_problem/1` → `atlas.projection_solution/1`。
//!
//! 职责边界：
//! - `types` 只放输入/输出契约与校验；
//! - `solve` 只做结构覆盖、预算约束的集合覆盖、Pareto 与 `ΔΔ` 匹配；
//! - 训练与测量在外部完成，这里既不训练也不补数。
//!
//! 与 `verdict` 的分工：`verdict` 判单个算子在一个 run 上能不能碰目标；
//! 这里判**一组算子**在预算内能不能把目标角色能量覆盖完，并把组合交互
//! 从已测 `atlas.fitness_test/1` 里接进来。两者都只读投影场。

mod cover;
mod diagnose;
mod interaction;
pub mod solve;
#[cfg(test)]
mod tests;
pub mod types;

pub use solve::{solve, SolveContext};
pub use types::{
    BaseRef, CandidateCoverage, CoverMeasure, CoverOption, CoverSelection, CoverStatus,
    CoverageConstraint, DataRef, Diagnostic, DiagnosticKind, EvidenceLevel, MeasuredInteraction,
    Objective, OperatorRequest, ProjectionAssumptions, ProjectionProblem, ProjectionSolution,
    ProjectionSolveRequest, Requirement, SolveThresholds, SCHEMA_PROJECTION_PROBLEM,
    SCHEMA_PROJECTION_SOLUTION, SCHEMA_PROJECTION_SOLVE_REQUEST,
};
