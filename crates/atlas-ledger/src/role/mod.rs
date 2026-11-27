//! 三索引角色卡：`R(z, f, v) = -g_{f,v}^T G_{vv}^{-1} g_{z,v}`。
//!
//! 这是 `data × task × variable` 张量。任何单标量“数据质量”都是它的投影，
//! 因此本模块只在**显式声明投影**（任务权重 × 变量权重）后生成 `scalar`，
//! 并把 `(g_z, g_f, G_vv)` 与 `R` 一起写进卡片 —— 否则无法区分
//! “曲率伪影”和“变量不可达”。
//!
//! 缺因子、维度不符、`G_vv` 奇异、条件数超阈值都**不伪造 R**：
//! 卡片保留，`role=null`，可靠性标 `U`，原因写进 `note`。

mod aggregate;
mod build;
mod types;

pub use aggregate::aggregate;
pub use build::{build, RoleBuildRequest, SCHEMA_ROLE_BUILD_REQUEST};
pub use types::{
    DataPoint, DataScalar, MissingTriple, RoleArtifact, RoleCard, RoleStatus, ScalarProjection,
    TaskGradient, VariableGroup, SCHEMA_ROLE,
};

#[cfg(test)]
mod tests;
