//! `atlas.audit/1` —— 唯一定义 · 读侧直连：训练后的逐步测量 ↔ 零训练参照。
//!
//! 输入与取向
//! ----------
//! - `atlas.traj_trace/1`：训练运行时在每个 eval step 仅做**只读测量**。
//! - `atlas.ideal_traj/1`：零训练理想轨迹参照（t=0 档位）。
//! - `atlas.probe/1` + token 流：锁定切分、基线与逐章目标位置。
//! - `atlas.ideal/1`（可选）：提供 `L*`，决定 `ρ_model` / `κ_r` 是否有分母。
//!
//! 审计是**离散 step 上的读数**，不做曲线拟合；所有分母为零时写 null，
//! 缺测量写 `missing`，不补默认值。它不发明训练方法，只度量轨迹是否在走。

pub(crate) mod dynamics;
pub mod evaluate;
pub(crate) mod layers;
pub mod trace;
pub mod types;
pub(crate) mod validate;

pub use evaluate::{build, AuditError, AuditInput, DEFAULT_AUDIT_BOOTSTRAP};
pub use types::{AuditArtifact, AuditMap, AuditStep, SCHEMA_AUDIT, SCHEMA_AUDIT_MAP};

#[cfg(test)]
mod tests;
