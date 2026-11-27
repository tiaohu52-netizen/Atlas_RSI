//! atlas-optimizer —— 优化器的离散动力系统分析（K 系列 K7 裁决的接入）。
//!
//! K7 的裁决是 `schema`：更新规则线性化递推 → 谱半径 / Jury 条件 → 收敛率与稳定区域，
//! 是公式数据 + 一份尚不存在的曲率谱声明 kind。本 crate 把裁决落成：
//!
//! - 四份 kind：[`schema::SCHEMA_CURVATURE_SPECTRUM`]（曲率谱 / 区间声明，L0 对象）、
//!   [`schema::SCHEMA_UPDATE_STABILITY`]（稳定域判定产物）、
//!   [`schema::SCHEMA_CONVERGENCE_RATE`]（收敛率产物）、
//!   [`schema::SCHEMA_ADAM_PRECONDITION`]（预条件扭曲产物）；
//! - 一个 estimator 名 `analytic_update_dynamics`（与 `numeric_reduction`（K0）、
//!   `analytic_null_model`（K9）、统计分量不混；建边四条件之 4）；
//! - 闭式量登记在 `crates/atlas-formula/formulas/optimizer.atlas`。
//!
//! # 零模型、零 payload
//!
//! 输入是显式声明的曲率谱（`lambdas`）或区间（`{mu, L}`）+ 更新参数（`eta` / `beta` / Adam）。
//! 本 crate 不读 safetensors/GGUF payload，不加载任何模型，不执行训练。
//! 真实曲率谱需 L4（梯度面）/ L5（训练面）的训练侧测量（`needs_backend`）。
//!
//! # 诚实边界
//!
//! `mu <= 0` ⇒ `undetermined(singular_H)`（极小点不唯一，率无定义，已算出的部分保留）；
//! `eta*lambda >= 2` ⇒ `undetermined(mean_square_unstable)`；
//! `eta*lambda` 落在临界边界上（浮点距离 `< 1e-12`）⇒ `marginal`（不报"稳定"）；
//! 非二次对象 ⇒ `undetermined(non_quadratic)`。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod optimizer;
pub mod schema;

pub use optimizer::{
    adam_effective_condition_number, adam_effective_gain, adam_noise_ball_radius,
    adam_origin_stable, evaluate_adam_precondition, evaluate_convergence_rate,
    evaluate_update_stability, gd_optimal, gd_rate, gd_eta_window, hb_critical_boundaries,
    hb_mode_radius, hb_optimal, hb_rate, jury_stable, nesterov_mode_radius, nesterov_rate,
    sgd_stationary_rms, AdamParams, AdamPrecondition, ConvergenceRate, CurvatureBounds,
    CurvatureSpectrum, GainPoint, JuryCondition, OptimalParams, UpdateStability,
};

/// 曲率谱 / 区间声明的 schema 标识。
pub const SCHEMA_CURVATURE_SPECTRUM: &str = "atlas.curvature_spectrum/1";
/// 稳定域判定产物的 schema 标识。
pub const SCHEMA_UPDATE_STABILITY: &str = "atlas.update_stability/1";
/// 收敛率产物的 schema 标识。
pub const SCHEMA_CONVERGENCE_RATE: &str = "atlas.convergence_rate/1";
/// Adam 预条件扭曲产物的 schema 标识。
pub const SCHEMA_ADAM_PRECONDITION: &str = "atlas.adam_precondition/1";

/// 解析更新动力学的 estimator 名（与算术类、解析参照类 estimator 不混）。
pub const ESTIMATOR_ANALYTIC_UPDATE_DYNAMICS: &str = "analytic_update_dynamics";

/// 临界判定所用的浮点距离阈值（口径常数：判"落在边界上"，不是数学定义）。
pub const CRITICAL_TOLERANCE: f64 = 1e-12;

/// 求值失败：三态，携带原因（禁止项 5 的代码级落实）。
#[derive(Debug, Clone, PartialEq)]
pub enum OptimizerError {
    /// 必需输入缺失（缺哪个字段、谁能生产）。
    Missing(String),
    /// 数学不适用（哪个定理条件不成立，已算出的部分仍保留）。
    Undetermined(String),
    /// 需要 L4（梯度面）或 L5（训练面）的实测轨迹。
    NeedsBackend(String),
}

impl OptimizerError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        OptimizerError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        OptimizerError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        OptimizerError::NeedsBackend(reason.into())
    }
    /// 原因字符串（供 adapter 写进 issue）。
    pub fn reason(&self) -> &str {
        match self {
            OptimizerError::Missing(reason)
            | OptimizerError::Undetermined(reason)
            | OptimizerError::NeedsBackend(reason) => reason,
        }
    }
}

#[cfg(test)]
mod tests;
