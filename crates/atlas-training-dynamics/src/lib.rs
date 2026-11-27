//! atlas-training-dynamics —— 已测训练轨迹的只读动力学反映（X4 接入）。
//!
//! X4 的对象是**一次训练运行的已测轨迹**（外部证据产物）：checkpoint 序列上的
//! train/test 指标、Hessian 顶特征值 λ_max、学习率 η、末层类均值等。本 crate 把
//! X4 的四个只读估计量落成：
//!
//! - 两份 kind：[`schema::SCHEMA_TRAINING_DYNAMICS_REQUEST`]（输入端口）与
//!   [`schema::SCHEMA_TRAINING_DYNAMICS`]（产物）；
//! - 四个 operation：`training_dynamics.grok_lag` / `training_dynamics.stability_track` /
//!   `training_dynamics.collapse` / `training_dynamics.spectral_summary`（全部 `@effect=read`）；
//! - 一组纯函数（[`training_dynamics::grok_lag`] / [`training_dynamics::stability_track`] /
//!   [`training_dynamics::loss_increase_count`] / [`training_dynamics::gd_verdict`] /
//!   [`training_dynamics::collapse`] / [`training_dynamics::spectral_summary`]）。
//!
//! # 零模型、零 payload
//!
//! 输入是**已测轨迹值**。本 crate 不读 safetensors/GGUF payload，不加载任何模型，
//! 不执行前向/反向，绝不训练或更新参数。真实模型 L4/L5 轨迹采集 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 每个阈值（`tau_train` / `tau_test` / `eps_band`）、`eta`、`K`、`d` 都是**显式输入**，
//! 不是常量；唯一的数值字面量是数学公式常数（二次 GD 边界 `ηλ < 2` 的 `2` 与
//! simplex ETF 的 `1/(K-1)`）。`2/η` 是 quadratic GD 的**解析参照**，不是经验阈值；
//! loss 下降单独不构成 EoS 证据；trace-ratio 代理不冒充 Papyan NC1。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod schema;
pub mod training_dynamics;

pub use training_dynamics::{
    collapse, evaluate_training_dynamics, gd_verdict, grok_lag, loss_increase_count,
    spectral_summary, stability_track, Collapse, GrokLag, Meta, SpectralSummary, StabilityTrack,
    Status, TrainingDynamics, TrainingDynamicsError, TrainingDynamicsRequest,
    DEGENERATE_SIGMA_B, GD_BOUNDARY_TOLERANCE, QUADRATIC_GD_BOUNDARY,
};

/// 训练动力学请求端口的载荷标识。
pub const SCHEMA_TRAINING_DYNAMICS_REQUEST: &str = "atlas.training_dynamics_request/1";
/// 训练动力学读数的 schema 标识。
pub const SCHEMA_TRAINING_DYNAMICS: &str = "atlas.training_dynamics/1";

#[cfg(test)]
mod tests;
