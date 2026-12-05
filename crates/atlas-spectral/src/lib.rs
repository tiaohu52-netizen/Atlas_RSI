//! atlas-spectral —— 解析谱参照与观测谱偏离判定（K 系列 K9 裁决的接入）。
//!
//! K9 的裁决是 `schema`：解析参照分布是公式数据，`reference` 槽与 `uncertainty` 槽的
//! estimator 词表扩张，不需要新的会执行语义的 Rust 算子。本 crate 把裁决落成：
//!
//! - 两份 kind：[`schema::SCHEMA_SPECTRAL_REFERENCE`]（解析参照分布产物）与
//!   [`schema::SCHEMA_SPECTRAL_DEVIATION`]（观测谱 vs 参照的偏离判定产物）；
//! - 一个与经验零模型不混的 estimator 名 `analytic_null_model`（见
//!   `crates/atlas-formula/formulas/spectral.atlas`）；
//! - 闭式量（MP 支撑 / 原子 / 矩 / 密度 / BBP）登记为公式并经 `atlas_compute::eval_scalar`
//!   求值；Johnstone 中心化与非闭式数值求积（MP CDF / KS 距离）落在本 crate 的纯函数里。
//!
//! # 零模型、零 payload
//!
//! 输入只有维度比 `gamma = p/n`、条目方差 `sigma^2`、矩条件声明与（可选的）观测谱。
//! 本 crate 不读 safetensors/GGUF payload，不加载任何模型，也不构造合成模型。
//! 观测谱由调用方显式供给（真实模型场景需 L1 `weights.spectrum` 生产，本 crate 不补那一步）。
//!
//! # 诚实边界
//!
//! 三态语义与 K 系列一致：缺输入产出 [`SpectralError::Missing`]（带原因），
//! 数学不适用产出 [`SpectralError::Undetermined`]（带原因），
//! 需要真实 payload 谱测量产出 [`SpectralError::NeedsBackend`]（带缺什么、补上能走到哪）。
//! 不用默认值顶替声明，不把解析参照冒充观测谱。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod deviation;
pub mod reference;
pub mod schema;

pub use deviation::{
    evaluate_deviation, Calibration, DeviationRequest, SpectralDeviation, Statistic,
};
pub use reference::{
    bbp_limit, evaluate_reference, johnstone_centering, mp_cdf, mp_density, mp_moment,
    mp_support, wishart_exact_m2, ReferenceRequest, SpectralReference,
};

/// 本 crate 产物的 schema 标识。
pub const SCHEMA_SPECTRAL_REFERENCE: &str = "atlas.spectral_reference/1";
/// 解析参照请求端口的载荷标识。
pub const SCHEMA_SPECTRAL_REFERENCE_REQUEST: &str = "atlas.spectral_reference_request/1";
/// 观测谱偏离判定产物的 schema 标识。
pub const SCHEMA_SPECTRAL_DEVIATION: &str = "atlas.spectral_deviation/1";
/// 偏离判定请求端口的载荷标识。
pub const SCHEMA_SPECTRAL_DEVIATION_REQUEST: &str = "atlas.spectral_deviation_request/1";

/// 解析参照族的 estimator 名（与经验零模型 `empirical_null_model` 不混）。
///
/// 建边四条件之 4：同一读数的两个来源（解析参照 vs 经验 run 级 band）不得当独立方差相加，
/// 相关性必须显式声明。
pub const ESTIMATOR_ANALYTIC_NULL_MODEL: &str = "analytic_null_model";

/// 求值失败：三态，携带原因（禁止项 5 的代码级落实）。
#[derive(Debug, Clone, PartialEq)]
pub enum SpectralError {
    /// 必需输入缺失（缺哪个字段、谁能生产）。
    Missing(String),
    /// 数学不适用（哪个定理条件不成立，已算出的部分仍保留）。
    Undetermined(String),
    /// 需要真实 payload 侧的谱测量（L1 级），补上后能走到 `ready`。
    NeedsBackend(String),
}

impl SpectralError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        SpectralError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        SpectralError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        SpectralError::NeedsBackend(reason.into())
    }
    /// 原因字符串（供 adapter 写进 issue）。
    pub fn reason(&self) -> &str {
        match self {
            SpectralError::Missing(reason)
            | SpectralError::Undetermined(reason)
            | SpectralError::NeedsBackend(reason) => reason,
        }
    }
}

impl From<atlas_compute::ExecFailure> for SpectralError {
    /// 公共执行片的五类失败接到本 crate 的三态：缺值与需后端原样保留，其余归入数学不适用。
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        match failure {
            atlas_compute::ExecFailure::Missing(reason) => SpectralError::Missing(reason),
            atlas_compute::ExecFailure::NeedsBackend(reason) => SpectralError::NeedsBackend(reason),
            atlas_compute::ExecFailure::InvalidInput(reason)
            | atlas_compute::ExecFailure::Undetermined(reason)
            | atlas_compute::ExecFailure::NumericalFailure(reason) => {
                SpectralError::Undetermined(reason)
            }
        }
    }
}

#[cfg(test)]
mod tests;
