//! atlas-numeric —— 浮点语义与归约可重现性（K 系列 K0 裁决的接入）。
//!
//! K0 的裁决是 `schema`：全部可执行内容 = 「一组机器模型下的归约误差界公式」+
//! 「一份算术方案的可检查条件式」。本 crate 把裁决落成：
//!
//! - 三份 kind：[`schema::SCHEMA_NUMERIC_SCHEME`]（dtype 与算术语义声明）、
//!   [`schema::SCHEMA_REDUCTION_TOPOLOGY`]（归约树声明 + 深度记账）、
//!   [`schema::SCHEMA_REPRO_CERTIFICATE`]（位级可重现证书）；
//! - 一个与统计不确定度不混的 estimator 名 `numeric_reduction`（见
//!   `crates/atlas-formula/formulas/numeric.atlas`）；
//! - 闭式量（γ_k、深度记账、绝对界、κ、BAD）登记为公式，证书条件合取落在本 crate。
//!
//! # 零模型、零 payload
//!
//! 输入是显式声明的 (n, 拓扑, p, Σ|x|) 与（可选的）显式向量。本 crate 不读 safetensors/GGUF
//! payload，不加载任何模型。真实内核的实际归约树形需执行侧声明或观测（`needs_backend`）。
//!
//! # 诚实边界
//!
//! 三态语义与 K 系列一致：缺输入产出 [`NumericError::Missing`]（带原因），
//! 数学不适用产出 [`NumericError::Undetermined`]（带原因，如 `ku ≥ 1`、精确和为零），
//! 需要真实执行侧产出 [`NumericError::NeedsBackend`]。
//! 不用默认 dtype 顶替声明，不把「界空泛」说成「界成立」。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod numeric;
pub mod schema;

pub use numeric::{
    blocked_depth, certificate_verdict, condition_number_from_sums, evaluate_numeric, gamma,
    lane_depth, pairwise_depth, sequential_depth, summation_abs_bound, unit_roundoff, Condition,
    ConditionState, NumericRequest, NumericBound, NumericScheme, ReductionTopology,
    ReproCertificate, TopologyDeclaration, TopologyKind,
};

/// dtype 与算术语义声明的 schema 标识。
pub const SCHEMA_NUMERIC_SCHEME: &str = "atlas.numeric_scheme/1";
/// 归约树声明的 schema 标识。
pub const SCHEMA_REDUCTION_TOPOLOGY: &str = "atlas.reduction_topology/1";
/// 位级可重现证书的 schema 标识。
pub const SCHEMA_REPRO_CERTIFICATE: &str = "atlas.repro_certificate/1";
/// 归约误差界请求端口的载荷标识。
pub const SCHEMA_NUMERIC_BOUND_REQUEST: &str = "atlas.numeric_bound_request/1";
/// 归约误差界产物的 schema 标识。
pub const SCHEMA_NUMERIC_BOUND: &str = "atlas.numeric_bound/1";

/// 数值方案误差的 estimator 名（与统计类 estimator 不混；建边四条件之 4）。
pub const ESTIMATOR_NUMERIC_REDUCTION: &str = "numeric_reduction";

/// 求值失败：三态，携带原因（禁止项 5 的代码级落实）。
#[derive(Debug, Clone, PartialEq)]
pub enum NumericError {
    /// 必需输入缺失（缺哪个字段、谁能生产）。
    Missing(String),
    /// 数学不适用（哪个定理条件不成立，已算出的部分仍保留）。
    Undetermined(String),
    /// 需要真实执行侧的受控算术后端（FMA 开关、舍入模式、位模式回传）。
    NeedsBackend(String),
}

impl NumericError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        NumericError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        NumericError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        NumericError::NeedsBackend(reason.into())
    }
    /// 原因字符串（供 adapter 写进 issue）。
    pub fn reason(&self) -> &str {
        match self {
            NumericError::Missing(reason)
            | NumericError::Undetermined(reason)
            | NumericError::NeedsBackend(reason) => reason,
        }
    }
}

#[cfg(test)]
mod tests;
