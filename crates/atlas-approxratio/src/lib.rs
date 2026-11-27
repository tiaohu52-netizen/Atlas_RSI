//! atlas-approxratio —— 近似算法与松弛的近似比、积分间隙、对偶证书（K 系列 K42 裁决的接入）。
//!
//! K42 的裁决是 `schema`：对象是「给定显式 LP/IP 最优值与对偶证书，近似比与积分间隙能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 近似比 approx/opt 与积分间隙 ip_opt/lp_opt 是定义性闭式量；对偶证书的构造需要 LP 数据 ⇒ 只接受显式声明。与 M12、M25 不混。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod approxratio;
pub mod schema;

pub use approxratio::{
    ApproxRatioError, ApproxRatioRequest, ApproxRatio, approximation_ratio, integrality_gap,
    evaluate_approxratio, approxratio_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_APPROXRATIO_REQUEST: &str = "atlas.approxratio_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_APPROXRATIO: &str = "atlas.approxratio/1";

#[cfg(test)]
mod tests;
