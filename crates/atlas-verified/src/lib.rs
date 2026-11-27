//! atlas-verified —— 验证数值线性代数与后验误差界（K 系列 K23 裁决的接入）。
//!
//! K23 的裁决是 `改现有实现`：对象是「给定显式线性系统/特征问题，Rump 型验证方法能否给出解的存在唯一性、后向误差与条件数的严格（区间）界，并与先验界（K1）区分」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 后向误差 `η = ‖r‖/(‖A‖‖x‖+‖b‖)`（Rump）与验证条件 `η < 1` 是标准结果；Krawczyk 算子不动点验证需要区间算术内核，本模块只登记后向误差读数与判定，不冒充已实现的区间验证器。与 K1（先验后向误差界）不混：本模块是后验验证。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod verified;
pub mod schema;

pub use verified::{
    backward_error, evaluate_verified, Verified, VerifiedError, VerifiedRequest,

};

/// 请求端口的载荷标识。
pub const SCHEMA_VERIFIED_REQUEST: &str = "atlas.verified_request/1";
/// 读数的 schema 标识。
pub const SCHEMA_VERIFIED: &str = "atlas.verified/1";

#[cfg(test)]
mod tests;
