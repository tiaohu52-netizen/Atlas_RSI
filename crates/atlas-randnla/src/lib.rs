//! atlas-randnla —— 随机化数值线性代数概率界（K 系列 K12 裁决的接入）。
//!
//! K12 的裁决是 `schema`：对象是「给定显式矩阵 `A` 与秩预算 `k`，随机化范围查找器 + 子空间迭代/
//! 草图的近似误差能否由概率界（Halko–Martinsson–Tropp）与 Johnson–Lindenstrauss 引理闭式给出，
//! 并与确定性最优界（Eckart–Young）比较」。本 crate 把裁决落成：
//!
//! - 两份 kind：[`schema::SCHEMA_RANDNLA_BOUND_REQUEST`]（输入端口）与
//!   [`schema::SCHEMA_RANDNLA_BOUND`]（产物）；
//! - 一个 estimator 名：`randnla_hmt_bound`（与 K2 的确定性 Eckart–Young 界**不混 estimator**，
//!   建边四条件之 4：两者在同一次读数里并列给出，不是同一估计量）；
//! - 一组纯函数（[`randnla::eckart_young_bound`] / [`randnla::hmt_frobenius_bound`] /
//!   [`randnla::power_iteration_factor`] / [`randnla::jl_failure_probability`]）。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的奇异值谱与秩预算。本 crate 不读 safetensors/GGUF payload，
//! 不加载任何模型，不构造矩阵，也不实现 SVD（那是 J1 / 后端的事）。
//! 真实模型的谱 ⇒ `needs_backend`（缺 L1 `weights.spectrum`）。
//!
//! # 诚实边界
//!
//! `p < 2` ⇒ `undetermined(oversampling_too_small)`（HMT 界要求 `p > 1`）；
//! 谱长 ≤ `k`（无尾部）⇒ `undetermined(no_tail)`；
//! `σ_k ≤ 0` 时幂迭代改进因子无定义 ⇒ `undetermined(spectral_gap_degenerate)`；
//! JL 的 `c ≤ 0` / `ε ∉ (0,1)` / `m = 0` ⇒ `undetermined`。
//! **不发明界**：幂迭代改进因子是 HMT §10.5 的谱间隙启发式，单独登记、不并进定理界。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod randnla;
pub mod schema;

pub use randnla::{
    eckart_young_bound, evaluate_randnla, hmt_frobenius_bound, jl_failure_probability,
    power_iteration_factor, request_from_spectrum, BoundNorm, RandnlaBound, RandnlaError,
    RandnlaParams, RandnlaRequest, SpectrumPort,
};

/// 随机化 NLA 界请求端口的载荷标识。
pub const SCHEMA_RANDNLA_BOUND_REQUEST: &str = "atlas.randnla_bound_request/1";

/// 谱端口伴随声明（E2 接线）：`k`/`p`/`q` 是调用方决策，不由谱推断。
pub const SCHEMA_RANDNLA_BOUND_PARAMS: &str = "atlas.randnla_bound_params/1";
/// 随机化 NLA 界读数的 schema 标识。
pub const SCHEMA_RANDNLA_BOUND: &str = "atlas.randnla_bound/1";

#[cfg(test)]
mod tests;
