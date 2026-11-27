//! atlas-extrap —— 长度外推的注意力衰减与分布位移（K 系列 K71 裁决的接入）。
//!
//! K71 的裁决是 `边`：对象是「ALiBi 的几何衰减梯、RoPE 族外推的谱拉伸与可判别性位移、
//! 以及『RoPE 族在 iid 零模型下无编码决定的衰减』这一负结果」这组闭式函数。
//! 本 crate 把裁决落成：
//!
//! - 四份 kind：[`schema::SCHEMA_LENGTH_EXTRAPOLATION`]（外推声明，L0）、
//!   [`schema::SCHEMA_ALIBI_DECAY`]、[`schema::SCHEMA_ROPE_EXTRAPOLATION`]、
//!   [`schema::SCHEMA_ATTENTION_LENGTH_SHIFT`]；
//! - 一个 estimator 词表项：`length_extrapolation_shift`（与 `numeric_reduction`（K0）、
//!   `analytic_null_model`（K9）、`analytic_moe_load`（K69）、`local_rademacher`（K83）分列）；
//! - 一组纯函数（[`extrap::alibi_slopes`] / [`extrap::truncated_geometric_entropy`] /
//!   [`extrap::ntk_thetas`] / [`extrap::discriminability`] …）。
//!
//! # 零模型、零 payload
//!
//! 输入是 K3 已接入的架构声明字段与**外推声明**。本 crate 不读任何权重 payload，
//! 不加载任何模型，不执行前向。
//!
//! # 诚实边界
//!
//! **负结果**：PI/NTK/YaRN 的注意力分数随距离的衰减**不是编码的性质**——iid 零模型下
//! `Var(q·R(Δ)k) = d·σ⁴` 与 Δ 无关（[`extrap::zero_model_score_variance`]）。真实距离衰减
//! 只能来自学到的 q/k 结构（L1）或实际激活（L2）⇒ `needs_backend`。
//!
//! `d` 奇 ⇒ `undetermined(rope_dim_odd)`；NTK `d ≤ 2` ⇒ `undetermined(ntk_requires_d_gt_2)`；
//! `L_test < L_train` ⇒ `undetermined(not_extrapolation)`；YaRN `β_fast ≤ β_slow` ⇒
//! `undetermined(beta_order)`；`ε ∉ (0,2)` ⇒ `undetermined(eps_out_of_range)`。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod extrap;
pub mod schema;

pub use extrap::{
    alibi_slopes, discriminability, evaluate_alibi_decay, evaluate_length_shift,
    evaluate_rope_extrapolation, half_mass_distance, initial_slope, ntk_thetas, null_entropy,
    null_mass, null_tv, pi_thetas, rope_thetas, rope_wavelengths, saturation_length,
    truncated_geometric_entropy, truncated_geometric_mass, truncated_geometric_mean, tv_shift,
    yarn_thetas, zero_model_score_variance, AlibiDecay, AttentionLengthShift,
    DiscriminabilityPoint, ExtrapolationMethod, ExtrapError, LengthExtrapolation, MinPairwiseDistance,
    NullReference, RopeExtrapolation, SaturationVerdict,
};

/// 外推声明的 schema 标识。
pub const SCHEMA_LENGTH_EXTRAPOLATION: &str = "atlas.length_extrapolation/1";
/// ALiBi 衰减读数的 schema 标识。
pub const SCHEMA_ALIBI_DECAY: &str = "atlas.alibi_decay/1";
/// RoPE 外推读数的 schema 标识。
pub const SCHEMA_ROPE_EXTRAPOLATION: &str = "atlas.rope_extrapolation/1";
/// 注意力长度位移读数的 schema 标识。
pub const SCHEMA_ATTENTION_LENGTH_SHIFT: &str = "atlas.attention_length_shift/1";

#[cfg(test)]
mod tests;
