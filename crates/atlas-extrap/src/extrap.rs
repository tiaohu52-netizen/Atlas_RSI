//! 长度外推的注意力衰减与分布位移（K 系列 K71 裁决接入）。
//!
//! K71 的裁决是 `边`：对象是「ALiBi 的几何衰减梯（斜率、半质量距离、饱和长度、截断几何熵 /
//! 窗内质量）、RoPE 族外推的谱拉伸与可判别性位移、以及『RoPE 族在 iid 零模型下无编码决定的衰减』
//! 这一负结果」这组闭式函数。本模块把裁决落成：
//!
//! - 一份**外推声明** [`LengthExtrapolation`]（L0）与三份产物
//!   （[`AlibiDecay`] / [`RopeExtrapolation`] / [`AttentionLengthShift`]）；
//! - 一个 estimator 词表项：`length_extrapolation_shift`（与 `numeric_reduction`（K0）、
//!   `analytic_null_model`（K9）、`analytic_moe_load`（K69）、`local_rademacher`（K83）分列）；
//! - 三态 [`ExtrapError`]。
//!
//! # 零模型、零 payload
//!
//! 输入是 K3 已接入的架构声明字段（`n_heads` / `rope_theta` / `rope_dim` / YaRN 参数）
//! 加上**外推声明**（`method` / `l_train` / `l_test` / `eps_sat` / `window`）。
//! 本模块不读任何权重 payload，不加载任何模型，不执行前向。
//!
//! # 诚实边界
//!
//! `d` 奇 ⇒ `undetermined(rope_dim_odd)`；`b ≤ 0` / `b = 1` ⇒ `undetermined(degenerate_spectrum)`；
//! `s ≤ 0` ⇒ `undetermined(nonpositive_scale)`；NTK `d ≤ 2` ⇒ `undetermined(ntk_requires_d_gt_2)`；
//! `L_test < L_train` ⇒ `undetermined(not_extrapolation)`；YaRN `β_fast ≤ β_slow` ⇒
//! `undetermined(beta_order)`；真实模型的距离衰减 ⇒ `needs_backend`（负结果：零模型下
//! `Var(q·R(Δ)k) = d·σ⁴` 与 Δ 无关）。
//!
//! # 公式单一实现
//!
//! 可登记的标量闭式子集经 `atlas_compute::eval_scalar` 取值，失败如实 `undetermined`，不回退手写算式：
//! 均匀零模型熵 / 窗内质量 / TV（`length_null_entropy` / `length_null_mass` / `length_tv_null`）、
//! PI 与 NTK 的闭式几何平均拉伸（`length_geo_mean_stretch_pi` / `length_geo_mean_stretch_ntk`）、
//! 零模型分数方差 `d·σ⁴`（复用 K3 已登记的 `arch_logit_variance_unscaled`，不重复登记同义公式）。
//!
//! **仍然只能落在 Rust 的量**（`atlas-formula/tests/extrap.rs` 钉住未登记）：ALiBi 斜率
//! `2^{−8h/n}`、截断几何的 `r^Δ` 族（`E[Δ]` / `H` / `M(D)` / `D_{1/2}` / `L_sat` / TV）、
//! RoPE 的 `θ_j = b^{−2j/d}` 与 NTK/YaRN 逐频率拉伸（变量指数）、可判别性
//! `d(Δ) = 2√(Σ sin²(θ_jΔ/2))`（`sin` + 逐元素平方求和）、`L_sat` 的 `ceil`（语言无该内核）。
//! 这些是**唯一实现**，不是影子算式；`length_half_mass_asymptotic` 是 `i→∞` 端点，
//! 本 crate 报有限 `i` 的 `D_{1/2}`，不拿端点公式冒充。

mod alibi;
mod error;
mod evaluate;
mod rope;
mod types;

pub use alibi::*;
pub use error::*;
pub use evaluate::*;
pub use rope::*;
pub use types::*;

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, ExtrapError> {
    atlas_compute::eval_scalar(name, args).map_err(ExtrapError::from)
}

impl From<atlas_compute::ExecFailure> for ExtrapError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        ExtrapError::Undetermined(failure.reason().to_string())
    }
}

