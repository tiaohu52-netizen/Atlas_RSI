//! 局部 Rademacher 复杂度与快速率（K 系列 K83 裁决接入）。
//!
//! K83 的裁决是 `schema`：对象是「一族局部复杂度与快速率的闭式/数值公式」+
//! 「一个把各项分成 `computable_from_KA0_KA1` / `needs_backend` / `undetermined` 的可算性分级」
//! + 「一份局部 vs 全局界差距的 L3 登记」。本模块把裁决落成：
//!
//! - **精确枚举**（[`exact_rademacher_enum`] / [`exact_local_rademacher_enum`]）：
//!   `R_n(F) = E_σ max_j |(1/n)Σ_i σ_i f_j(Z_i)|`，枚举全部 `2^n` 个符号模式（`n ≤ 16`）；
//! - **局部 Massart 界**（[`local_massart_bound`]）：`c·sqrt(2 ln(2N_r)/n)`（两尾联合界形式）；
//! - **Khintchine–Kahane 界**（[`khintchine_bound`]）：`B·X_max/√n`（前提 `‖x_i‖₂ ≤ X_max`）；
//! - **Dudley 熵积分**（[`dudley_entropy_integral_l2_ball`] / [`dudley_entropy_integral_power`]）：
//!   `ℓ2` 球闭式与幂律覆盖的闭式（都归到上不完全 Γ 函数）；
//! - **局部 vs 全局差距**（[`local_global_gap`]）：`c·sqrt(2/n)(sqrt(ln(2N)) − sqrt(ln(2N_r)))`；
//! - **Bernstein 谓词与快速率界**（[`bernstein_condition`] / [`fast_rate_bound`] / [`subroot_fixed_point`]）；
//! - **集中不等式**（[`mcdiarmid_bound`] / [`talagrand_bound`]）；
//! - **可算性分级**（[`complexity_profile`]）。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的函数值矩阵、覆盖数声明与参数。本模块不读任何权重 payload，
//! 不加载任何模型，不训练；真实对象的经验局部 Rademacher / 学习后类复杂度 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! `n > 16` ⇒ `undetermined(enumeration_size_exceeded)`（`2^n` 枚举超出本线自限）；
//! 局部集为空 ⇒ `missing(local_set_empty)`；`β ∉ (0,1]` / `δ ∉ (0,1)` / `K ≤ 0` /
//! `c_D ≤ 0` ⇒ `undetermined`；界 `> c` 或 `> 1` ⇒ 读数保留但标 `vacuous`。
//!
//! # 公式单一实现
//!
//! 可登记的标量闭式经 `atlas_compute::eval_scalar` 取值，失败如实 `undetermined`，不回退手写算式：
//! 局部 Massart（`learn_local_massart_bound`）、Khintchine–Kahane（`learn_khintchine_bound`）、
//! McDiarmid（`learn_mcdiarmid_bound`）、Talagrand（`learn_talagrand_bound`）、
//! 局部 vs 全局差距（`learn_local_global_gap`）、`β=1` sub-root 不动点
//! （`learn_subroot_fixed_point`）、Dudley `ℓ2` 球闭式
//! （`learn_dudley_entropy_integral_l2_ball`，其中 `Γ(3/2, ln 3)` 取登记常数
//! `learn_gamma_3_2_log3`）、快速率指数 `1/(2−β)`（`learn_fast_rate_exponent`）。
//!
//! **仍然只能落在 Rust 的量**：`2^n` 精确枚举（[`exact_rademacher_enum`] /
//! [`exact_local_rademacher_enum`]）、上不完全 Γ 的级数（[`upper_incomplete_gamma_3_2`]，
//! 自变量随声明变化）、幂律覆盖熵积分（[`dudley_entropy_integral_power`]）、
//! 快速率界与 Bernstein 谓词（变量指数 `1/(2−β)`、`Pf^{2−β}`；
//! `learn_fast_rate_bound` / `learn_bernstein_condition` 刻意未登记，
//! 由 `atlas-formula/tests/localrad.rs` 钉住）。这些是**唯一实现**，不是影子算式。

mod entropy;
mod enumeration;
mod error;
mod evaluate;
mod fast_rate;
mod types;

pub use entropy::*;
pub use enumeration::*;
pub use error::*;
pub use evaluate::*;
pub use fast_rate::*;
pub use types::*;

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, LocalradError> {
    atlas_compute::eval_scalar(name, args).map_err(LocalradError::from)
}

impl From<atlas_compute::ExecFailure> for LocalradError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        LocalradError::Undetermined(failure.reason().to_string())
    }
}

