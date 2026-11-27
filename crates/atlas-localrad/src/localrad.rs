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

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{
    SCHEMA_COMPLEXITY_PROFILE, SCHEMA_FAST_RATE_BOUND, SCHEMA_FAST_RATE_REQUEST,
    SCHEMA_LOCAL_RADEMACHER, SCHEMA_LOCAL_RADEMACHER_REQUEST,
};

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

/// 枚举自限：`2^n` 个符号模式，`n ≤ 16`（`2^16 = 65536`）。
pub const MAX_ENUMERATION_N: u32 = 16;

/// 上不完全 Γ 函数的级数截断项数。
const GAMMA_SERIES_TERMS: usize = 200;

/// 求值失败：三态，携带原因（禁止项 5 的代码级落实）。
#[derive(Debug, Clone, PartialEq)]
pub enum LocalradError {
    /// 必需输入缺失（缺哪个字段、谁能生产）。
    Missing(String),
    /// 数学不适用 / 前提不成立（已算出的部分保留）。
    Undetermined(String),
    /// 需要 L1 数据 / L2 前向 / L5 训练产物。
    NeedsBackend(String),
}

impl LocalradError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        LocalradError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        LocalradError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        LocalradError::NeedsBackend(reason.into())
    }
    /// 原因字符串（供 adapter 写进 issue）。
    pub fn reason(&self) -> &str {
        match self {
            LocalradError::Missing(reason)
            | LocalradError::Undetermined(reason)
            | LocalradError::NeedsBackend(reason) => reason,
        }
    }
}

/// 上不完全 Γ 函数 `Γ(3/2, x) = Γ(3/2) − x^{3/2}·Σ_{k≥0} (−x)^k/(k!·(3/2+k))`。
///
/// 两条独立路径（级数 / Simpson 数值积分）在 K83 demo 里互证到 `2.16e-13`。
pub fn upper_incomplete_gamma_3_2(x: f64) -> Result<f64, LocalradError> {
    if x < 0.0 {
        return Err(LocalradError::undetermined(format!(
            "gamma_undefined: x = {x} < 0"
        )));
    }
    let gamma_3_2 = std::f64::consts::PI.sqrt() / 2.0;
    if x == 0.0 {
        return Ok(gamma_3_2);
    }
    let x32 = x.powf(1.5);
    let mut term = 1.0f64 / 1.5f64;
    let mut sum = term;
    for k in 1..GAMMA_SERIES_TERMS {
        // term_k = (−x)^k / (k!·(3/2+k))
        term *= -x / (k as f64) * (1.5 + (k - 1) as f64) / (1.5 + k as f64);
        sum += term;
        if term.abs() < 1e-18 * sum.abs().max(1.0) {
            break;
        }
    }
    Ok(gamma_3_2 - x32 * sum)
}

/// 精确（全局）Rademacher 复杂度：枚举 `2^n` 个符号模式。
pub fn exact_rademacher_enum(values: &[Vec<f64>], n: u32) -> Result<f64, LocalradError> {
    if n == 0 || n > MAX_ENUMERATION_N {
        return Err(LocalradError::undetermined(format!(
            "enumeration_size_exceeded: n={n} 不在 [1,{MAX_ENUMERATION_N}]（2^n 枚举超出本线自限）"
        )));
    }
    if values.is_empty() {
        return Err(LocalradError::missing("values_empty: 函数类为空"));
    }
    let total = 1u64 << n;
    let mut acc = 0.0f64;
    for pattern in 0..total {
        let mut best = 0.0f64;
        for row in values {
            if row.len() as u32 != n {
                return Err(LocalradError::undetermined(format!(
                    "ragged_values: 某行宽度 {} ≠ n {}",
                    row.len(),
                    n
                )));
            }
            let mut sum = 0.0f64;
            for i in 0..n {
                let sign = if (pattern >> i) & 1 == 1 { 1.0 } else { -1.0 };
                sum += sign * row[i as usize];
            }
            best = best.max(sum.abs() / n as f64);
        }
        acc += best;
    }
    Ok(acc / total as f64)
}

/// 精确**局部** Rademacher 复杂度：局部集 `{j : Pf_j² ≤ r²}` 上的枚举。
pub fn exact_local_rademacher_enum(
    values: &[Vec<f64>],
    pf2: &[f64],
    r: f64,
) -> Result<f64, LocalradError> {
    if values.len() != pf2.len() {
        return Err(LocalradError::undetermined(format!(
            "pf2_length_mismatch: pf2 长度 {} ≠ 函数数 {}",
            pf2.len(),
            values.len()
        )));
    }
    let r2 = r * r;
    let local: Vec<Vec<f64>> = values
        .iter()
        .zip(pf2.iter())
        .filter(|(_, &p)| p <= r2)
        .map(|(row, _)| row.clone())
        .collect();
    if local.is_empty() {
        return Err(LocalradError::missing(format!(
            "local_set_empty: F_r = ∅（r={r} 之下没有函数）"
        )));
    }
    exact_rademacher_enum(&local, values[0].len() as u32)
}

/// 局部 Massart 界 `c·sqrt(2 ln(2N_r)/n)`（两尾联合界形式）：数学定义唯一来源是公式
/// `learn_local_massart_bound`，生产路径经求值器取值。
pub fn local_massart_bound(c: f64, n: u32, local_set_size: u32) -> Result<f64, LocalradError> {
    if n == 0 {
        return Err(LocalradError::undetermined("n_zero: 样本量 n=0"));
    }
    if local_set_size == 0 {
        return Err(LocalradError::missing(
            "local_set_size_zero: N_r = 0 ⇒ 局部类为空",
        ));
    }
    if !(c >= 0.0 && c.is_finite()) {
        return Err(LocalradError::undetermined(format!(
            "c_invalid: 一致上界 c={c} 必须非负有限"
        )));
    }
    eval_scalar(
        "learn_local_massart_bound",
        &[
            atlas_formula::Value::Scalar(c),
            atlas_formula::Value::Scalar(n as f64),
            atlas_formula::Value::Scalar(local_set_size as f64),
        ],
    )
}

/// Khintchine–Kahane 范数 Rademacher 界 `B·X_max/√n`（前提 `‖x_i‖₂ ≤ X_max`）：
/// 数学定义唯一来源是公式 `learn_khintchine_bound`，生产路径经求值器取值。
pub fn khintchine_bound(b: f64, x_max: f64, n: u32) -> Result<f64, LocalradError> {
    if n == 0 {
        return Err(LocalradError::undetermined("n_zero: 样本量 n=0"));
    }
    if !(b >= 0.0 && b.is_finite()) || !(x_max >= 0.0 && x_max.is_finite()) {
        return Err(LocalradError::undetermined(format!(
            "khintchine_invalid: B={b}、X_max={x_max} 必须非负有限"
        )));
    }
    eval_scalar(
        "learn_khintchine_bound",
        &[
            atlas_formula::Value::Scalar(b),
            atlas_formula::Value::Scalar(x_max),
            atlas_formula::Value::Scalar(n as f64),
        ],
    )
}

/// Dudley 熵积分 `ℓ2` 球闭式 `(C_D/√n)·3·B·X_max·√d·Γ(3/2, ln 3)`：数学定义唯一来源是
/// 公式 `learn_dudley_entropy_integral_l2_ball`（其中 `Γ(3/2, ln 3)` 由登记常数
/// `learn_gamma_3_2_log3` 给出），生产路径经求值器取值。
pub fn dudley_entropy_integral_l2_ball(
    c_d: f64,
    b: f64,
    x_max: f64,
    d: u32,
    n: u32,
) -> Result<f64, LocalradError> {
    if n == 0 || d == 0 {
        return Err(LocalradError::undetermined(
            "dudley_invalid: n 与 d 必须 ≥ 1",
        ));
    }
    if !(c_d > 0.0 && c_d.is_finite())
        || !(b > 0.0 && b.is_finite())
        || !(x_max > 0.0 && x_max.is_finite())
    {
        return Err(LocalradError::undetermined(format!(
            "dudley_invalid: C_D={c_d}、B={b}、X_max={x_max} 必须为正有限"
        )));
    }
    eval_scalar(
        "learn_dudley_entropy_integral_l2_ball",
        &[
            atlas_formula::Value::Scalar(c_d),
            atlas_formula::Value::Scalar(b),
            atlas_formula::Value::Scalar(x_max),
            atlas_formula::Value::Scalar(d as f64),
            atlas_formula::Value::Scalar(n as f64),
        ],
    )
}

/// Dudley 熵积分（幂律覆盖 `N(ε) = (ε/ε0)^{−p}`）闭式
/// `(C_D/√n)·ε0·√p·Γ(3/2, ln(ε0/diam))`。
pub fn dudley_entropy_integral_power(
    c_d: f64,
    eps0: f64,
    p: f64,
    diam: f64,
    n: u32,
) -> Result<f64, LocalradError> {
    if n == 0 {
        return Err(LocalradError::undetermined("n_zero: 样本量 n=0"));
    }
    if !(c_d > 0.0 && c_d.is_finite())
        || !(eps0 > 0.0 && eps0.is_finite())
        || !(p > 0.0 && p.is_finite())
    {
        return Err(LocalradError::undetermined(format!(
            "dudley_power_invalid: C_D={c_d}、eps0={eps0}、p={p} 必须为正有限"
        )));
    }
    if !(diam > 0.0 && diam <= eps0) {
        return Err(LocalradError::undetermined(format!(
            "dudley_power_invalid: diam={diam} 必须落在 (0, eps0={eps0}]"
        )));
    }
    let gamma = upper_incomplete_gamma_3_2((eps0 / diam).ln())?;
    Ok((c_d / (n as f64).sqrt()) * eps0 * p.sqrt() * gamma)
}

/// 局部 vs 全局差距 `c·sqrt(2/n)·(sqrt(ln(2N)) − sqrt(ln(2N_r)))`（L3 派生量）：
/// 数学定义唯一来源是公式 `learn_local_global_gap`，生产路径经求值器取值。
pub fn local_global_gap(c: f64, n: u32, n_total: u32, n_local: u32) -> Result<f64, LocalradError> {
    if n == 0 {
        return Err(LocalradError::undetermined("n_zero: 样本量 n=0"));
    }
    if n_local == 0 || n_total < n_local {
        return Err(LocalradError::undetermined(format!(
            "gap_invalid: 需要 1 ≤ N_r ≤ N，收到 N_r={n_local}、N={n_total}"
        )));
    }
    if !(c >= 0.0 && c.is_finite()) {
        return Err(LocalradError::undetermined(format!(
            "c_invalid: 一致上界 c={c} 必须非负有限"
        )));
    }
    eval_scalar(
        "learn_local_global_gap",
        &[
            atlas_formula::Value::Scalar(c),
            atlas_formula::Value::Scalar(n as f64),
            atlas_formula::Value::Scalar(n_total as f64),
            atlas_formula::Value::Scalar(n_local as f64),
        ],
    )
}

/// Bernstein 条件谓词 `Pf² ≤ K·(Pf)^{2−β}`（纯算术判定）。
pub fn bernstein_condition(pf: f64, pf2: f64, k: f64, beta: f64) -> Result<bool, LocalradError> {
    if !(beta > 0.0 && beta <= 1.0) {
        return Err(LocalradError::undetermined(format!(
            "beta_out_of_range: β={beta} 不在 (0,1]"
        )));
    }
    if !(k > 0.0 && k.is_finite()) {
        return Err(LocalradError::undetermined(format!(
            "k_not_positive: K={k} 必须为正"
        )));
    }
    if !(pf >= 0.0 && pf.is_finite()) || !(pf2 >= 0.0 && pf2.is_finite()) {
        return Err(LocalradError::undetermined(format!(
            "pf_invalid: Pf={pf}、Pf²={pf2} 必须非负有限"
        )));
    }
    if pf == 0.0 {
        return Ok(pf2 == 0.0);
    }
    Ok(pf2 <= k * pf.powf(2.0 - beta))
}

/// 快速率界 `C_β·K^{1/(2−β)}·(ln(1/δ)/n)^{1/(2−β)}`。
///
/// 指数 `1/(2−β)` 的数学定义唯一来源是公式 `learn_fast_rate_exponent`，经求值器取值。
/// 界本身含**变量指数**，公式语言的 `pow` 只接受数字字面量指数，因此两次 `powf` 与
/// 乘法仍落在 Rust（`formulas/localrad.atlas` 文件头具名登记为未登记项，不冒充已登记）。
pub fn fast_rate_bound(
    n: u32,
    delta: f64,
    beta: f64,
    k: f64,
    c_beta: f64,
) -> Result<f64, LocalradError> {
    if n == 0 {
        return Err(LocalradError::undetermined("n_zero: 样本量 n=0"));
    }
    if !(delta > 0.0 && delta < 1.0) {
        return Err(LocalradError::undetermined(format!(
            "delta_out_of_range: δ={delta} 不在 (0,1)"
        )));
    }
    if !(beta > 0.0 && beta <= 1.0) {
        return Err(LocalradError::undetermined(format!(
            "beta_out_of_range: β={beta} 不在 (0,1]"
        )));
    }
    if !(k > 0.0 && k.is_finite()) {
        return Err(LocalradError::undetermined(format!(
            "k_not_positive: K={k} 必须为正"
        )));
    }
    if !(c_beta > 0.0 && c_beta.is_finite()) {
        return Err(LocalradError::undetermined(format!(
            "c_beta_not_positive: C_β={c_beta} 必须为正"
        )));
    }
    let exponent = eval_scalar(
        "learn_fast_rate_exponent",
        &[atlas_formula::Value::Scalar(beta)],
    )?;
    Ok(c_beta * k.powf(exponent) * ((1.0 / delta).ln() / n as f64).powf(exponent))
}

/// `β=1` sub-root 不动点 `r* = c²·K·ln(1/δ)/n`：数学定义唯一来源是公式
/// `learn_subroot_fixed_point`，生产路径经求值器取值。
pub fn subroot_fixed_point(c: f64, k: f64, n: u32, delta: f64) -> Result<f64, LocalradError> {
    if n == 0 {
        return Err(LocalradError::undetermined("n_zero: 样本量 n=0"));
    }
    if !(delta > 0.0 && delta < 1.0) {
        return Err(LocalradError::undetermined(format!(
            "delta_out_of_range: δ={delta} 不在 (0,1)"
        )));
    }
    if !(c >= 0.0 && c.is_finite()) || !(k > 0.0 && k.is_finite()) {
        return Err(LocalradError::undetermined(format!(
            "subroot_invalid: c={c}、K={k} 必须非负 / 为正"
        )));
    }
    eval_scalar(
        "learn_subroot_fixed_point",
        &[
            atlas_formula::Value::Scalar(c),
            atlas_formula::Value::Scalar(k),
            atlas_formula::Value::Scalar(n as f64),
            atlas_formula::Value::Scalar(delta),
        ],
    )
}

/// McDiarmid 集中界 `2·exp(−t²/(2nc²))`：数学定义唯一来源是公式 `learn_mcdiarmid_bound`，
/// 生产路径经求值器取值（小 `t` 下界会空泛 >1，由调用方标 `vacuous`）。
pub fn mcdiarmid_bound(n: u32, c: f64, t: f64) -> Result<f64, LocalradError> {
    if n == 0 {
        return Err(LocalradError::undetermined("n_zero: 样本量 n=0"));
    }
    if !(c > 0.0 && c.is_finite()) || !(t > 0.0 && t.is_finite()) {
        return Err(LocalradError::undetermined(format!(
            "mcdiarmid_invalid: c={c}、t={t} 必须为正有限"
        )));
    }
    eval_scalar(
        "learn_mcdiarmid_bound",
        &[
            atlas_formula::Value::Scalar(n as f64),
            atlas_formula::Value::Scalar(c),
            atlas_formula::Value::Scalar(t),
        ],
    )
}

/// Talagrand 型集中界 `exp(−t²/(2(v + c_T·t)))`：数学定义唯一来源是公式
/// `learn_talagrand_bound`，生产路径经求值器取值。
pub fn talagrand_bound(t: f64, v: f64, c_t: f64) -> Result<f64, LocalradError> {
    if !(t > 0.0 && t.is_finite()) || !(v >= 0.0 && v.is_finite()) || !(c_t > 0.0 && c_t.is_finite())
    {
        return Err(LocalradError::undetermined(format!(
            "talagrand_invalid: t={t}、v={v}、c_T={c_t} 需要 t>0、v≥0、c_T>0"
        )));
    }
    eval_scalar(
        "learn_talagrand_bound",
        &[
            atlas_formula::Value::Scalar(t),
            atlas_formula::Value::Scalar(v),
            atlas_formula::Value::Scalar(c_t),
        ],
    )
}

/// 局部 Rademacher 请求（输入端口 `atlas.local_rademacher_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default, JsonSchema)]
pub struct LocalRademacherRequest {
    /// 估计量选择（数据字段，不是算子分支）。
    pub method: String,
    /// 样本量。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,
    /// 函数类一致上界 `|f| ≤ c`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub c: Option<f64>,
    /// 显式函数值 `f_j(Z_i)`（精确枚举用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub values: Option<Vec<Vec<f64>>>,
    /// 每个函数的 `Pf_j²`（局部化用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pf2: Option<Vec<f64>>,
    /// 局部半径。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub r: Option<f64>,
    /// Dudley 常数（**输入**，代表值 12）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub c_d: Option<f64>,
    /// 线性类参数 `B`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b: Option<f64>,
    /// 线性类参数 `X_max`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x_max: Option<f64>,
    /// 输入维数 `d`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub d: Option<u32>,
    /// 幂律覆盖参数 `ε0`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eps0: Option<f64>,
    /// 幂律覆盖指数 `p`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p: Option<f64>,
    /// 熵积分直径。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diam: Option<f64>,
}

/// 局部 Rademacher 读数（产物 `atlas.local_rademacher/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LocalRademacher {
    /// 产物 schema 标识。
    pub schema: String,
    /// 实际使用的估计量。
    pub method: String,
    /// 复杂度值。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rademacher_value: Option<f64>,
    /// 局部集大小。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_set_size: Option<u32>,
    /// 空泛标记（界 `> c` 或 `> 1`）。
    pub vacuous: bool,
    /// 成立条件合取。
    pub conditions: Value,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 表行 id + 文献 + 输入来源。
    pub provenance: Value,
}

/// 快速率请求（输入端口 `atlas.fast_rate_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default, JsonSchema)]
pub struct FastRateRequest {
    /// 样本量。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,
    /// 置信参数 `δ`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta: Option<f64>,
    /// Bernstein 指数 `β`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beta: Option<f64>,
    /// Bernstein 常数 `K`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k: Option<f64>,
    /// 快速率常数 `C_β`（**输入**，不主张逐字唯一）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub c_beta: Option<f64>,
    /// 单个函数的 `Pf`（Bernstein 谓词用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pf: Option<f64>,
    /// 单个函数的 `Pf²`（Bernstein 谓词用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pf2: Option<f64>,
}

/// 快速率界读数（产物 `atlas.fast_rate_bound/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FastRateBound {
    /// 产物 schema 标识。
    pub schema: String,
    /// 界值。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bound_value: Option<f64>,
    /// 指数 `1/(2−β)`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exponent: Option<f64>,
    /// Bernstein 条件是否成立。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bernstein_holds: Option<bool>,
    /// 空泛标记。
    pub vacuous: bool,
    /// 成立条件合取。
    pub conditions: Value,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 表行 id + 文献 + 输入来源。
    pub provenance: Value,
}

/// 可算性分级（产物 `atlas.complexity_profile/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ComplexityProfile {
    /// 产物 schema 标识。
    pub schema: String,
    /// 被分级的项。
    pub term: String,
    /// `computable_from_KA0_KA1` / `needs_backend` / `undetermined`。
    pub grade: String,
    /// `needs_backend` 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required_level: Option<String>,
    /// 分级理由。
    pub reason: String,
    /// 只到 KA0/KA1 时已算出的部分。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub already_computed: Option<String>,
}

/// 由请求产出局部 Rademacher 读数。
pub fn evaluate_local_rademacher(
    request: &LocalRademacherRequest,
) -> Result<LocalRademacher, LocalradError> {
    let mut conditions = serde_json::Map::new();
    // 逐方法记录实际绑定的公式：只有可登记的标量闭式才进公式，枚举/级数留在 Rust。
    let mut formula_bindings = serde_json::Map::new();
    let method = request.method.as_str();
    let (value, local_set_size) = match method {
        "exact_enum" => {
            let values = request
                .values
                .as_ref()
                .ok_or_else(|| LocalradError::missing("values: 精确枚举需要显式函数值"))?;
            let n = request
                .n
                .ok_or_else(|| LocalradError::missing("n: 精确枚举需要样本量"))?;
            let value = exact_rademacher_enum(values, n)?;
            conditions.insert("enumeration_within_limit".into(), json!(n <= MAX_ENUMERATION_N));
            (Some(value), Some(values.len() as u32))
        }
        "local_massart" => {
            let c = request
                .c
                .ok_or_else(|| LocalradError::missing("c: 局部 Massart 界需要一致上界 c"))?;
            let n = request
                .n
                .ok_or_else(|| LocalradError::missing("n: 局部 Massart 界需要样本量"))?;
            let local = request
                .pf2
                .as_ref()
                .and_then(|pf2| request.r.map(|r| pf2.iter().filter(|&&p| p <= r * r).count()))
                .ok_or_else(|| {
                    LocalradError::missing("pf2/r: 局部 Massart 界需要局部集大小")
                })? as u32;
            let value = local_massart_bound(c, n, local)?;
            formula_bindings.insert(
                "rademacher_value".into(),
                json!("learn_local_massart_bound"),
            );
            conditions.insert("local_set_nonempty".into(), json!(local > 0));
            (Some(value), Some(local))
        }
        "dudley_entropy" => {
            let c_d = request
                .c_d
                .ok_or_else(|| LocalradError::missing("c_d: 熵积分需要 Dudley 常数"))?;
            let n = request
                .n
                .ok_or_else(|| LocalradError::missing("n: 熵积分需要样本量"))?;
            let value = match (
                request.b,
                request.x_max,
                request.d,
                request.eps0,
                request.p,
                request.diam,
            ) {
                (Some(b), Some(x_max), Some(d), _, _, _) => {
                    formula_bindings.insert(
                        "rademacher_value".into(),
                        json!("learn_dudley_entropy_integral_l2_ball"),
                    );
                    dudley_entropy_integral_l2_ball(c_d, b, x_max, d, n)?
                }
                (_, _, _, Some(eps0), Some(p), Some(diam)) => {
                    // 幂律覆盖需要 Γ(3/2, ln(ε0/diam)) 的级数（自变量随声明变化）⇒ 未登记。
                    dudley_entropy_integral_power(c_d, eps0, p, diam, n)?
                }
                _ => {
                    return Err(LocalradError::missing(
                        "coverage: 熵积分需要 (B, X_max, d) 或 (eps0, p, diam)",
                    ))
                }
            };
            conditions.insert("coverage_declared".into(), json!(true));
            (Some(value), None)
        }
        "khintchine" => {
            let b = request
                .b
                .ok_or_else(|| LocalradError::missing("b: Khintchine 界需要线性类参数 B"))?;
            let x_max = request
                .x_max
                .ok_or_else(|| LocalradError::missing("x_max: Khintchine 界需要 X_max"))?;
            let n = request
                .n
                .ok_or_else(|| LocalradError::missing("n: Khintchine 界需要样本量"))?;
            let value = khintchine_bound(b, x_max, n)?;
            formula_bindings.insert("rademacher_value".into(), json!("learn_khintchine_bound"));
            conditions.insert("norm_bounded".into(), json!(true));
            (Some(value), None)
        }
        other => {
            return Err(LocalradError::undetermined(format!(
                "method_unknown: {other} 不在 {{exact_enum, local_massart, dudley_entropy, khintchine}}"
            )))
        }
    };

    let mut vacuous = false;
    if let Some(value) = value {
        vacuous = value > 1.0 || request.c.map(|c| value > c).unwrap_or(false);
    }
    conditions.insert("vacuous".into(), json!(vacuous));

    Ok(LocalRademacher {
        schema: SCHEMA_LOCAL_RADEMACHER.into(),
        method: request.method.clone(),
        rademacher_value: value,
        local_set_size,
        vacuous,
        conditions: Value::Object(conditions),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": match method {
                "exact_enum" => "local_rademacher",
                "local_massart" => "local_massart",
                "dudley_entropy" => "dudley_entropy_integral",
                "khintchine" => "khintchine_kahane",
                _ => "local_rademacher",
            },
            "source": "declared_inputs",
            "evaluator": "atlas_formula",
            "formula_bindings": Value::Object(formula_bindings.clone()),
            "formulas": formula_bindings
                .values()
                .filter_map(|value| value.as_str())
                .collect::<Vec<_>>(),
            "note": "显式函数值 / 显式覆盖数声明上的算术（synthetic-only / 零模型）；不读 payload、不训练。\
                     2^n 精确枚举、上不完全 Γ 级数与幂律覆盖熵积分是真算法/特殊函数，公式语言未登记，\
                     由本 crate 单一实现；vacuous 是 >1 / >c 判定（Rust）",
        }),
    })
}

/// 由请求产出快速率界读数。
pub fn evaluate_fast_rate(request: &FastRateRequest) -> Result<FastRateBound, LocalradError> {
    let mut conditions = serde_json::Map::new();
    let n = request
        .n
        .ok_or_else(|| LocalradError::missing("n: 快速率需要样本量"))?;
    let delta = request
        .delta
        .ok_or_else(|| LocalradError::missing("delta: 快速率需要置信参数 δ"))?;
    let beta = request
        .beta
        .ok_or_else(|| LocalradError::missing("beta: 快速率需要 Bernstein 指数 β"))?;
    let k = request
        .k
        .ok_or_else(|| LocalradError::missing("k: 快速率需要 Bernstein 常数 K"))?;
    let c_beta = request
        .c_beta
        .ok_or_else(|| LocalradError::missing("c_beta: 快速率需要常数 C_β"))?;
    conditions.insert("delta_in_range".into(), json!(delta > 0.0 && delta < 1.0));
    conditions.insert("beta_in_range".into(), json!(beta > 0.0 && beta <= 1.0));
    conditions.insert("k_positive".into(), json!(k > 0.0));

    let bernstein_holds = match (request.pf, request.pf2) {
        (Some(pf), Some(pf2)) => Some(bernstein_condition(pf, pf2, k, beta)?),
        _ => None,
    };
    if let Some(holds) = bernstein_holds {
        conditions.insert("bernstein_condition".into(), json!(holds));
    }

    let value = fast_rate_bound(n, delta, beta, k, c_beta)?;
    // 指数 `1/(2−β)` 是可登记的标量闭式（无变量指数）：数学定义唯一来源是公式
    // learn_fast_rate_exponent；界本身含变量指数，仍由 fast_rate_bound 单一实现。
    let exponent = eval_scalar(
        "learn_fast_rate_exponent",
        &[atlas_formula::Value::Scalar(beta)],
    )?;
    conditions.insert("vacuous".into(), json!(value > 1.0));

    Ok(FastRateBound {
        schema: SCHEMA_FAST_RATE_BOUND.into(),
        bound_value: Some(value),
        exponent: Some(exponent),
        bernstein_holds,
        vacuous: value > 1.0,
        conditions: Value::Object(conditions),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "fast_rate",
            "source": "declared_inputs",
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "exponent": "learn_fast_rate_exponent",
            },
            "note": "显式参数上的闭式算术（synthetic-only / 零模型）；不读 payload、不训练。\
                     界 C_β·K^{1/(2−β)}·(ln(1/δ)/n)^{1/(2−β)} 与 Bernstein 谓词含变量指数，\
                     公式语言未登记（learn_fast_rate_bound / learn_bernstein_condition 刻意不存在），\
                     由本 crate 单一实现",
        }),
    })
}

/// 可算性分级表：把 K83 的各项复杂度分成 KA0/KA1 可算 / 需要后端 / 不可判定。
pub fn complexity_profile(term: &str) -> Option<ComplexityProfile> {
    let profile = match term {
        "empirical_local_rademacher" => ComplexityProfile {
            schema: SCHEMA_COMPLEXITY_PROFILE.into(),
            term: term.into(),
            grade: "needs_backend".into(),
            required_level: Some("L1".into()),
            reason: "经验局部 Rademacher 需要真实样本上的函数值；本线只接显式给定的矩阵".into(),
            already_computed: Some("局部 Massart 界与 Dudley 熵积分（解析侧）可算".into()),
        },
        "exact_local_rademacher" => ComplexityProfile {
            schema: SCHEMA_COMPLEXITY_PROFILE.into(),
            term: term.into(),
            grade: "computable_from_KA0_KA1".into(),
            required_level: None,
            reason: "显式函数值 + n ≤ 16 ⇒ 2^n 枚举精确可得".into(),
            already_computed: Some("精确值与局部集大小".into()),
        },
        "local_massart_bound" => ComplexityProfile {
            schema: SCHEMA_COMPLEXITY_PROFILE.into(),
            term: term.into(),
            grade: "computable_from_KA0_KA1".into(),
            required_level: None,
            reason: "(c, n, N_r) 声明即可算（两尾联合界形式）".into(),
            already_computed: Some("界值".into()),
        },
        "dudley_entropy_integral" => ComplexityProfile {
            schema: SCHEMA_COMPLEXITY_PROFILE.into(),
            term: term.into(),
            grade: "computable_from_KA0_KA1".into(),
            required_level: None,
            reason: "覆盖数函数声明 + 常数 ⇒ 闭式（ℓ2 球 / 幂律）".into(),
            already_computed: Some("界值".into()),
        },
        "fast_rate_bound" => ComplexityProfile {
            schema: SCHEMA_COMPLEXITY_PROFILE.into(),
            term: term.into(),
            grade: "computable_from_KA0_KA1".into(),
            required_level: None,
            reason: "(n, δ, β, K, C_β) 声明即可算".into(),
            already_computed: Some("界值与指数".into()),
        },
        "excess_risk" => ComplexityProfile {
            schema: SCHEMA_COMPLEXITY_PROFILE.into(),
            term: term.into(),
            grade: "needs_backend".into(),
            required_level: Some("L5".into()),
            reason: "真实超额风险需要训练产物与真实数据分布".into(),
            already_computed: Some("快速率界（先验侧）可算".into()),
        },
        "learned_class_complexity" => ComplexityProfile {
            schema: SCHEMA_COMPLEXITY_PROFILE.into(),
            term: term.into(),
            grade: "needs_backend".into(),
            required_level: Some("L5".into()),
            reason: "学习后类复杂度依赖训练后的假设类".into(),
            already_computed: Some("先验界（VC / Massart / 熵积分）可算".into()),
        },
        "coverage_function" => ComplexityProfile {
            schema: SCHEMA_COMPLEXITY_PROFILE.into(),
            term: term.into(),
            grade: "undetermined".into(),
            required_level: None,
            reason: "覆盖数函数是**声明**而非可推导量：未声明时不可判定，不猜".into(),
            already_computed: None,
        },
        _ => return None,
    };
    Some(profile)
}

