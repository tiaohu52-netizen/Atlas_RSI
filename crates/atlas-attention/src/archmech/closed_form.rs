//! 闭式量：RoPE 频率与波长、位置分辨率、饱和阈值、熵界、秩界、GQA 整数商与字节数。
//!
//! 可登记的标量闭式经公共执行切片 `atlas_compute::eval_scalar` 取值，失败如实
//! `undetermined`，不回退手写算式；只能落在 Rust 的量（变量指数、单频角频率、
//! 整除判定、Nyquist 常数）在此是**唯一实现**，不是影子算式。

use crate::AttentionError;

use super::{eval_count, eval_scalar, PI};
/// RoPE 单频角频率 `θ_j = θ^{−2j/d_r}`。
pub fn rope_theta_j(rope_theta: f64, rope_dim: u32, j: u32) -> Result<f64, AttentionError> {
    if rope_theta <= 0.0 {
        return Err(AttentionError::undetermined(format!(
            "rope_theta_invalid: θ={rope_theta} 必须 > 0（b=0 或负数谱退化）"
        )));
    }
    if rope_dim == 0 {
        return Err(AttentionError::missing("rope_dim_zero: d_r 未声明或为 0"));
    }
    Ok(rope_theta.powf(-(2.0 * j as f64) / rope_dim as f64))
}

/// RoPE 波长 `λ_j = 2π / θ_j`。
pub fn wavelengths(rope_theta: f64, rope_dim: u32) -> Result<Vec<f64>, AttentionError> {
    if rope_dim == 0 {
        return Err(AttentionError::missing("rope_dim_zero: d_r 未声明或为 0"));
    }
    if rope_dim % 2 != 0 {
        return Err(AttentionError::undetermined(format!(
            "rope_dim_odd: d_r={rope_dim} 为奇 ⇒ 频率配对未定义"
        )));
    }
    let half = rope_dim / 2;
    let mut out = Vec::with_capacity(half as usize);
    for j in 0..half {
        let theta_j = rope_theta_j(rope_theta, rope_dim, j)?;
        out.push(2.0 * PI / theta_j);
    }
    Ok(out)
}

/// 相邻波长比 `λ_{j+1}/λ_j = θ^{−2/d_r}`。
pub fn wavelength_ratio(rope_theta: f64, rope_dim: u32) -> Result<f64, AttentionError> {
    if rope_dim == 0 {
        return Err(AttentionError::missing("rope_dim_zero: d_r 未声明或为 0"));
    }
    if rope_theta <= 0.0 {
        return Err(AttentionError::undetermined(format!(
            "rope_theta_invalid: θ={rope_theta} 必须 > 0"
        )));
    }
    Ok(rope_theta.powf(-2.0 / rope_dim as f64))
}

/// 精确混叠集：标准 RoPE 约定（`θ_j = θ^{−2j/d_r}`）下无精确混叠 ⇒ 空集。
pub fn exact_aliases(
    _rope_theta: f64,
    _rope_dim: u32,
    _max_delta: u32,
    _tol: f64,
) -> Result<Vec<u64>, AttentionError> {
    // 定理 1（K3 §1）：标准约定无精确混叠。负结果本身即结论。
    Ok(Vec::new())
}

/// cycles 约定的周期（位置单位）：`2π·factor`。YaRN 缩放因子与 RoPE 谱使用同一 factor。
/// 数学定义唯一来源是公式 `arch_cycles_period`，生产路径经求值器取值。
pub fn cycles_period(rope_dim: u32, yarn_factor: f64) -> Result<f64, AttentionError> {
    if rope_dim == 0 {
        return Err(AttentionError::missing("rope_dim_zero: d_r 未声明或为 0"));
    }
    if !yarn_factor.is_finite() || yarn_factor <= 0.0 {
        return Err(AttentionError::undetermined(format!(
            "yarn_factor_invalid: factor={yarn_factor} 必须为正有限"
        )));
    }
    // cycles 约定：θ_j = 1 ⇒ 周期 2π；YaRN 的频率缩放等价于把位置周期乘 factor。
    eval_scalar(
        "arch_cycles_period",
        &[atlas_formula::Value::Scalar(yarn_factor)],
    )
}

/// 缩放 logit 方差 `σ⁴`：数学定义唯一来源是公式 `arch_logit_variance_scaled`，
/// 生产路径经求值器取值。
pub fn logit_variance_scaled(sigma2: f64) -> Result<f64, AttentionError> {
    if sigma2 < 0.0 {
        return Err(AttentionError::missing(format!(
            "sigma2_negative: σ²={sigma2} < 0"
        )));
    }
    eval_scalar(
        "arch_logit_variance_scaled",
        &[atlas_formula::Value::Scalar(sigma2)],
    )
}

/// 未缩放 logit 方差 `d·σ⁴`：数学定义唯一来源是公式 `arch_logit_variance_unscaled`，
/// 生产路径经求值器取值。
pub fn logit_variance_unscaled(sigma2: f64, d: u32) -> Result<f64, AttentionError> {
    if sigma2 < 0.0 {
        return Err(AttentionError::missing(format!(
            "sigma2_negative: σ²={sigma2} < 0"
        )));
    }
    eval_scalar(
        "arch_logit_variance_unscaled",
        &[
            atlas_formula::Value::Scalar(sigma2),
            atlas_formula::Value::Scalar(d as f64),
        ],
    )
}

/// 饱和阈值 `R_sat = ln((n−1)(1−δ)/δ)`：数学定义唯一来源是公式
/// `arch_saturation_threshold`，生产路径经求值器取值。
pub fn saturation_threshold(n: u32, delta: f64) -> Result<f64, AttentionError> {
    if n < 2 {
        return Err(AttentionError::undetermined(format!(
            "n_lt_2: n={n} < 2 ⇒ 单 key 无需饱和判定"
        )));
    }
    if !(0.0 < delta && delta < 1.0) {
        return Err(AttentionError::missing(format!(
            "delta_out_of_range: δ={delta} 必须 ∈ (0,1)"
        )));
    }
    eval_scalar(
        "arch_saturation_threshold",
        &[
            atlas_formula::Value::Scalar(n as f64),
            atlas_formula::Value::Scalar(delta),
        ],
    )
}

/// 熵下界 `H ≥ ln(1 + (n−1)e^{−R})`：数学定义唯一来源是公式 `arch_entropy_lower_bound`，
/// 生产路径经求值器取值（`n = 1` 时公式自身给出 `ln 1 = 0`，不再手写端点）。
pub fn entropy_lower_bound(n: u32, range: f64) -> Result<f64, AttentionError> {
    if n == 0 {
        return Err(AttentionError::missing("n_zero: n=0 无 softmax"));
    }
    if range < 0.0 {
        return Err(AttentionError::missing(format!(
            "range_negative: R={range} < 0"
        )));
    }
    eval_scalar(
        "arch_entropy_lower_bound",
        &[
            atlas_formula::Value::Scalar(n as f64),
            atlas_formula::Value::Scalar(range),
        ],
    )
}

/// 线性注意力秩界 `min(d_feat, d_v)`：数学定义唯一来源是公式
/// `arch_linear_attention_rank_bound`，生产路径经求值器取值后回到整数端口。
pub fn rank_bound(d_feat: u32, d_v: u32) -> Result<u32, AttentionError> {
    let value = eval_count(
        "arch_linear_attention_rank_bound",
        &[
            atlas_formula::Value::Scalar(d_feat as f64),
            atlas_formula::Value::Scalar(d_v as f64),
        ],
    )?;
    Ok(value as u32)
}

/// 对偶界平方根 `sqrt(d_feat · d_v)`：数学定义唯一来源是公式
/// `arch_linear_attention_duality_sqrt`，生产路径经求值器取值。
pub fn duality_bound(d_feat: u32, d_v: u32) -> Result<f64, AttentionError> {
    if d_feat == 0 || d_v == 0 {
        return Err(AttentionError::missing(
            "dimension_zero: d_feat / d_v 未声明或为 0",
        ));
    }
    eval_scalar(
        "arch_linear_attention_duality_sqrt",
        &[
            atlas_formula::Value::Scalar(d_feat as f64),
            atlas_formula::Value::Scalar(d_v as f64),
        ],
    )
}

/// GQA 组大小 `g = n_q / n_kv`（要求整除）。
///
/// 这是**整数商 + 整除判定**（结构事实），不是实数闭式读数：实数压缩比由公式
/// `arch_gqa_compression_ratio` 给出（见 [`evaluate_gqa_quotient`]），本函数只负责商结构。
pub fn group_size(n_q: u32, n_kv: u32) -> Result<u32, AttentionError> {
    if n_kv == 0 {
        return Err(AttentionError::missing("n_kv_zero: KV 头数为 0"));
    }
    if n_q == 0 {
        return Err(AttentionError::missing("n_q_zero: 注意力头数为 0"));
    }
    if n_q % n_kv != 0 {
        return Err(AttentionError::undetermined(format!(
            "group_inconsistent: n_q={n_q} 不被 n_kv={n_kv} 整除 ⇒ 商结构未定义（已算出的 n_q/n_kv 保留）"
        )));
    }
    Ok(n_q / n_kv)
}

/// KV cache 字节 / token / layer `= 2·n_kv·d_h·b`：数学定义唯一来源是公式
/// `arch_gqa_kv_cache_bytes`（MHA 等价口径用同一公式喂 `n_q`，即 `arch_gqa_mha_cache_bytes`），
/// 生产路径经求值器取值后回到整数端口。
pub fn kv_cache_bytes(
    n_kv: u32,
    head_dim: u32,
    bytes_per_element: u32,
) -> Result<u64, AttentionError> {
    if bytes_per_element == 0 {
        return Err(AttentionError::missing(
            "bytes_per_element_zero: 每元素字节数为 0",
        ));
    }
    let value = eval_count(
        "arch_gqa_kv_cache_bytes",
        &[
            atlas_formula::Value::Scalar(n_kv as f64),
            atlas_formula::Value::Scalar(head_dim as f64),
            atlas_formula::Value::Scalar(bytes_per_element as f64),
        ],
    )?;
    if value > u64::MAX as f64 {
        return Err(AttentionError::undetermined(format!(
            "kv_cache_bytes_overflow: 字节数 {value} 超出 u64 端口可表示范围"
        )));
    }
    Ok(value as u64)
}

/// MHA 等价 cache 字节 / token / layer `= 2·n_q·d_h·b`：数学定义唯一来源是公式
/// `arch_gqa_mha_cache_bytes`，在 [`evaluate_gqa_quotient`] 里经求值器取值。
pub(super) fn mha_cache_bytes(
    n_q: u32,
    head_dim: u32,
    bytes_per_element: u32,
) -> Result<u64, AttentionError> {
    let value = eval_count(
        "arch_gqa_mha_cache_bytes",
        &[
            atlas_formula::Value::Scalar(n_q as f64),
            atlas_formula::Value::Scalar(head_dim as f64),
            atlas_formula::Value::Scalar(bytes_per_element as f64),
        ],
    )?;
    if value > u64::MAX as f64 {
        return Err(AttentionError::undetermined(format!(
            "mha_cache_bytes_overflow: 字节数 {value} 超出 u64 端口可表示范围"
        )));
    }
    Ok(value as u64)
}
