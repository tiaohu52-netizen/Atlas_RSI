//! 注意力与位置编码闭式机理：RoPE 谱、位置分辨率、饱和阈值、线性注意力状态与 GQA 商。
//!
//! 数学定义来自 K3 报告（`research/kseries_20261107/K3/`，文献见该报告 §1）：
//! Su et al. (2024, RoFormer)、Press et al. (2022, YaRN)、
//! Shao et al. (2023, linear attention)、Choromanski et al. (2021) 等。
//! 闭式量同时登记在公式语言里（`formulas/attention.atlas`）。
//!
//! 本模块只做纯算术，不读任何矩阵 payload，不执行前向。
//!
//! # 公式单一实现
//!
//! 可登记的标量闭式经公共执行切片 `atlas_compute::eval_scalar` 取值，失败如实 `undetermined`，不回退手写算式：
//! logit 方差（`arch_logit_variance_scaled` / `arch_logit_variance_unscaled`）、饱和阈值
//! （`arch_saturation_threshold`）、`p_max` 界（`arch_p_max_bound`）、熵下界
//! （`arch_entropy_lower_bound`）、线性注意力秩界 / 对偶界 / 状态维数
//! （`arch_linear_attention_rank_bound` / `arch_linear_attention_duality_sqrt` /
//! `arch_linear_attention_state_dim`）、GQA cache 字节与压缩比
//! （`arch_gqa_kv_cache_bytes` / `arch_gqa_mha_cache_bytes` / `arch_gqa_compression_ratio`）、
//! cycles 周期（`arch_cycles_period`）。整数端口（维数 / 字节）在取值后做整值与范围校验。
//!
//! **仍然只能落在 Rust 的量**：RoPE 单频角频率 `θ_j = θ^{−2j/d_r}`、波长 `2π/θ_j`、
//! 相邻波长比 `θ^{−2/d_r}`（`pow` 的指数必须是字面量，变量指数无法在类型层折进单位代数）、
//! 精确混叠集（定理 1 的负结果：标准约定下为空集）、`group_size` 的整数商与整除判定、
//! Nyquist `π`（常数）。这些是**唯一实现**，不是影子算式。
//!
//! # 模块地图
//!
//! 本模块按职责拆成下列子模块（**公开路径 `atlas_attention::archmech::*` 一字不变**：
//! 原有公开名字全部由本模块 re-export）：
//!
//! - [`closed_form`]：闭式量（RoPE 频率与波长、饱和阈值、熵界、秩界、GQA 整数商与字节数）；
//! - [`declaration`]：架构声明（L0 输入对象）与其参数类型；
//! - [`products`]：读数产物（L1/L2 输出对象）；
//! - [`hybrid`]：混合 RoPE（G1）的谱类型与声明自洽核；
//! - [`output_gate`]：注意力输出门控（G2）的读数类型与门粒度词表。
//!
//! 拆分只搬代码：公式绑定、错误信息、常量与既有断言一律未改。

use serde_json::{json, Value};

use crate::{
    AttentionError, SCHEMA_ARCH_DECLARATION, SCHEMA_ATTENTION_SATURATION, SCHEMA_GQA_QUOTIENT,
    SCHEMA_LINEAR_ATTENTION_STATE, SCHEMA_POSITION_RESOLUTION, SCHEMA_ROPE_SPECTRUM,
};

mod closed_form;
mod declaration;
mod hybrid;
mod output_gate;
mod products;

pub use closed_form::{
    cycles_period, duality_bound, entropy_lower_bound, exact_aliases, group_size,
    kv_cache_bytes, logit_variance_scaled, logit_variance_unscaled, rank_bound,
    rope_theta_j, saturation_threshold, wavelength_ratio, wavelengths,
};
pub use declaration::{
    ArchDeclaration, EntropyParams, LinearParams, RopeVariant, SaturationParams, YarnScaling,
};
pub use hybrid::{
    effective_rope_dim, hybrid_rope_violations, HybridRopeSpectrum, RopeVariantSpectrum,
};
pub use output_gate::{AttentionOutputGate, GATE_GRANULARITIES};
pub use products::{
    AttentionSaturation, GqaQuotient, LinearAttentionState, MinDistance, PositionResolution,
    RopeSpectrum, TRes,
};

use closed_form::mha_cache_bytes;
const PI: f64 = std::f64::consts::PI;

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, AttentionError> {
    atlas_compute::eval_scalar(name, args).map_err(AttentionError::from)
}

impl From<atlas_compute::ExecFailure> for AttentionError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        AttentionError::Undetermined(failure.reason().to_string())
    }
}

/// 整数端口（维数 / 字节数）的公式取值：必须是有限、非负、整值的标量，否则如实 undetermined。
/// 公式语言只有 f64 标量；回到整数端口前的这一步是端口校验，不是第二份算式。
fn eval_count(name: &str, args: &[atlas_formula::Value]) -> Result<f64, AttentionError> {
    let value = eval_scalar(name, args)?;
    if !value.is_finite() || value < 0.0 || value.fract() != 0.0 {
        return Err(AttentionError::undetermined(format!(
            "formula_{name}_not_count: 计数/字节读数必须有限非负且整值，得到 {value}"
        )));
    }
    Ok(value)
}

/// 由架构声明产出 RoPE 谱。
pub fn evaluate_rope_spectrum(
    declaration: &ArchDeclaration,
) -> Result<RopeSpectrum, AttentionError> {
    let rope_theta = declaration.rope_theta.ok_or_else(|| {
        AttentionError::missing("rope_theta_absent: RoPE 基数未声明（不猜默认值）")
    })?;
    let rope_dim = declaration.rope_dim.ok_or_else(|| {
        AttentionError::missing("rope_dim_absent: RoPE 维度未声明")
    })?;
    let waves = wavelengths(rope_theta, rope_dim)?;
    let ratio = wavelength_ratio(rope_theta, rope_dim)?;
    let theta_max = rope_theta_j(rope_theta, rope_dim, rope_dim / 2)?;
    let nyquist = PI;

    let mut spectrum = RopeSpectrum {
        schema: SCHEMA_ROPE_SPECTRUM.into(),
        wavelengths: waves,
        rho_lambda: Some(ratio),
        theta_max: Some(theta_max),
        nyquist: Some(nyquist),
        yarn_wavelengths: None,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "rope_wavelength",
            "source": "formula_derivation",
            "formula_bindings": {},
            "inputs": "declared",
            "literature": ["Su et al. (2024), doi:10.48550/arXiv.2104.09864"],
            "note": "θ_j = θ^{−2j/d_r} 与 λ_j = 2π/θ_j 含变量指数，公式语言未登记，\
                     由本 crate 的纯函数单一实现；Nyquist = π 是常数，不是公式读数",
        }),
    };

    if let Some(yarn) = &declaration.yarn {
        if yarn.factor <= 0.0 {
            spectrum.status = "undetermined".into();
            spectrum.reason = Some(format!(
                "yarn_factor_invalid: factor={} ≤ 0",
                yarn.factor
            ));
        } else {
            // YaRN：波长按 t_j = j/(d_r/2) 插值；简化为基数缩放。
            let scaled = rope_theta * yarn.factor;
            spectrum.yarn_wavelengths = Some(wavelengths(scaled, rope_dim).unwrap_or_default());
        }
    }

    Ok(spectrum)
}

/// 由架构声明产出位置分辨率。
pub fn evaluate_position_resolution(
    declaration: &ArchDeclaration,
) -> Result<PositionResolution, AttentionError> {
    let rope_theta = declaration.rope_theta.ok_or_else(|| {
        AttentionError::missing("rope_theta_absent: RoPE 基数未声明")
    })?;
    let rope_dim = declaration.rope_dim.ok_or_else(|| {
        AttentionError::missing("rope_dim_absent: RoPE 维度未声明")
    })?;
    let aliases = exact_aliases(rope_theta, rope_dim, 0, 1e-12)?;
    let theta_max = rope_theta_j(rope_theta, rope_dim, rope_dim / 2)?;
    let yarn_factor = declaration.yarn.as_ref().map(|yarn| yarn.factor).unwrap_or(1.0);
    Ok(PositionResolution {
        schema: SCHEMA_POSITION_RESOLUTION.into(),
        theta_max: Some(theta_max),
        nyquist: Some(PI),
        exact_alias_set: aliases,
        cycles_period: Some(cycles_period(rope_dim, yarn_factor)?),
        t_res: None,
        min_pairwise_distance: None,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "rope_exact_alias",
            "source": "formula_derivation",
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "cycles_period": "arch_cycles_period",
            },
            "inputs": "declared",
            "negative_result": "标准 RoPE 约定无精确混叠（定理 1）；混叠只出现在 cycles 约定",
            "note": "theta_max 含变量指数（Rust 单一实现）；exact_alias_set 是定理 1 的负结果（空集），\
                     不是公式读数；Nyquist = π 是常数",
        }),
    })
}

/// 由架构声明产出注意力饱和。
pub fn evaluate_attention_saturation(
    declaration: &ArchDeclaration,
) -> Result<AttentionSaturation, AttentionError> {
    let params = declaration.saturation.as_ref().ok_or_else(|| {
        AttentionError::missing("saturation_absent: (n, δ) 未声明 ⇒ 饱和阈值不产出")
    })?;
    let r_sat = saturation_threshold(params.n, params.delta)?;
    // p_max 界 `1/(1+(n−1)e^{−R_sat})`：数学定义唯一来源是公式 arch_p_max_bound。
    let p_max_bound = eval_scalar(
        "arch_p_max_bound",
        &[
            atlas_formula::Value::Scalar(params.n as f64),
            atlas_formula::Value::Scalar(r_sat),
        ],
    )?;
    let mut formula_bindings = serde_json::Map::new();
    formula_bindings.insert("r_sat".into(), json!("arch_saturation_threshold"));
    formula_bindings.insert("p_max_bound".into(), json!("arch_p_max_bound"));
    let entropy_bound = match &declaration.entropy {
        Some(entropy) => {
            let value = entropy_lower_bound(entropy.n, entropy.range)?;
            formula_bindings.insert(
                "entropy_lower_bound".into(),
                json!("arch_entropy_lower_bound"),
            );
            Some(value)
        }
        None => None,
    };

    Ok(AttentionSaturation {
        schema: SCHEMA_ATTENTION_SATURATION.into(),
        r_sat: Some(r_sat),
        p_max_bound: Some(p_max_bound),
        entropy_lower_bound: entropy_bound,
        logit_variance_scaled: None,
        logit_variance_unscaled: None,
        temperature_t: None,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "softmax_saturation_threshold",
            "source": "formula_derivation",
            "evaluator": "atlas_formula",
            "formula_bindings": Value::Object(formula_bindings.clone()),
            "formulas": formula_bindings
                .values()
                .filter_map(|value| value.as_str())
                .collect::<Vec<_>>(),
            "inputs": "declared",
            "note": "熵下界只在显式声明 (n, R) 时产出；logit 方差 / 温度未声明不补值。\
                     RoPE 单频角频率含变量指数，公式语言未登记，由本 crate 的纯函数单一实现",
        }),
    })
}

/// 由架构声明产出线性注意力状态。
pub fn evaluate_linear_attention_state(
    declaration: &ArchDeclaration,
) -> Result<LinearAttentionState, AttentionError> {
    let linear = declaration.linear.as_ref().ok_or_else(|| {
        AttentionError::missing("linear_absent: 线性注意力参数未声明")
    })?;
    let rank = rank_bound(linear.key_head_dim, linear.value_head_dim)?;
    let duality = duality_bound(linear.key_head_dim, linear.value_head_dim)?;
    // 状态维数 `n_kv_heads·(d_k·d_v + d_v)`：数学定义唯一来源是公式
    // arch_linear_attention_state_dim，取值后回到整数端口。
    let state_dimension = eval_count(
        "arch_linear_attention_state_dim",
        &[
            atlas_formula::Value::Scalar(linear.num_key_heads as f64),
            atlas_formula::Value::Scalar(linear.key_head_dim as f64),
            atlas_formula::Value::Scalar(linear.value_head_dim as f64),
        ],
    )?;
    Ok(LinearAttentionState {
        schema: SCHEMA_LINEAR_ATTENTION_STATE.into(),
        state_dimension: Some(state_dimension as u64),
        rank_bound: Some(rank),
        duality_bound_sqrt: Some(duality),
        attention_matrix_rank_bound: Some(rank),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "linear_attention_state",
            "source": "formula_derivation",
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "state_dimension": "arch_linear_attention_state_dim",
                "rank_bound": "arch_linear_attention_rank_bound",
                "attention_matrix_rank_bound": "arch_linear_attention_rank_bound",
                "duality_bound_sqrt": "arch_linear_attention_duality_sqrt",
            },
            "inputs": "declared",
        }),
    })
}

/// 由架构声明产出 GQA 商。
pub fn evaluate_gqa_quotient(
    declaration: &ArchDeclaration,
) -> Result<GqaQuotient, AttentionError> {
    let n_q = declaration.num_attention_heads.ok_or_else(|| {
        AttentionError::missing("num_attention_heads_absent: 注意力头数未声明")
    })?;
    let n_kv = declaration.num_key_value_heads.ok_or_else(|| {
        AttentionError::missing("num_key_value_heads_absent: KV 头数未声明")
    })?;
    let head_dim = declaration.head_dim.ok_or_else(|| {
        AttentionError::missing("head_dim_absent: 头维未声明")
    })?;
    let bytes = declaration.bytes_per_element.ok_or_else(|| {
        AttentionError::missing("bytes_per_element_absent: 每元素字节数未声明")
    })?;

    let mut quotient = GqaQuotient {
        schema: SCHEMA_GQA_QUOTIENT.into(),
        group_size: None,
        quotient_size: Some(n_kv),
        kv_cache_bytes: Some(kv_cache_bytes(n_kv, head_dim, bytes)?),
        mha_cache_bytes: Some(mha_cache_bytes(n_q, head_dim, bytes)?),
        compression_ratio: None,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "gqa_kv_cache",
            "source": "formula_derivation",
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "kv_cache_bytes": "arch_gqa_kv_cache_bytes",
                "mha_cache_bytes": "arch_gqa_mha_cache_bytes",
            },
            "formulas": ["arch_gqa_kv_cache_bytes", "arch_gqa_mha_cache_bytes"],
            "inputs": "declared",
            "note": "group_size 是整数商 + 整除判定（结构事实，Rust）；压缩比是实数闭式，\
                     只在商结构成立时由 arch_gqa_compression_ratio 给出",
        }),
    };

    match group_size(n_q, n_kv) {
        Ok(g) => {
            quotient.group_size = Some(g);
            // 压缩比 `n_q/n_kv`：数学定义唯一来源是公式 arch_gqa_compression_ratio。
            quotient.compression_ratio = Some(eval_scalar(
                "arch_gqa_compression_ratio",
                &[
                    atlas_formula::Value::Scalar(n_q as f64),
                    atlas_formula::Value::Scalar(n_kv as f64),
                ],
            )?);
            quotient.provenance["formula_bindings"]["compression_ratio"] =
                json!("arch_gqa_compression_ratio");
            if let Some(formulas) = quotient.provenance["formulas"].as_array_mut() {
                formulas.push(json!("arch_gqa_compression_ratio"));
            }
        }
        Err(error) => {
            quotient.status = "undetermined".into();
            quotient.reason = Some(error.reason().to_string());
        }
    }
    Ok(quotient)
}

/// 序列化用的声明 schema 标识（供 adapter 与测试引用）。
pub fn declaration_schema() -> &'static str {
    SCHEMA_ARCH_DECLARATION
}

#[cfg(test)]
mod tests;

/// 由混合声明产出逐类型 RoPE 谱（G1 的核心读数）。
pub fn evaluate_hybrid_rope_spectrum(
    declaration: &ArchDeclaration,
) -> Result<HybridRopeSpectrum, AttentionError> {
    let violations = hybrid_rope_violations(declaration);
    if !violations.is_empty() {
        return Err(AttentionError::undetermined(violations.join("; ")));
    }
    let variants = declaration
        .hybrid_rope
        .as_ref()
        .ok_or_else(|| AttentionError::missing(
            "hybrid_rope_absent: 混合 RoPE 未声明（问混合谱必须声明 hybrid_rope）",
        ))?;

    let mut variant_spectra = Vec::with_capacity(variants.len());
    let mut weighted_min = 0.0f64;
    let mut weighted_max = 0.0f64;
    let mut weight_sum = 0.0f64;

    for variant in variants {
        let dim = variant
            .rope_dim
            .or(declaration.rope_dim)
            .ok_or_else(|| AttentionError::missing(
                "rope_dim_absent: 类型级与全局 rope_dim 都未声明",
            ))?;
        let factor = variant.partial_rotary_factor.unwrap_or(1.0);
        let effective = effective_rope_dim(dim, factor)?;
        let waves = wavelengths(variant.rope_theta, effective)?;
        let ratio = wavelength_ratio(variant.rope_theta, effective)?;
        let theta_max = rope_theta_j(variant.rope_theta, effective, effective / 2)?;
        let weight = variant.layer_count.unwrap_or(1) as f64;
        weighted_min += waves.iter().cloned().fold(f64::INFINITY, f64::min) * weight;
        weighted_max += waves.iter().cloned().fold(f64::NEG_INFINITY, f64::max) * weight;
        weight_sum += weight;
        variant_spectra.push(RopeVariantSpectrum {
            layer_type: variant.layer_type.clone(),
            wavelengths: waves,
            rho_lambda: ratio,
            theta_max,
            partial_rotary_factor: factor,
            effective_rope_dim: effective,
            layer_count: variant.layer_count,
        });
    }
    variant_spectra.sort_by(|left, right| left.layer_type.cmp(&right.layer_type));

    Ok(HybridRopeSpectrum {
        schema: crate::SCHEMA_HYBRID_ROPE_SPECTRUM.into(),
        weighted_wavelength_range: Some((weighted_min / weight_sum, weighted_max / weight_sum)),
        n_variants: variant_spectra.len(),
        variants: variant_spectra,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "rope_wavelength_per_layer_type",
            "source": "formula_derivation",
            "inputs": "declared",
            "literature": ["Su et al. (2024), doi:10.48550/arXiv.2104.09864"],
            "note": "每种 layer_type 独立 λ_j = 2π/θ^{−2j/d_r}；不把混合 RoPE 压成单读数；\
                     加权范围按 layer_count（缺省等权）",
        }),
    })
}

/// 由架构声明 + 门声明产出门控读数（G2）。
///
/// `gate_declared` 与 `gate_granularity` 由调用方声明——Atlas 不按架构名推断
/// 门的存在（五禁止 #4：隐形硬编码）。
pub fn evaluate_attention_output_gate(
    declaration: &ArchDeclaration,
    gate_declared: bool,
    gate_granularity: &str,
) -> Result<AttentionOutputGate, AttentionError> {
    if !GATE_GRANULARITIES.contains(&gate_granularity) {
        return Err(AttentionError::undetermined(format!(
            "gate_granularity `{gate_granularity}` 不在词表 {:?}",
            GATE_GRANULARITIES
        )));
    }
    if !gate_declared {
        return Ok(AttentionOutputGate {
            schema: crate::SCHEMA_ATTENTION_OUTPUT_GATE.into(),
            gate_declared: false,
            num_heads: declaration.num_attention_heads,
            head_dim: declaration.head_dim,
            gate_parameters: None,
            gate_parameter_share: None,
            effective_head_upper_bound: None,
            status: "missing".into(),
            reason: Some("gate_not_declared: 未声明 head-wise 输出门控（不按架构名推断）".into()),
            provenance: json!({
                "estimator": "attention_output_gate_capacity",
                "source": "declared",
                "inputs": "declared",
            }),
        });
    }
    let num_heads = declaration.num_attention_heads.ok_or_else(|| {
        AttentionError::missing("num_attention_heads_absent: 门控读数需要头数声明")
    })?;
    let head_dim = declaration.head_dim.ok_or_else(|| {
        AttentionError::missing("head_dim_absent: 门控读数需要头维声明")
    })?;
    let hidden = declaration.hidden_size.ok_or_else(|| {
        AttentionError::missing("hidden_size_absent: 门控读数需要隐藏维声明（参数占比的分母）")
    })?;
    let gate_parameters: u64 = match gate_granularity {
        "per_head_scalar" => num_heads as u64,
        _ => num_heads as u64 * head_dim as u64,
    };
    // 注意力输出投影参数量 `n_q·d_h × d_hidden`（q/k/v/o 中的 o_proj）。
    let attn_output_parameters = num_heads as u64 * head_dim as u64 * hidden as u64;
    Ok(AttentionOutputGate {
        schema: crate::SCHEMA_ATTENTION_OUTPUT_GATE.into(),
        gate_declared: true,
        num_heads: Some(num_heads),
        head_dim: Some(head_dim),
        gate_parameters: Some(gate_parameters),
        gate_parameter_share: Some(gate_parameters as f64 / attn_output_parameters as f64),
        effective_head_upper_bound: Some(num_heads),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "attention_output_gate_capacity",
            "source": "declared",
            "inputs": "declared",
            "note": "只算结构容量；门关闭的头等价死头，实测有效头数需前向（L2/L3）",
        }),
    })
}
