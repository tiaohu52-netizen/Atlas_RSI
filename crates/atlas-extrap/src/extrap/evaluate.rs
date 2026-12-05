//! 三个 evaluate_* 入口：由外推声明产出 ALiBi 衰减 / RoPE 外推 / 长度位移读数。

use serde_json::{json, Value};

use crate::{SCHEMA_ALIBI_DECAY, SCHEMA_ATTENTION_LENGTH_SHIFT, SCHEMA_ROPE_EXTRAPOLATION};

use super::alibi::{
    alibi_slopes, half_mass_distance, null_entropy, null_mass, null_tv, saturation_length,
    truncated_geometric_entropy, truncated_geometric_mass, tv_shift,
};
use super::error::ExtrapError;
use super::rope::{
    discriminability, initial_slope, ntk_thetas, pi_thetas, rope_thetas, rope_wavelengths,
    yarn_thetas,
};
use super::types::{
    AlibiDecay, AttentionLengthShift, DiscriminabilityPoint, ExtrapolationMethod,
    LengthExtrapolation, MinPairwiseDistance, NullReference, RopeExtrapolation,
    SaturationVerdict,
};

use super::eval_scalar;

#[cfg(test)]
mod tests;

/// 由外推声明产出 ALiBi 衰减读数。
pub fn evaluate_alibi_decay(
    declaration: &LengthExtrapolation,
) -> Result<AlibiDecay, ExtrapError> {
    let method = ExtrapolationMethod::parse(&declaration.method)
        .ok_or_else(|| ExtrapError::undetermined(format!("method_unknown: {}", declaration.method)))?;
    if !matches!(method, ExtrapolationMethod::Alibi) {
        return Err(ExtrapError::undetermined(format!(
            "method_not_alibi: {} 不产 ALiBi 衰减读数",
            declaration.method
        )));
    }
    let n_heads = declaration
        .n_heads
        .ok_or_else(|| ExtrapError::missing("n_heads: ALiBi 需要头数"))?;
    let eps = declaration
        .eps_sat
        .ok_or_else(|| ExtrapError::missing("eps_sat: ALiBi 需要饱和阈值 ε"))?;
    let l_train = declaration
        .l_train
        .ok_or_else(|| ExtrapError::missing("l_train: ALiBi 需要训练长度"))?;
    let l_test = declaration
        .l_test
        .ok_or_else(|| ExtrapError::missing("l_test: ALiBi 需要测试长度"))?;
    if l_test < l_train {
        return Err(ExtrapError::undetermined(format!(
            "not_extrapolation: L_test={l_test} < L_train={l_train}"
        )));
    }
    let window = declaration.window.ok_or_else(|| {
        ExtrapError::missing("window: ALiBi 需要质量窗 D（heads_reaching_window 用）")
    })?;
    let slopes = alibi_slopes(n_heads)?;
    let mut half_mass = Vec::with_capacity(n_heads as usize);
    let mut l_sat = Vec::with_capacity(n_heads as usize);
    let mut h_train = Vec::with_capacity(n_heads as usize);
    let mut h_test = Vec::with_capacity(n_heads as usize);
    let mut m_train = Vec::with_capacity(n_heads as usize);
    let mut m_test = Vec::with_capacity(n_heads as usize);
    let mut tv = Vec::with_capacity(n_heads as usize);
    for &m in &slopes {
        half_mass.push(half_mass_distance(m, l_train as f64)?);
        l_sat.push(saturation_length(m, eps)?);
        h_train.push(truncated_geometric_entropy(m, l_train as f64)?);
        h_test.push(truncated_geometric_entropy(m, l_test as f64)?);
        m_train.push(truncated_geometric_mass(m, l_train as f64, window as f64)?);
        m_test.push(truncated_geometric_mass(m, l_test as f64, window as f64)?);
        tv.push(tv_shift(m, l_train as f64, l_test as f64)?);
    }
    let total_reach = half_mass.iter().sum();
    let heads_reaching = m_test
        .iter()
        .filter(|&&mass| mass >= 0.5)
        .count() as u32;
    Ok(AlibiDecay {
        schema: SCHEMA_ALIBI_DECAY.into(),
        delta_entropy: h_test
            .iter()
            .zip(h_train.iter())
            .map(|(a, b)| a - b)
            .collect(),
        slopes,
        half_mass_distance: half_mass,
        saturation_length: l_sat,
        entropy_train: h_train,
        entropy_test: h_test,
        mass_within_window_train: m_train,
        mass_within_window_test: m_test,
        tv_shift: tv,
        total_reach,
        heads_reaching_window: heads_reaching,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "length_extrapolation_shift",
            "source": "declared_inputs",
            "formula_bindings": {},
            "formulas": [],
            "note": "显式声明上的闭式算术（synthetic-only / 零模型）；不读 payload、不执行前向。\
                     ALiBi 全部逐头量（斜率 2^{−8h/n}、r^Δ 截断几何的 E[Δ]/H/M(D)/D_{1/2}/L_sat/TV）\
                     含变量指数，公式语言未登记（atlas-formula/tests/extrap.rs 钉住），由本 crate 单一实现；\
                     length_half_mass_asymptotic 只是 i→∞ 端点，本读数不报它，故不列为绑定",
        }),
    })
}

/// 由外推声明产出 RoPE 外推读数。
pub fn evaluate_rope_extrapolation(
    declaration: &LengthExtrapolation,
) -> Result<RopeExtrapolation, ExtrapError> {
    let method = ExtrapolationMethod::parse(&declaration.method)
        .ok_or_else(|| ExtrapError::undetermined(format!("method_unknown: {}", declaration.method)))?;
    let b = declaration
        .rope_theta
        .ok_or_else(|| ExtrapError::missing("rope_theta: RoPE 需要基数 b"))?;
    let d = declaration
        .rope_dim
        .ok_or_else(|| ExtrapError::missing("rope_dim: RoPE 需要维数 d"))?;
    let l_train = declaration
        .l_train
        .ok_or_else(|| ExtrapError::missing("l_train: RoPE 外推需要训练长度"))?;
    let l_test = declaration
        .l_test
        .ok_or_else(|| ExtrapError::missing("l_test: RoPE 外推需要测试长度"))?;
    if l_test < l_train {
        return Err(ExtrapError::undetermined(format!(
            "not_extrapolation: L_test={l_test} < L_train={l_train}"
        )));
    }
    let scale = match declaration.scale {
        Some(scale) => scale,
        None => l_test as f64 / l_train as f64,
    };
    let thetas = rope_thetas(b, d)?;
    let wavelengths = rope_wavelengths(&thetas);
    let scaled: Vec<f64> = match method {
        ExtrapolationMethod::None => thetas.clone(),
        ExtrapolationMethod::Pi => pi_thetas(&thetas, scale)?,
        ExtrapolationMethod::Ntk => ntk_thetas(&thetas, d, scale)?,
        ExtrapolationMethod::Yarn => {
            let beta_fast = declaration
                .beta_fast
                .ok_or_else(|| ExtrapError::missing("beta_fast: YaRN 需要 β_fast"))?;
            let beta_slow = declaration
                .beta_slow
                .ok_or_else(|| ExtrapError::missing("beta_slow: YaRN 需要 β_slow"))?;
            yarn_thetas(&thetas, &wavelengths, scale, l_train as f64, beta_fast, beta_slow)?
        }
        ExtrapolationMethod::Alibi => {
            return Err(ExtrapError::undetermined(
                "method_not_rope: alibi 不产 RoPE 谱读数",
            ))
        }
    };
    let scaled_wavelengths = rope_wavelengths(&scaled);
    let stretches: Vec<f64> = thetas
        .iter()
        .zip(scaled.iter())
        .map(|(base, new)| base / new)
        .collect();
    let StretchStats {
        stretch_first,
        stretch_last,
        stretch_min,
        stretch_max,
        geo_mean,
    } = stretch_stats(&stretches)?;
    // 闭式几何平均：PI = s、NTK = √s（K71 定理 4，与 d 无关）；数学定义唯一来源是公式
    // length_geo_mean_stretch_pi / length_geo_mean_stretch_ntk。YaRN 无闭式 ⇒ None。
    let mut formula_bindings = serde_json::Map::new();
    let geo_mean_closed_form = match method {
        ExtrapolationMethod::Pi => {
            formula_bindings.insert(
                "geo_mean_closed_form".into(),
                json!("length_geo_mean_stretch_pi"),
            );
            Some(eval_scalar(
                "length_geo_mean_stretch_pi",
                &[atlas_formula::Value::Scalar(scale)],
            )?)
        }
        ExtrapolationMethod::Ntk => {
            formula_bindings.insert(
                "geo_mean_closed_form".into(),
                json!("length_geo_mean_stretch_ntk"),
            );
            Some(eval_scalar(
                "length_geo_mean_stretch_ntk",
                &[atlas_formula::Value::Scalar(scale)],
            )?)
        }
        _ => None,
    };
    let slope_base = initial_slope(&thetas);
    let slope_scaled = initial_slope(&scaled);
    let deltas = if declaration.deltas.is_empty() {
        vec![1.0, 2.0, 4.0, 8.0, 16.0]
    } else {
        declaration.deltas.clone()
    };
    let mut grid = Vec::with_capacity(deltas.len());
    for &delta in &deltas {
        let base = discriminability(&thetas, delta);
        let new = discriminability(&scaled, delta);
        grid.push(DiscriminabilityPoint {
            delta,
            d_base: base,
            d_scaled: new,
            ratio: if base == 0.0 { 1.0 } else { new / base },
        });
    }
    let mut min_base = f64::INFINITY;
    let mut min_scaled = f64::INFINITY;
    for &delta in &deltas {
        min_base = min_base.min(discriminability(&thetas, delta));
        min_scaled = min_scaled.min(discriminability(&scaled, delta));
    }

    Ok(RopeExtrapolation {
        schema: SCHEMA_ROPE_EXTRAPOLATION.into(),
        thetas_scaled: scaled,
        wavelengths_scaled: scaled_wavelengths,
        stretch_first,
        stretch_last,
        stretch_min,
        stretch_max,
        geo_mean_stretch: geo_mean,
        geo_mean_closed_form,
        initial_slope_base: slope_base,
        initial_slope_scaled: slope_scaled,
        discriminability_grid: grid,
        min_pairwise_distance: MinPairwiseDistance {
            n: deltas.len() as u32,
            d_base: min_base,
            d_scaled: min_scaled,
        },
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "length_extrapolation_shift",
            "source": "declared_inputs",
            "evaluator": "atlas_formula",
            "formula_bindings": Value::Object(formula_bindings.clone()),
            "formulas": formula_bindings
                .values()
                .filter_map(|value| value.as_str())
                .collect::<Vec<_>>(),
            "note": "显式声明上的闭式算术（synthetic-only / 零模型）；不读 payload、不执行前向。\
                     只有闭式几何平均（PI = s / NTK = √s）进了公式；θ_j = b^{−2j/d}、\
                     NTK/YaRN 逐频率拉伸、可判别性 d(Δ)=2√(Σ sin²(θ_jΔ/2)) 含变量指数与 sin，\
                     公式语言未登记（atlas-formula/tests/extrap.rs 钉住），由本 crate 单一实现",
        }),
    })
}

/// 逐频拉伸统计（首 / 末 / 最小 / 最大 / 几何平均）。
pub(crate) struct StretchStats {
    /// 第一频率的拉伸比。
    pub stretch_first: f64,
    /// 末频率的拉伸比。
    pub stretch_last: f64,
    /// 最小拉伸比。
    pub stretch_min: f64,
    /// 最大拉伸比。
    pub stretch_max: f64,
    /// 拉伸比的几何平均。
    pub geo_mean: f64,
}

/// 逐频拉伸统计。频谱为空时统计量没有定义。
pub(crate) fn stretch_stats(stretches: &[f64]) -> Result<StretchStats, ExtrapError> {
    // 空频谱：首 / 末 / 最小 / 最大 / 几何平均都没有定义，不得折成 1.0 / 0.0 /
    // NaN（`log_sum / len` 在空集上还会除零）。整条路径 fail-closed。
    let empty =
        || ExtrapError::undetermined("degenerate_spectrum: 频谱为空（stretch 统计无定义）");
    let stretch_first = *stretches.first().ok_or_else(empty)?;
    let stretch_last = *stretches.last().ok_or_else(empty)?;
    let stretch_min = stretches
        .iter()
        .copied()
        .reduce(f64::min)
        .ok_or_else(empty)?;
    let stretch_max = stretches
        .iter()
        .copied()
        .reduce(f64::max)
        .ok_or_else(empty)?;
    let log_sum: f64 = stretches.iter().map(|value| value.ln()).sum();
    let geo_mean = (log_sum / stretches.len() as f64).exp();
    Ok(StretchStats {
        stretch_first,
        stretch_last,
        stretch_min,
        stretch_max,
        geo_mean,
    })
}

/// 由外推声明产出注意力长度位移读数（ALiBi 逐头 + 零模型参照）。
pub fn evaluate_length_shift(
    declaration: &LengthExtrapolation,
) -> Result<AttentionLengthShift, ExtrapError> {
    let l_train = declaration
        .l_train
        .ok_or_else(|| ExtrapError::missing("l_train: 长度位移需要训练长度"))?;
    let l_test = declaration
        .l_test
        .ok_or_else(|| ExtrapError::missing("l_test: 长度位移需要测试长度"))?;
    if l_test < l_train {
        return Err(ExtrapError::undetermined(format!(
            "not_extrapolation: L_test={l_test} < L_train={l_train}"
        )));
    }
    let window = declaration
        .window
        .ok_or_else(|| ExtrapError::missing("window: 长度位移需要质量窗 D"))?;
    let decay = evaluate_alibi_decay(declaration)?;
    let h_train = null_entropy(l_train as f64)?;
    let h_test = null_entropy(l_test as f64)?;
    let m_train = null_mass(window as f64, l_train as f64)?;
    let m_test = null_mass(window as f64, l_test as f64)?;
    let tv = null_tv(l_train as f64, l_test as f64)?;
    let entropy_shift = decay.entropy_test.iter().zip(decay.entropy_train.iter())
        .map(|(a, b)| a - b)
        .collect();
    let mass_shift = decay
        .mass_within_window_test
        .iter()
        .zip(decay.mass_within_window_train.iter())
        .map(|(a, b)| a - b)
        .collect();
    let saturation_verdict = decay
        .slopes
        .iter()
        .enumerate()
        .map(|(idx, _)| {
            // 复用 evaluate_alibi_decay 用显式 ε 算出的饱和长度；不再对 ε 做隐式默认。
            let sat = decay.saturation_length[idx];
            SaturationVerdict {
                head: idx as u32 + 1,
                l_sat: sat,
                saturated: l_train >= sat,
            }
        })
        .collect();

    Ok(AttentionLengthShift {
        schema: SCHEMA_ATTENTION_LENGTH_SHIFT.into(),
        tv_shift: decay.tv_shift.clone(),
        tv_null: tv,
        entropy_shift,
        mass_shift,
        null_reference: NullReference {
            h_train,
            h_test,
            m_train,
            m_test,
            tv,
        },
        saturation_verdict,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "length_extrapolation_shift",
            "source": "declared_inputs",
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "tv_null": "length_tv_null",
                "null_reference.h_train": "length_null_entropy",
                "null_reference.h_test": "length_null_entropy",
                "null_reference.m_train": "length_null_mass",
                "null_reference.m_test": "length_null_mass",
            },
            "formulas": ["length_tv_null", "length_null_entropy", "length_null_mass"],
            "note": "显式声明上的闭式算术（synthetic-only / 零模型）；不读 payload、不执行前向。\
                     逐头 TV / 熵位移 / 质量位移来自 ALiBi 截断几何（变量指数 r^Δ），\
                     公式语言未登记，由本 crate 单一实现；length_half_mass_asymptotic 是 i→∞ 端点，\
                     本读数报的是有限 i 的 D_{1/2}，不冒充该公式的取值",
        }),
    })
}

