//! 混合 RoPE（G1）：逐 attention 类型的独立谱类型与声明自洽核。
//!
//! 混合架构里不同 layer_type 有**各自的** θ 与部分旋转因子；把它们压成一个读数
//! 就是丢信息，所以每种类型一份谱，类型级汇总按逐层加权的波长范围给出。

use serde::{Deserialize, Serialize};
#[cfg(feature = "schema")]
use schemars::JsonSchema;

use crate::AttentionError;

use super::declaration::ArchDeclaration;
/// 混合 RoPE 谱产物（`atlas.hybrid_rope_spectrum/1`，G1）。
///
/// 每种 layer_type 一份独立谱（波长 / ratio / θ_max），加类型级汇总
/// （逐层加权的最短/最长波长）。**不把两种 RoPE 压成一个读数**——
/// 混合架构的两种类型有不同频率分辨率，压平即丢信息。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct HybridRopeSpectrum {
    /// 固定为 [`crate::SCHEMA_HYBRID_ROPE_SPECTRUM`]。
    pub schema: String,
    /// 逐类型谱（按 layer_type 名排序，复算稳定）。
    pub variants: Vec<RopeVariantSpectrum>,
    /// 逐层加权的波长范围（按 layer_count 加权；缺 layer_count = 等权）。
    pub weighted_wavelength_range: Option<(f64, f64)>,
    /// 类型数。
    pub n_variants: usize,
    /// 状态（任一类型参数非法 ⇒ `undetermined` 且 reason 具名）。
    pub status: String,
    /// 非 ready 的原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 出处。
    pub provenance: serde_json::Value,
}

/// 一种 attention 类型的 RoPE 谱。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct RopeVariantSpectrum {
    /// attention 类型名。
    pub layer_type: String,
    /// 各频率对的波长（降序）。
    pub wavelengths: Vec<f64>,
    /// 波长比 `ρ_λ = θ^{2/d_r}`。
    pub rho_lambda: f64,
    /// 最大频率对应角频率 `θ_max`。
    pub theta_max: f64,
    /// 部分旋转因子（缺省 1.0）。
    pub partial_rotary_factor: f64,
    /// 有效 RoPE 维度（`partial_rotary_factor × rope_dim`，向下取偶）。
    pub effective_rope_dim: u32,
    /// 该类型层数（若声明）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer_count: Option<u32>,
}

/// 混合架构声明的自洽核：类型名非空、θ>0、d_r 偶、因子 ∈ (0,1]、类型名不重复。
pub fn hybrid_rope_violations(declaration: &ArchDeclaration) -> Vec<String> {
    let mut out = Vec::new();
    let Some(variants) = &declaration.hybrid_rope else {
        return out;
    };
    if variants.is_empty() {
        out.push("hybrid_rope 为空：声明了字段就必须至少一种类型".into());
        return out;
    }
    let mut seen = std::collections::BTreeSet::new();
    for (index, variant) in variants.iter().enumerate() {
        let label = format!("hybrid_rope[{index}]({})", variant.layer_type);
        if variant.layer_type.trim().is_empty() {
            out.push(format!("{label}: layer_type 为空"));
        }
        if !seen.insert(variant.layer_type.as_str()) {
            out.push(format!("{label}: layer_type 重复"));
        }
        if !variant.rope_theta.is_finite() || variant.rope_theta <= 0.0 {
            out.push(format!("{label}: rope_theta={} 非有限或 ≤ 0", variant.rope_theta));
        }
        if let Some(factor) = variant.partial_rotary_factor {
            if !factor.is_finite() || factor <= 0.0 || factor > 1.0 {
                out.push(format!("{label}: partial_rotary_factor={factor} ∉ (0,1]"));
            }
        }
        let dim = variant.rope_dim.or(declaration.rope_dim);
        match dim {
            None => out.push(format!("{label}: rope_dim 未声明（类型级与全局都没有）")),
            Some(dim) if dim == 0 || dim % 2 != 0 => {
                out.push(format!("{label}: rope_dim={dim} 为 0 或奇数"))
            }
            Some(_) => {}
        }
    }
    // layer_types 序列（若声明）必须引用已声明的类型。
    if let Some(layer_types) = &declaration.layer_types {
        if layer_types.is_empty() {
            out.push("layer_types 为空：声明了字段就不能是空序列".into());
        }
        for (index, layer_type) in layer_types.iter().enumerate() {
            if !variants.iter().any(|variant| &variant.layer_type == layer_type) {
                out.push(format!(
                    "layer_types[{index}]=`{layer_type}` 不在 hybrid_rope 声明的类型里"
                ));
            }
        }
    }
    out
}

/// 有效 RoPE 维度：`partial_rotary_factor × d_r`，向下取偶数（奇数 ⇒ 配对未定义）。
pub fn effective_rope_dim(rope_dim: u32, factor: f64) -> Result<u32, AttentionError> {
    if rope_dim == 0 || rope_dim % 2 != 0 {
        return Err(AttentionError::undetermined(format!(
            "rope_dim={rope_dim} 为 0 或奇数（频率配对未定义）"
        )));
    }
    if !factor.is_finite() || factor <= 0.0 || factor > 1.0 {
        return Err(AttentionError::undetermined(format!(
            "partial_rotary_factor={factor} ∉ (0,1]"
        )));
    }
    let raw = (rope_dim as f64 * factor).floor() as u32;
    let effective = raw - (raw % 2);
    if effective == 0 {
        return Err(AttentionError::undetermined(format!(
            "partial_rotary_factor={factor} × rope_dim={rope_dim} 的有效维度为 0"
        )));
    }
    Ok(effective)
}
