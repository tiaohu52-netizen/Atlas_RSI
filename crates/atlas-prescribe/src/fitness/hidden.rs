//! `H` 空间读数：解析测量侧的 `base_h` / 臂 `h`，构造 `drift_H`。
//!
//! 设计见 TRAINING_PLAN §19.4：`H` 没有典范基，漂移只能用对基不敏感的量
//! （相对范数、cosine、CKA），不能用逐坐标差。本模块只消费测量侧已算好的
//! 逐层读数，不训练、不读模型；聚合在 Rust 侧重算，测量侧 `summary` 不参与，
//! 避免同一读数有两个源头。
//!
//! 缺测语义：`base_h` 与臂 `h` 都没有 → `Ok(None)`（记入
//! `missing_measurements`）；只有臂 `h` 没有基线 → 也返回 `None`，因为无法算
//! 漂移；只有臂 `h` 而基线缺失 → 报错，这属于测量文件自相矛盾。

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::types::{HiddenDrift, HiddenReference};

/// 基线 hidden 读数；只取对齐与中层带需要的字段。
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct BaseHidden {
    /// 参与对齐的 token 位置数。
    pub n_positions: usize,
    /// 层数（含 embedding 输出层）。
    pub n_layers: usize,
    /// 中间深度带。
    pub mid_layers: Vec<usize>,
}

/// 基线 CE 梯度读数；缺梯度时 signed 读数不可解释。
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct BaseGrad {
    /// 最后一层梯度范数均值。
    pub fisher_norm: Option<f64>,
}

/// 单个臂的逐层 hidden 漂移。
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct ArmHidden {
    /// 层编号。
    pub layers: Vec<usize>,
    /// 逐层线性 CKA。
    pub cka: Vec<f64>,
    /// 逐层相对范数漂移 `‖H_A − H_base‖ / ‖H_base‖`。
    pub rel_drift: Vec<f64>,
    /// 逐层 cosine 漂移。
    pub cos_drift: Vec<f64>,
    /// 分片中层相对漂移。
    pub slice_rel_drift: BTreeMap<String, f64>,
    /// 分片 signed 投影；无梯度时为空。
    pub signed_slice: BTreeMap<String, f64>,
    /// 分片梯度范数；无梯度时为空。
    pub fisher_slice: BTreeMap<String, f64>,
    /// 参与对齐的 token 位置数。
    pub n_positions: usize,
    /// 中间深度带。
    pub mid_layers: Vec<usize>,
}

/// 参考口径；与 `Damage.reference` 一样，必须是独立于训练集的留出集。
const REFERENCE_BASIS: &str = "holdout_hidden";

/// 同值容差：测量侧逐层数组与聚合必须落在同一读数上。
const SUMMARY_TOLERANCE: f64 = 1e-9;

/// 读数容差：CKA / cosine 端点允许浮点累积误差。
const RANGE_TOLERANCE: f64 = 1e-9;

/// 构造 `drift_H`；没有任何 H 读数时返回 `None`。
pub fn collect_drift(
    base: Option<&BaseHidden>,
    base_grad: Option<&BaseGrad>,
    arm: Option<&ArmHidden>,
) -> Result<Option<HiddenDrift>, String> {
    let (base, arm) = match (base, arm) {
        (None, None) => return Ok(None),
        (Some(_), None) => return Ok(None),
        (None, Some(_)) => {
            return Err("臂有 hidden 漂移但缺 base_h，无法对齐参考".to_string());
        }
        (Some(base), Some(arm)) => (base, arm),
    };

    if base.n_layers == 0 || base.n_positions == 0 {
        return Err("base_h 的 n_layers/n_positions 必须为正".to_string());
    }
    if arm.n_positions != base.n_positions {
        return Err(format!(
            "hidden 位置数不一致：base {}，臂 {}",
            base.n_positions, arm.n_positions
        ));
    }
    let n_layers = base.n_layers;
    let mid_layers = if arm.mid_layers.is_empty() {
        base.mid_layers.clone()
    } else {
        arm.mid_layers.clone()
    };
    if mid_layers.is_empty() {
        return Err("hidden 缺 mid_layers，无法取中层带".to_string());
    }
    if !base.mid_layers.is_empty() && base.mid_layers != mid_layers {
        return Err("base_h 与臂的 mid_layers 不一致".to_string());
    }
    if let Some(index) = mid_layers.iter().find(|index| **index >= n_layers) {
        return Err(format!(
            "mid_layers 含越界层 {index}（n_layers={n_layers}）"
        ));
    }

    let expected = [
        arm.layers.len(),
        arm.cka.len(),
        arm.rel_drift.len(),
        arm.cos_drift.len(),
    ];
    if expected.iter().any(|len| *len != n_layers) {
        return Err(format!(
            "hidden 逐层读数长度不一致：layers {} / cka {} / rel {} / cos {}，n_layers {n_layers}",
            arm.layers.len(),
            arm.cka.len(),
            arm.rel_drift.len(),
            arm.cos_drift.len()
        ));
    }
    if let Some((position, layer)) = arm
        .layers
        .iter()
        .enumerate()
        .find(|(position, layer)| **layer != *position)
    {
        return Err(format!("hidden 层编号必须连续：第 {position} 项为 {layer}"));
    }
    for (name, values) in [
        ("cka", &arm.cka),
        ("rel_drift", &arm.rel_drift),
        ("cos_drift", &arm.cos_drift),
    ] {
        if values.iter().any(|value| !value.is_finite()) {
            return Err(format!("hidden {name} 含非有限数"));
        }
    }
    // CKA 定义在 [0,1]，相对漂移非负，cosine 定义在 [-1,1]；越界说明测量
    // 口径错了（历史脚本曾有未归一化 CKA），必须拒绝而不是当有效漂移消费。
    if let Some((layer, value)) = arm
        .cka
        .iter()
        .enumerate()
        .find(|(_, value)| !(-RANGE_TOLERANCE..=1.0 + RANGE_TOLERANCE).contains(value))
    {
        return Err(format!("hidden cka[{layer}]={value} 越界 [0,1]"));
    }
    if let Some((layer, value)) = arm
        .rel_drift
        .iter()
        .enumerate()
        .find(|(_, value)| **value < -RANGE_TOLERANCE)
    {
        return Err(format!("hidden rel_drift[{layer}]={value} 为负"));
    }
    if let Some((layer, value)) = arm
        .cos_drift
        .iter()
        .enumerate()
        .find(|(_, value)| !(-1.0 - RANGE_TOLERANCE..=1.0 + RANGE_TOLERANCE).contains(value))
    {
        return Err(format!("hidden cos_drift[{layer}]={value} 越界 [-1,1]"));
    }
    if let Some((name, value)) = arm
        .slice_rel_drift
        .iter()
        .find(|(_, value)| **value < -RANGE_TOLERANCE)
    {
        return Err(format!("hidden slice_rel_drift.{name}={value} 为负"));
    }
    if let Some((name, value)) = arm
        .fisher_slice
        .iter()
        .find(|(_, value)| **value < -RANGE_TOLERANCE)
    {
        return Err(format!("hidden fisher_slice.{name}={value} 为负"));
    }

    let fisher_norm = match base_grad.and_then(|grad| grad.fisher_norm) {
        Some(value) if !value.is_finite() || value < 0.0 => {
            return Err(format!("base_grad.fisher_norm 无效：{value}"));
        }
        other => other,
    };
    if !arm.signed_slice.is_empty() && fisher_norm.is_none() {
        return Err("臂有 signed 漂移但缺 base_grad，读数不可解释".to_string());
    }
    if arm.signed_slice.values().any(|value| !value.is_finite())
        || arm.fisher_slice.values().any(|value| !value.is_finite())
        || arm.slice_rel_drift.values().any(|value| !value.is_finite())
    {
        return Err("hidden 分片读数含非有限数".to_string());
    }

    let rel_drift_mid = mean_at(&arm.rel_drift, &mid_layers);
    let cos_drift_mid = mean_at(&arm.cos_drift, &mid_layers);
    let cka_mid = mean_at(&arm.cka, &mid_layers);
    let rel_drift_last = arm.rel_drift[n_layers - 1];
    let cka_last = arm.cka[n_layers - 1];

    if let Some(overall) = arm.slice_rel_drift.get("__overall__") {
        if !approx_eq(*overall, rel_drift_mid) {
            return Err(format!(
                "hidden slice_rel_drift.__overall__ {overall:.6} 与逐层聚合 {rel_drift_mid:.6} 不一致"
            ));
        }
    }

    Ok(Some(HiddenDrift {
        reference: HiddenReference {
            basis: REFERENCE_BASIS.to_string(),
            n_positions: base.n_positions as u64,
            n_layers,
            mid_layers,
            base_fisher_norm: fisher_norm,
        },
        rel_drift_mid,
        rel_drift_last,
        cos_drift_mid,
        cka_mid,
        cka_last,
        tail_head_ratio: match (
            arm.slice_rel_drift.get("tail/body"),
            arm.slice_rel_drift.get("head/entry"),
        ) {
            (Some(tail), Some(head)) if *head > 0.0 => Some(tail / head),
            _ => None,
        },
        slice_rel_drift: arm.slice_rel_drift.clone(),
        signed_overall: arm.signed_slice.get("__overall__").copied(),
        signed_tail_body: arm.signed_slice.get("tail/body").copied(),
        fisher_tail_body: arm.fisher_slice.get("tail/body").copied(),
    }))
}

fn mean_at(values: &[f64], layers: &[usize]) -> f64 {
    let sum: f64 = layers.iter().map(|index| values[*index]).sum();
    sum / layers.len() as f64
}

fn approx_eq(left: f64, right: f64) -> bool {
    let scale = left.abs().max(right.abs()).max(1.0);
    (left - right).abs() <= SUMMARY_TOLERANCE * scale
}

#[cfg(test)]
mod tests;
