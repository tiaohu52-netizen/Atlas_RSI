//! 四臂交互项的纯函数算术。
//!
//! Loop-MoE 的核心发现：两个 LoRA expert 沿深度双 pass 时 NLL 爆炸（1.5 → 12+）。
//! 这说明**残差组合是非加性的**——A 的效果 + B 的效果 ≠ A+B 的效果。
//! 本模块把这种非加性作为可复算读数：
//!
//! ```text
//! interaction[i] = y_AB[i] − y_A[i] − y_B[i] + y_0[i]
//! additive       ⇔ |interaction| ≤ tolerance
//! ```
//!
//! 读数是 per-position（序列）或 per-element（张量），由调用方声明。

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// 四臂读数：由 worker 的组合调度产出（L1；本 crate 不做测量）。
///
/// 值是 per-position 的标量读数（如 NLL per token）或 per-element 的张量值。
/// 键是臂 id（`base` / `a` / `b` / `ab`；N>2 时扩展为组合 id）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct CompositionArms {
    /// 契约标识。
    pub schema: String,
    /// 臂读数：arm_id → per-position 标量向量（所有臂长度必须一致）。
    pub arms: BTreeMap<String, Vec<f64>>,
    /// 每个臂的模块声明（哪个 expert / 哪个 module 路径 / 什么组合方式）。
    pub arm_descriptors: BTreeMap<String, String>,
    /// 对象（模型 / 实验）标识。
    pub subject: String,
}

/// 交互项读数：逐位置非加性 + 可加性判定。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct CompositionReading {
    /// 契约标识。
    pub schema: String,
    /// 臂 id 对（如 `a×b`）。
    pub pair: String,
    /// 逐位置交互项 `y_AB − y_A − y_B + y_0`。
    pub interaction: Vec<f64>,
    /// 交互项绝对值均值（标量汇总）。
    pub mean_abs_interaction: f64,
    /// 可加性判定：`mean_abs_interaction ≤ tolerance` ⇒ additive。
    pub verdict: String,
    /// 可加性容差（调用方声明，不写死）。
    pub tolerance: f64,
    /// 臂读数长度。
    pub n_positions: usize,
    /// 臂描述符（回显）。
    pub arm_descriptors: BTreeMap<String, String>,
    /// 对象标识（回显）。
    pub subject: String,
}

/// 可加性判定词表。
pub const VERDICTS: [&str; 3] = ["additive", "non_additive", "undetermined"];

/// 从四臂读数算交互项。
///
/// 容差由调用方声明（不写死）；所有臂长度必须一致；非有限值具名拒绝。
pub fn evaluate_interaction(
    arms: &CompositionArms,
    pair: (&str, &str),
    tolerance: f64,
) -> Result<CompositionReading, String> {
    if !tolerance.is_finite() || tolerance < 0.0 {
        return Err(format!("tolerance {tolerance} 非有限或负值"));
    }
    let (a_id, b_id) = pair;
    let ab_id = format!("{a_id}+{b_id}");
    let y_base = arms.arms.get("base")
        .ok_or("缺 base 臂读数")?;
    let y_a = arms.arms.get(a_id)
        .ok_or_else(|| format!("缺 {a_id} 臂读数"))?;
    let y_b = arms.arms.get(b_id)
        .ok_or_else(|| format!("缺 {b_id} 臂读数"))?;
    let y_ab = arms.arms.get(&ab_id)
        .ok_or_else(|| format!("缺 {ab_id} 臂读数（组合臂）"))?;

    let n = y_base.len();
    for (name, vec) in [("base", y_base), (a_id, y_a), (b_id, y_b), (&ab_id, y_ab)] {
        if vec.len() != n {
            return Err(format!("臂 {name} 长度 {} 与 base 长度 {n} 不一致", vec.len()));
        }
        if vec.iter().any(|v| !v.is_finite()) {
            return Err(format!("臂 {name} 含非有限值"));
        }
    }

    let interaction: Vec<f64> = (0..n)
        .map(|i| y_ab[i] - y_a[i] - y_b[i] + y_base[i])
        .collect();
    let mean_abs = interaction.iter().map(|v| v.abs()).sum::<f64>() / n as f64;
    let verdict = if mean_abs <= tolerance {
        "additive"
    } else {
        "non_additive"
    };

    Ok(CompositionReading {
        schema: crate::SCHEMA_COMPOSITION_READING.into(),
        pair: format!("{a_id}×{b_id}"),
        interaction,
        mean_abs_interaction: mean_abs,
        verdict: verdict.into(),
        tolerance,
        n_positions: n,
        arm_descriptors: arms.arm_descriptors.clone(),
        subject: arms.subject.clone(),
    })
}

/// N>2 模块：逐对交互矩阵（上三角）。
///
/// 对 N 个模块，产出 C(N,2) 个 pair 的交互项读数。
/// 这是 N 模块组合的**全对交互概览**——消耗 O(N²) 次前向。
pub fn pairwise_interaction_matrix(
    arms: &CompositionArms,
    module_ids: &[String],
    tolerance: f64,
) -> Result<BTreeMap<String, CompositionReading>, String> {
    let mut out = BTreeMap::new();
    for i in 0..module_ids.len() {
        for j in (i + 1)..module_ids.len() {
            let pair = (module_ids[i].as_str(), module_ids[j].as_str());
            let reading = evaluate_interaction(arms, pair, tolerance)?;
            out.insert(reading.pair.clone(), reading);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests;
