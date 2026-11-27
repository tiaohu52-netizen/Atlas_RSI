//! 投机解码的纯算术：接受率剖面、草稿-目标分歧、窗口截断影响。

use serde::{Deserialize, Serialize};

/// 逐位置接受率读数（L1；由 worker/执行器产出）。
///
/// 每个请求产出 `K` 个草稿位置；每位置记录草稿 token 是否被目标接受
/// （`accepted: bool`）与目标模型的 logprob（可选）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct AcceptanceReading {
    /// 契约标识。
    pub schema: String,
    /// 请求/批次 id。
    pub request_id: String,
    /// 草稿长度 `K`（每请求的投机 token 数）。
    pub draft_len: u32,
    /// 逐位置是否接受（长度 = draft_len）。
    pub accepted: Vec<bool>,
    /// 逐位置目标 logprob（可选；长度 = draft_len）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_logprobs: Option<Vec<f64>>,
}

/// 接受率剖面产物（`atlas.acceptance_profile/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct AcceptanceProfile {
    /// 契约标识。
    pub schema: String,
    /// 请求数。
    pub n_requests: usize,
    /// 总体接受率（接受数 / 总草稿位置数）。
    pub overall_acceptance: f64,
    /// 逐位置平均接受率（按位置聚合）。
    pub per_position_acceptance: Vec<f64>,
    /// 每请求平均接受 token 数（`overall × K`）。
    pub mean_accepted_per_request: f64,
    /// 首个拒绝位置的平均深度（提前拒绝的代价读数）。
    pub mean_first_reject_depth: Option<f64>,
    /// 状态。
    pub status: String,
    /// 非 ready 的原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 出处。
    pub provenance: serde_json::Value,
}

/// 草稿-目标分歧读数（L1）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct DraftDivergenceReading {
    /// 契约标识。
    pub schema: String,
    /// 逐位置草稿与目标的分布差异（如 TV 距离 / JS 散度 / KL；单位由调用方声明）。
    pub divergences: Vec<f64>,
    /// 差异单位（调用方声明，如 `tv` / `js_nats`）。
    pub unit: String,
}

/// 草稿-目标分歧产物（`atlas.draft_divergence/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct DraftDivergence {
    /// 契约标识。
    pub schema: String,
    /// 逐位置平均分歧。
    pub mean_divergence: f64,
    /// 逐位置最大分歧。
    pub max_divergence: f64,
    /// 分歧单位。
    pub unit: String,
    /// 位置数。
    pub n_positions: usize,
    /// 状态。
    pub status: String,
    /// 非 ready 的原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 出处。
    pub provenance: serde_json::Value,
}

/// 窗口截断影响读数（L1）：同一草稿模型在 window ∈ {w₁, w₂, …} 下的接受率。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct WindowImpactReading {
    /// 契约标识。
    pub schema: String,
    /// 窗口大小（上下文 token 数）。
    pub window: u64,
    /// 该窗口下的总体接受率。
    pub acceptance: f64,
    /// 该窗口下的样本数。
    pub n_samples: u32,
}

/// 窗口截断影响产物（`atlas.window_impact/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct WindowImpact {
    /// 契约标识。
    pub schema: String,
    /// 逐窗口读数（按 window 排序）。
    pub windows: Vec<WindowImpactReading>,
    /// 单调性判定：接受率是否随窗口非降（调用方声明的方向）。
    pub monotone_nondecreasing: Option<bool>,
    /// 状态。
    pub status: String,
    /// 非 ready 的原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 出处。
    pub provenance: serde_json::Value,
}

/// 聚合接受率剖面。
///
/// `draft_len` 不一致的读数具名拒绝（不同 K 的接受率不可混算——estimator 口径）。
pub fn evaluate_acceptance(
    readings: &[AcceptanceReading],
) -> Result<AcceptanceProfile, String> {
    if readings.is_empty() {
        return Err("接受率读数为空：没有样本就没有剖面".into());
    }
    let draft_len = readings[0].draft_len;
    if draft_len == 0 {
        return Err("draft_len=0：没有草稿位置就没有接受率".into());
    }
    for (index, reading) in readings.iter().enumerate() {
        if reading.draft_len != draft_len {
            return Err(format!(
                "readings[{index}] 的 draft_len={} 与首条 {draft_len} 不一致：不同 K 的接受率不可混算",
                reading.draft_len
            ));
        }
        if reading.accepted.len() != draft_len as usize {
            return Err(format!(
                "readings[{index}] 的 accepted 长度 {} 与 draft_len {draft_len} 不一致",
                reading.accepted.len()
            ));
        }
        if let Some(logprobs) = &reading.target_logprobs {
            if logprobs.len() != draft_len as usize {
                return Err(format!(
                    "readings[{index}] 的 target_logprobs 长度 {} 与 draft_len {draft_len} 不一致",
                    logprobs.len()
                ));
            }
            if logprobs.iter().any(|value| !value.is_finite()) {
                return Err(format!("readings[{index}] 的 target_logprobs 含非有限值"));
            }
        }
    }

    let n = readings.len();
    let k = draft_len as usize;
    let mut per_position = vec![0usize; k];
    let mut total_accepted = 0usize;
    let mut reject_depths = Vec::new();
    for reading in readings {
        for (position, accepted) in reading.accepted.iter().enumerate() {
            if *accepted {
                per_position[position] += 1;
                total_accepted += 1;
            }
        }
        // 每请求的首个拒绝位置（全接受的请求不记——无拒绝即无深度）。
        if let Some(position) = reading.accepted.iter().position(|accepted| !accepted) {
            reject_depths.push(position as f64);
        }
    }

    Ok(AcceptanceProfile {
        schema: crate::SCHEMA_ACCEPTANCE_PROFILE.into(),
        n_requests: n,
        overall_acceptance: total_accepted as f64 / (n * k) as f64,
        per_position_acceptance: per_position
            .iter()
            .map(|count| *count as f64 / n as f64)
            .collect(),
        mean_accepted_per_request: total_accepted as f64 / n as f64,
        mean_first_reject_depth: if reject_depths.is_empty() {
            None
        } else {
            Some(reject_depths.iter().sum::<f64>() / reject_depths.len() as f64)
        },
        status: "ready".into(),
        reason: None,
        provenance: serde_json::json!({
            "estimator": "acceptance_profile",
            "source": "declared_readings",
            "inputs": "declared",
            "note": "接受率读数由 worker/执行器产出（L1）；本核只聚合（L2）",
        }),
    })
}

/// 聚合草稿-目标分歧。
pub fn evaluate_draft_divergence(
    reading: &DraftDivergenceReading,
) -> Result<DraftDivergence, String> {
    if reading.divergences.is_empty() {
        return Err("分歧读数为空".into());
    }
    if reading.unit.trim().is_empty() {
        return Err("unit 不能为空（分歧单位由调用方声明）".into());
    }
    for value in &reading.divergences {
        if !value.is_finite() || *value < 0.0 {
            return Err(format!("分歧读数 {value} 非有限或负值"));
        }
    }
    let n = reading.divergences.len();
    let sum: f64 = reading.divergences.iter().sum();
    let max = reading
        .divergences
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max);
    Ok(DraftDivergence {
        schema: crate::SCHEMA_DRAFT_DIVERGENCE.into(),
        mean_divergence: sum / n as f64,
        max_divergence: max,
        unit: reading.unit.clone(),
        n_positions: n,
        status: "ready".into(),
        reason: None,
        provenance: serde_json::json!({
            "estimator": "draft_divergence",
            "source": "declared_readings",
            "inputs": "declared",
        }),
    })
}

/// 聚合窗口截断影响（单调性由调用方声明的方向判定）。
pub fn evaluate_window_impact(
    readings: &[WindowImpactReading],
) -> Result<WindowImpact, String> {
    if readings.is_empty() {
        return Err("窗口读数为空".into());
    }
    let mut windows: Vec<WindowImpactReading> = readings.to_vec();
    windows.sort_by(|left, right| left.window.cmp(&right.window));
    for reading in &windows {
        if reading.n_samples == 0 {
            return Err(format!("window={} 的样本数为 0", reading.window));
        }
        if !reading.acceptance.is_finite() || !(0.0..=1.0).contains(&reading.acceptance) {
            return Err(format!(
                "window={} 的接受率 {} 非有限或不在 [0,1]",
                reading.window, reading.acceptance
            ));
        }
    }
    let monotone = windows
        .windows(2)
        .all(|pair| pair[0].acceptance <= pair[1].acceptance);
    Ok(WindowImpact {
        schema: crate::SCHEMA_WINDOW_IMPACT.into(),
        windows,
        monotone_nondecreasing: Some(monotone),
        status: "ready".into(),
        reason: None,
        provenance: serde_json::json!({
            "estimator": "window_impact",
            "source": "declared_readings",
            "inputs": "declared",
            "note": "窗口截断对草稿接受率的影响；窗口集合由调用方声明",
        }),
    })
}

#[cfg(test)]
mod tests;
