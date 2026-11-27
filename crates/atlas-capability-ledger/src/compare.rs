//! 跨条目比较：ΔNLL、恢复率、逐模块地图摘要。
//!
//! 这一层只做算术与分档，不重估效应、不做显著性检验。所有输入都是
//! 已经落账的 [`LedgerEntry`]，因此任何结果都能顺着 `key` 回到出处。
//!
//! 术语：
//! - **ΔNLL**：`to.value - from.value`，单位同两端的 `unit`；
//! - **恢复率**：合并收益 `merged - base` 在重量化后还剩多少，
//!   `(requantized - base) / (merged - base)`；
//! - **可加性**：逐模块 δ 之和 ÷ 联合干预的真实 gap；
//! - **超可加倍数**：上式的倒数；**top-k 覆盖**：|δ| 最大的 k 个占 Σ|δ| 的比例。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::schema::{
    EvidenceGrade, LedgerEntry, SCHEMA_DELTA, SCHEMA_MAP, SCHEMA_RECOVERY,
};
use crate::LedgerError;

/// 两条 NLL 事实之间的差。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DeltaNll {
    /// 契约标识。
    pub schema: String,
    /// 起点条目的 key。
    pub from: String,
    /// 终点条目的 key。
    pub to: String,
    /// `to - from`。
    pub delta: f64,
    /// 相对起点的比例；起点为 0 时为 `None`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relative: Option<f64>,
    /// 两端证据合并后的等级。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<EvidenceGrade>,
}

/// 合并收益在重量化后的恢复率。
///
/// 三项都是 NLL：`base`（未合并）、`merged`（合并后）、`requantized`
/// （合并后再重量化）。合并收益为负时（NLL 下降）公式仍成立：
/// `retained_fraction = (requantized - base) / (merged - base)`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Recovery {
    /// 契约标识。
    pub schema: String,
    /// 基线条目 key。
    pub base: String,
    /// 合并后条目 key。
    pub merged: String,
    /// 合并再重量化后条目 key。
    pub requantized: String,
    /// 合并收益 `merged - base`。
    pub merge_gain: f64,
    /// 净收益 `requantized - base`。
    pub net_gain: f64,
    /// 净收益占合并收益的比例；`merge_gain = 0` 时为 `None`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retained_fraction: Option<f64>,
    /// 合并后的证据等级。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<EvidenceGrade>,
}

/// 逐模块 δ 地图的摘要。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ModuleMapSummary {
    /// 契约标识。
    pub schema: String,
    /// 参与统计的 `module_delta_nll` 条目数。
    pub count: usize,
    /// 带符号 δ 之和。
    pub sum_delta: f64,
    /// `|δ|` 之和（top-k 覆盖的分母）。
    pub sum_abs: f64,
    /// 实际使用的 top-k（不超过条目数）。
    pub top_k: usize,
    /// |δ| 最大的 k 个占 Σ|δ| 的比例；Σ|δ| = 0 时为 `None`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k_abs_share: Option<f64>,
    /// 联合干预的真实 gap。
    pub joint_gap: f64,
    /// `sum_delta / joint_gap`；`joint_gap = 0` 时为 `None`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub additivity: Option<f64>,
    /// `joint_gap / sum_delta`；`sum_delta = 0` 时为 `None`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub superadditivity: Option<f64>,
}

fn require_nll(entry: &LedgerEntry) -> Result<(), LedgerError> {
    if entry.slot.axis == "nll" {
        Ok(())
    } else {
        Err(LedgerError::AxisMismatch {
            key: entry.key.clone(),
            axis: entry.slot.axis.clone(),
        })
    }
}

/// 计算 `to - from`，并要求两端都在 `nll` 轴上。
pub fn delta_nll(from: &LedgerEntry, to: &LedgerEntry) -> Result<DeltaNll, LedgerError> {
    require_nll(from)?;
    require_nll(to)?;
    let delta = to.value - from.value;
    let relative = if from.value == 0.0 {
        None
    } else {
        Some(delta / from.value)
    };
    let evidence = EvidenceGrade::combine(from.evidence.as_ref(), to.evidence.as_ref());
    Ok(DeltaNll {
        schema: SCHEMA_DELTA.to_string(),
        from: from.key.clone(),
        to: to.key.clone(),
        delta,
        relative,
        evidence,
    })
}

/// 计算合并收益的恢复率。
pub fn recovery(
    base: &LedgerEntry,
    merged: &LedgerEntry,
    requantized: &LedgerEntry,
) -> Result<Recovery, LedgerError> {
    require_nll(base)?;
    require_nll(merged)?;
    require_nll(requantized)?;
    let merge_gain = merged.value - base.value;
    let net_gain = requantized.value - base.value;
    let retained_fraction = if merge_gain == 0.0 {
        None
    } else {
        Some(net_gain / merge_gain)
    };
    let evidence = EvidenceGrade::combine(
        EvidenceGrade::combine(base.evidence.as_ref(), merged.evidence.as_ref()).as_ref(),
        requantized.evidence.as_ref(),
    );
    Ok(Recovery {
        schema: SCHEMA_RECOVERY.to_string(),
        base: base.key.clone(),
        merged: merged.key.clone(),
        requantized: requantized.key.clone(),
        merge_gain,
        net_gain,
        retained_fraction,
        evidence,
    })
}

/// 汇总逐模块 δ 地图：覆盖率、可加性、超可加倍数。
///
/// `joint_gap` 是联合干预的实测 gap（例如 M1 的 `A4 - A2`）。
pub fn summarize_module_map(
    entries: &[LedgerEntry],
    joint_gap: f64,
    k: usize,
) -> Result<ModuleMapSummary, LedgerError> {
    let deltas: Vec<f64> = entries
        .iter()
        .filter(|entry| entry.slot.axis == "module_delta_nll")
        .map(|entry| entry.value)
        .collect();
    if deltas.is_empty() {
        return Err(LedgerError::EmptyModuleMap);
    }

    let count = deltas.len();
    let sum_delta: f64 = deltas.iter().sum();
    let sum_abs: f64 = deltas.iter().map(|value| value.abs()).sum();

    let mut sorted_abs: Vec<f64> = deltas.iter().map(|value| value.abs()).collect();
    sorted_abs.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let top_k = k.min(count);
    let top_abs: f64 = sorted_abs.iter().take(top_k).sum();

    let top_k_abs_share = if sum_abs == 0.0 {
        None
    } else {
        Some(top_abs / sum_abs)
    };
    let additivity = if joint_gap == 0.0 {
        None
    } else {
        Some(sum_delta / joint_gap)
    };
    let superadditivity = if sum_delta == 0.0 {
        None
    } else {
        Some(joint_gap / sum_delta)
    };

    Ok(ModuleMapSummary {
        schema: SCHEMA_MAP.to_string(),
        count,
        sum_delta,
        sum_abs,
        top_k,
        top_k_abs_share,
        joint_gap,
        additivity,
        superadditivity,
    })
}

#[cfg(test)]
mod tests;
