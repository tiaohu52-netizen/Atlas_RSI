//! 信息增益判据：只承认同一对象、同一 held-out 量上的竞争假设分歧，并按 policy 质量加权。

use super::*;

pub(super) fn policy_mass(policy: &Policy) -> Result<Option<f64>, RsiError> {
    let mut total = 0.0;
    let mut seen = false;
    for value in policy
        .layout_weights
        .values()
        .chain(policy.instrument_utility.values())
    {
        if !value.is_finite() {
            return Err(RsiError::Invalid("policy 权重必须有限".into()));
        }
        seen = true;
        total += value.abs();
    }
    if !seen {
        return Ok(None);
    }
    if total == 0.0 {
        return Ok(Some(0.0));
    }
    if !total.is_finite() {
        return Err(RsiError::Invalid("policy 权重和必须有限".into()));
    }
    Ok(Some(total / (1.0 + total)))
}

/// 信息增益的具名结果。
pub(super) struct InfoGain {
    pub(super) value: f64,
    pub(super) status: String,
    pub(super) evidence: String,
}

pub(super) fn information_gain(probe: &FactorProbe, policy: &Policy) -> Result<InfoGain, RsiError> {
    let mut values = Vec::new();
    let mut hypotheses = BTreeSet::new();
    let mut skipped: Vec<String> = Vec::new();
    for outcome in &probe.outcomes {
        if outcome.kind != VARIANT_HYPOTHESIS {
            skipped.push(format!("{}（{}）", outcome.variant, VARIANT_MEASUREMENT));
            continue;
        }
        if outcome.status != STATUS_MEASURED {
            skipped.push(format!("{}（{}）", outcome.variant, outcome.status));
            continue;
        }
        match outcome.sealed {
            Some(value) => {
                if !value.is_finite() {
                    return Err(RsiError::Invalid(format!(
                        "因子 `{}` 的竞争读数必须有限",
                        probe.factor_id
                    )));
                }
                values.push(value);
                hypotheses.insert(outcome.hypothesis.clone());
            }
            None => {
                return Err(RsiError::Invalid(format!(
                    "因子 `{}` 的变体 `{}` 标为 measured 却缺 sealed 读数",
                    probe.factor_id, outcome.variant
                )));
            }
        }
    }
    if values.len() < 2 || hypotheses.len() < 2 {
        return Ok(InfoGain {
            value: 0.0,
            status: "insufficient_competing_hypotheses".into(),
            evidence: format!(
                "只有 {} 个有限封存读数、{} 个不同 hypothesis，不足以估计同对象竞争分歧{}",
                values.len(),
                hypotheses.len(),
                if skipped.is_empty() {
                    String::new()
                } else {
                    format!("；未计入：{}", skipped.join("，"))
                }
            ),
        });
    }
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    if !mean.is_finite() {
        return Err(RsiError::Invalid(format!(
            "因子 `{}` 的竞争读数均值非有限",
            probe.factor_id
        )));
    }
    let variance = values
        .iter()
        .map(|value| (value - mean) * (value - mean))
        .sum::<f64>()
        / count;
    let std = variance.sqrt();
    if !std.is_finite() {
        return Err(RsiError::Invalid(format!(
            "因子 `{}` 的竞争读数方差非有限",
            probe.factor_id
        )));
    }
    let min = values.iter().copied().fold(f64::INFINITY, f64::min);
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if max == min {
        return Ok(InfoGain {
            value: 0.0,
            status: "identical_outcomes".into(),
            evidence: format!("{} 个竞争变体的封存读数完全相同（{min:.6}）", values.len()),
        });
    }
    let mass = match policy_mass(policy)? {
        Some(mass) => mass,
        None => {
            return Ok(InfoGain {
                value: 0.0,
                status: "policy_absent".into(),
                evidence: "policy 没有任何权重条目，信息增益无法加权".into(),
            });
        }
    };
    let scale = 1.0 + mean.abs();
    if !scale.is_finite() {
        return Err(RsiError::Invalid(format!(
            "因子 `{}` 的分歧尺度非有限",
            probe.factor_id
        )));
    }
    let normalized = std / (std + scale);
    let value = normalized * mass;
    if !value.is_finite() {
        return Err(RsiError::Invalid(format!(
            "因子 `{}` 的信息增益非有限",
            probe.factor_id
        )));
    }
    Ok(InfoGain {
        value,
        status: STATUS_MEASURED.into(),
        evidence: format!(
            "{} 个竞争假设封存读数的标准差 {std:.6}（尺度 {scale:.6}），policy 质量 {mass:.6}；hypothesis={:?}",
            values.len(),
            hypotheses
        ),
    })
}
