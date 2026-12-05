//! 挑战派生：从被选载体的实测基线与编辑响应导出样本外可证伪的挑战。

use super::*;

pub(super) fn carrier_response(probe: &FactorProbe) -> Option<(f64, f64)> {
    if probe.role != ROLE_CHALLENGE_CARRIER {
        return None;
    }
    let baseline = probe.outcomes.iter().find(|outcome| outcome.is_baseline)?;
    if baseline.status != STATUS_MEASURED {
        return None;
    }
    let baseline_value = baseline.sealed.filter(|value| value.is_finite())?;
    let edited = probe
        .outcomes
        .iter()
        .find(|outcome| !outcome.is_baseline && outcome.hypothesis.starts_with("edit:"))?;
    if edited.status != STATUS_MEASURED {
        return None;
    }
    let edited_value = edited.sealed.filter(|value| value.is_finite())?;
    Some((baseline_value, edited_value))
}

pub(super) fn carrier_challengeable(probe: &FactorProbe) -> bool {
    matches!(
        carrier_response(probe),
        Some((baseline, edited)) if baseline != edited
    )
}

/// 从被选载体派生样本外可证伪挑战。
///
/// 仅当载体基线与编辑响应的封存读数都有限且不相等时才出题；比较符取实测方向
/// （编辑后大于基线用 `gt`，小于用 `lt`），阈值 = 基线 + 0.5 × (编辑后 − 基线)。
/// 这要求同一声明编辑在独立抽样上朝同方向至少复现探针所测效应的一半；相等读数
/// 不可出题，直接返回具名错误。`edits` 原样取自载体，键必须在
/// [`VirtualModelSpec::apply`] 的白名单内。
pub(super) fn derive_challenge(
    selected: &FactorProbe,
    round: u32,
    model: &VirtualModelSpec,
) -> Result<(ChallengeProposal, String, String), RsiError> {
    if selected.role != ROLE_CHALLENGE_CARRIER {
        return Err(RsiError::Invalid(format!(
            "因子 `{}` 不是载体，不能出题",
            selected.factor_id
        )));
    }
    let (baseline_value, edited_value) = carrier_response(selected).ok_or_else(|| {
        RsiError::Invalid(format!(
            "载体 `{}` 的基线 / 编辑封存读数不完整，拒绝伪造挑战阈值",
            selected.factor_id
        ))
    })?;
    if baseline_value == edited_value {
        return Err(RsiError::Invalid(format!(
            "载体 `{}` 的基线与编辑封存读数相等（{baseline_value:.6}），不可出题",
            selected.factor_id
        )));
    }
    let effect = edited_value - baseline_value;
    let threshold = baseline_value + 0.5 * effect;
    if !effect.is_finite() || !threshold.is_finite() {
        return Err(RsiError::Invalid(format!(
            "载体 `{}` 的效应或挑战阈值非有限",
            selected.factor_id
        )));
    }
    let comparator = if effect > 0.0 { "gt" } else { "lt" };
    if selected.edits.is_empty() {
        return Err(RsiError::Invalid(format!(
            "载体 `{}` 没有声明编辑，不能出题",
            selected.factor_id
        )));
    }
    let edited = model.apply(&selected.edits)?;
    if edited.digest() == model.digest() {
        return Err(RsiError::Invalid(format!(
            "载体 `{}` 的声明编辑是 no-op",
            selected.factor_id
        )));
    }
    let evidence = format!(
        "baseline={baseline_value:.6}，edited={edited_value:.6}，effect={effect:.6}，threshold={threshold:.6}（基线 + 0.5 × 效应），comparator={comparator}"
    );
    let falsifier = format!(
        "在 `{}` 上应用同一声明编辑 {:?} 后，指标 `{}` 必须在独立抽样上朝 `{comparator}` 方向至少复现本次探针所测效应（{effect:.6}）的一半，即满足 `{comparator}` {threshold:.6}（基线 {baseline_value:.6}，探针实测编辑后 {edited_value:.6}）；否则该挑战被证伪",
        selected.domain, selected.edits, selected.metric
    );
    let challenge = ChallengeProposal {
        id: format!("factor.{}.round{round}", selected.factor_id),
        target_gap: selected.target_gap.clone(),
        edits: selected.edits.clone(),
        metric: selected.metric.clone(),
        comparator: comparator.into(),
        threshold,
        falsifier,
    };
    Ok((challenge, INTERVENTION_DECLARATION_EDIT.into(), evidence))
}
