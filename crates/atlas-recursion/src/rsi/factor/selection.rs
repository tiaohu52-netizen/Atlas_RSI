//! 研究轮次选择：多因子评分、审计轨迹、近因排他，以及载体与上下文的角色分离。

use super::*;

pub(super) fn is_recency_blocked(
    history: &[FactorAuditRecord],
    role: &str,
    window: usize,
    round: u32,
    factor_id: &str,
) -> bool {
    let window = window.max(1) as u32;
    history.iter().any(|record| {
        record.selected_as.as_deref() == Some(role)
            && record.factor_id == factor_id
            && record.round < round
            && round - record.round < window
    })
}

pub(super) fn pick_best<'a>(
    candidates: &[&'a FactorProbe],
    totals: &BTreeMap<String, f64>,
    role: &str,
    window: usize,
    history: &[FactorAuditRecord],
    round: u32,
) -> Option<&'a FactorProbe> {
    let mut sorted = candidates.to_vec();
    sorted.sort_by(|left, right| {
        totals[&right.factor_id]
            .total_cmp(&totals[&left.factor_id])
            .then_with(|| left.factor_id.cmp(&right.factor_id))
    });
    let unblocked: Vec<&FactorProbe> = sorted
        .iter()
        .copied()
        .filter(|probe| !is_recency_blocked(history, role, window, round, &probe.factor_id))
        .collect();
    unblocked
        .first()
        .copied()
        .or_else(|| sorted.first().copied())
}

/// 选择一轮研究：返回出题载体、挑战、上下文因子与池级摘要。
///
/// 载体 = 可出题载体里 `total` 最高者；上下文 = `total` 严格大于 0 的上下文因子
/// 里最高者，没有则为 `None`；平局按 `factor_id` 字典序。两个角色各自在近因窗口
/// 内排除最近被选中的因子（窗口等于该角色候选数，至少 1）；排除后无候选时忽略
/// 近因约束。`total = 信息增益 + 债务杠杆 − 代理伤害惩罚`。审计轨迹按
/// `factor_id` 稳定排序，每条记录都带 `round` 与 `selected_as`，可直接追加进
/// history。没有任何可出题载体时返回具名错误。
pub fn select_research_round(
    probes: &[FactorProbe],
    ledger: &DebtLedger,
    proposals: &RsiProposals,
    policy: &Policy,
    history: &[FactorAuditRecord],
    model: &VirtualModelSpec,
    round: u32,
) -> Result<ResearchSelection, RsiError> {
    if probes.is_empty() {
        return Err(RsiError::Invalid("因子池为空，无法选择研究轮次".into()));
    }
    for record in history {
        if record.factor_id.trim().is_empty() {
            return Err(RsiError::Invalid(
                "历史审计记录的 factor_id 不能为空".into(),
            ));
        }
        for value in [
            record.information_gain,
            record.debt_leverage,
            record.proxy_harm_penalty,
            record.total_score,
        ] {
            if !value.is_finite() {
                return Err(RsiError::Invalid(format!(
                    "历史记录 `{}` 的评分字段必须有限",
                    record.factor_id
                )));
            }
        }
        for value in [record.measured_proxy_delta, record.measured_sealed_delta]
            .into_iter()
            .flatten()
        {
            if !value.is_finite() {
                return Err(RsiError::Invalid(format!(
                    "历史记录 `{}` 的实测增量必须有限",
                    record.factor_id
                )));
            }
        }
    }

    let mut seen = BTreeSet::new();
    let mut totals: BTreeMap<String, f64> = BTreeMap::new();
    let mut audit_trail: Vec<FactorAuditRecord> = Vec::new();

    // 从虚构模型校准中提取脆弱点提示
    let calibration_hints = extract_calibration_hints(model, history)?;
    let mut hint_map: BTreeMap<String, f64> = BTreeMap::new();
    for (dim, weight) in calibration_hints {
        hint_map.insert(dim, weight);
    }

    for probe in probes {
        probe.validate()?;
        if !seen.insert(probe.factor_id.clone()) {
            return Err(RsiError::Invalid(format!(
                "因子 `{}` 身份重复",
                probe.factor_id
            )));
        }
        let info = information_gain(probe, policy)?;
        let (leverage, leverage_evidence) = debt_leverage(probe, ledger, proposals)?;
        let blind = blind_spot_analysis(probe, history)?;
        let calibration_contribution = hint_map
            .iter()
            .filter(|(factor_id, _)| {
                probe.factor_id.as_str() == factor_id.as_str()
                    || probe.factor_id.starts_with(&format!("{}.", factor_id))
            })
            .map(|(_, contribution)| *contribution)
            .sum::<f64>();
        let total = info.value + leverage - blind.penalty + calibration_contribution;

        if !calibration_contribution.is_finite() || !total.is_finite() {
            return Err(RsiError::Invalid(format!(
                "因子 `{}` 的合成分非有限",
                probe.factor_id
            )));
        }
        totals.insert(probe.factor_id.clone(), total);
        audit_trail.push(FactorAuditRecord {
            factor_id: probe.factor_id.clone(),
            round,
            selected_as: None,
            information_gain: info.value,
            information_gain_status: info.status,
            information_gain_evidence: info.evidence,
            debt_leverage: leverage,
            debt_leverage_evidence: leverage_evidence,
            proxy_harm_penalty: blind.penalty,
            calibration_contribution,
            total_score: total,
            measured_proxy_delta: blind.proxy_delta,
            measured_sealed_delta: blind.sealed_delta,
            argmax_proxy: blind.argmax_proxy,
            argmax_sealed: blind.argmax_sealed,
            blind_spot_detected: blind.detected,
            blind_spot_status: blind.status,
            blind_spot_evidence: blind.evidence,
        });
    }

    let carriers: Vec<&FactorProbe> = probes
        .iter()
        .filter(|probe| probe.role == ROLE_CHALLENGE_CARRIER && carrier_challengeable(probe))
        .collect();
    if carriers.is_empty() {
        return Err(RsiError::Invalid(
            "没有可出题的载体因子：需要角色为 challenge_carrier 且基线 / 编辑封存读数有限且不相等"
                .into(),
        ));
    }
    let contexts: Vec<&FactorProbe> = probes
        .iter()
        .filter(|probe| probe.role == ROLE_CONTEXT && totals[&probe.factor_id] > 0.0)
        .collect();

    let carrier = pick_best(
        &carriers,
        &totals,
        ROLE_CHALLENGE_CARRIER,
        carriers.len(),
        history,
        round,
    )
    .ok_or_else(|| RsiError::Invalid("载体候选为空，无法选择出题载体".into()))?
    .clone();
    let context = pick_best(
        &contexts,
        &totals,
        ROLE_CONTEXT,
        contexts.len(),
        history,
        round,
    )
    .cloned();

    if let Some(record) = audit_trail
        .iter_mut()
        .find(|record| record.factor_id == carrier.factor_id)
    {
        record.selected_as = Some(ROLE_CHALLENGE_CARRIER.into());
    }
    if let Some(context) = &context {
        if let Some(record) = audit_trail
            .iter_mut()
            .find(|record| record.factor_id == context.factor_id)
        {
            record.selected_as = Some(ROLE_CONTEXT.into());
        }
    }
    audit_trail.sort_by(|left, right| left.factor_id.cmp(&right.factor_id));

    let carrier_record = audit_trail
        .iter()
        .find(|record| record.factor_id == carrier.factor_id)
        .cloned()
        .ok_or_else(|| RsiError::Invalid("选中载体缺少审计记录".into()))?;

    let mut multi_factor_signals: BTreeMap<String, SignalReading> = BTreeMap::new();
    for probe in probes {
        multi_factor_signals.insert(
            format!("{}.role", probe.factor_id),
            absent_signal(&probe.role, format!("探针角色 `{}`", probe.role)),
        );
        multi_factor_signals.insert(
            format!("{}.proxy_score", probe.factor_id),
            match probe.proxy_score {
                Some(value) => measured_signal(value, "当前代理分数")?,
                None => absent_signal(STATUS_UNDETERMINED, "当前代理分数未测得"),
            },
        );
        multi_factor_signals.insert(
            format!("{}.cost", probe.factor_id),
            measured_signal(probe.cost, "观测成本")?,
        );
    }
    for record in &audit_trail {
        multi_factor_signals.insert(
            format!("{}.information_gain", record.factor_id),
            measured_signal(
                record.information_gain,
                record.information_gain_evidence.as_str(),
            )?,
        );
        multi_factor_signals.insert(
            format!("{}.debt_leverage", record.factor_id),
            measured_signal(record.debt_leverage, record.debt_leverage_evidence.as_str())?,
        );
        multi_factor_signals.insert(
            format!("{}.calibration_contribution", record.factor_id),
            measured_signal(record.calibration_contribution, "F3 校准的独立评分贡献")?,
        );
        multi_factor_signals.insert(
            format!("{}.blind_spot", record.factor_id),
            absent_signal(
                record.blind_spot_status.as_str(),
                record.blind_spot_evidence.as_str(),
            ),
        );
    }

    let detected: Vec<String> = audit_trail
        .iter()
        .filter(|record| record.blind_spot_detected)
        .map(|record| format!("{}（{}）", record.factor_id, record.blind_spot_evidence))
        .collect();
    let insufficient: Vec<String> = audit_trail
        .iter()
        .filter(|record| record.blind_spot_status == BLIND_INSUFFICIENT)
        .map(|record| format!("{}（{}）", record.factor_id, record.blind_spot_evidence))
        .collect();
    let blind_spot_evidence = if !detected.is_empty() {
        format!("detected: {}", detected.join("；"))
    } else if !insufficient.is_empty() {
        format!("insufficient_evidence: {}", insufficient.join("；"))
    } else {
        "none".to_string()
    };

    let (challenge, challenge_scope, challenge_evidence) =
        derive_challenge(&carrier, round, model)?;

    let summary = FactorPoolSummary {
        probes_considered: probes.len(),
        selected_factor_id: carrier.factor_id.clone(),
        context_factor_id: context.as_ref().map(|probe| probe.factor_id.clone()),
        selection_rule: "载体取可出题载体中 total 最高者，上下文取 total > 0 的上下文因子中最高者；两角色各自在近因窗口内排除最近被选中的因子（窗口等于该角色候选数，至少 1），排除后无候选则忽略近因；平局按 factor_id 字典序；total = 信息增益 + 债务杠杆 − 代理伤害惩罚 + F3校准贡献。".into(),
        information_gain: carrier_record.information_gain,
        debt_leverage: carrier_record.debt_leverage,
        proxy_harm_penalty: carrier_record.proxy_harm_penalty,
        calibration_contribution: carrier_record.calibration_contribution,
        blind_spot_evidence,
        challenge_scope,
        challenge_evidence,
        probes_steered: hint_map.len(),
        multi_factor_signals,
        audit_trail,
    };

    Ok(ResearchSelection {
        carrier,
        challenge,
        context,
        summary,
    })
}
