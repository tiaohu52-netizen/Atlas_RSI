//! 台账 / 提案 / 政策 / 历史共同提供的上下文信号。

use super::super::*;

pub(super) fn collect(
    model: &VirtualModelSpec,
    ledger: &DebtLedger,
    proposals: &RsiProposals,
    policy: &Policy,
    history: &[FactorAuditRecord],
    probes: &[FactorProbe],
    signals: &mut BTreeMap<String, SignalReading>,
) -> Result<(), RsiError> {
    signals.insert(
        "ledger.open_debts".into(),
        measured_signal(ledger.counts.open as f64, "未消除债务数")?,
    );
    signals.insert(
        "ledger.burn_rate".into(),
        measured_signal(ledger.burn.burn_rate, "债务燃烧率")?,
    );
    signals.insert(
        "proposals.count".into(),
        measured_signal(proposals.proposals.len() as f64, "提案数")?,
    );
    signals.insert(
        "proposals.max_unlocks".into(),
        measured_signal(
            proposals
                .proposals
                .iter()
                .fold(0usize, |acc, proposal| acc.max(proposal.unlocks)) as f64,
            "提案最大解锁数",
        )?,
    );
    signals.insert(
        "policy.layout_mass".into(),
        match policy_mass(policy)? {
            Some(value) => measured_signal(value, "policy 归一化质量")?,
            None => absent_signal(
                STATUS_UNDETERMINED,
                "policy 没有任何权重条目，信息增益无法加权",
            ),
        },
    );
    signals.insert(
        "history.audited".into(),
        measured_signal(
            history
                .iter()
                .filter(|record| {
                    probes
                        .iter()
                        .any(|probe| probe.factor_id == record.factor_id)
                })
                .count() as f64,
            "与当前探针池匹配的历史审计记录数",
        )?,
    );

    // 从虚构模型校准中提取脆弱点提示，注入信号表
    let calibration_hints = extract_calibration_hints(model, history)?;
    if !calibration_hints.is_empty() {
        let hints_str = calibration_hints
            .iter()
            .map(|(dim, weight)| format!("{}:{:+.2}", dim, weight))
            .collect::<Vec<_>>()
            .join(",");
        signals.insert(
            "calibration.hints".into(),
            measured_signal(
                calibration_hints.len() as f64,
                format!("F3 校准驱动的脆弱点提示（{}）", hints_str),
            )?,
        );
        for (dim, weight) in calibration_hints {
            signals.insert(
                format!("calibration.hint.{}", dim.replace(".", "_")),
                measured_signal(weight, format!("该维度的校准优先级调整权重"))?,
            );
        }
    }

    Ok(())
}
