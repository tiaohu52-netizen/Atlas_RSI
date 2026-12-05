//! 债务杠杆判据：按真实能力提案的生产者—消费者方向计算满足前置的下游加权深度，
//! 并除以正有限的观测成本。

use super::*;

pub(super) fn downstream_depth(
    schema: &str,
    proposals: &[CapabilityProposal],
    budget: usize,
    visiting: &mut BTreeSet<String>,
) -> usize {
    if budget == 0 || !visiting.insert(schema.to_string()) {
        return 0;
    }
    let mut depth = 0;
    for proposal in proposals {
        if proposal.missing_inputs.iter().any(|item| item == schema) {
            let child = downstream_depth(&proposal.target_schema, proposals, budget - 1, visiting);
            depth = depth.max(1 + child);
        }
    }
    visiting.remove(schema);
    depth
}

pub(super) fn ticket_is_open(ledger: &DebtLedger, ticket_id: &str) -> Result<bool, RsiError> {
    match ledger.tickets.iter().find(|ticket| ticket.id == ticket_id) {
        Some(ticket) => Ok(ticket.status == STATUS_OPEN),
        None => Err(RsiError::Invalid(format!(
            "提案引用的工单 `{ticket_id}` 不在台账里，无法判定是否开放"
        ))),
    }
}

pub(super) fn debt_leverage(
    probe: &FactorProbe,
    ledger: &DebtLedger,
    proposals: &RsiProposals,
) -> Result<(f64, String), RsiError> {
    if !(probe.cost.is_finite() && probe.cost > 0.0) {
        return Err(RsiError::Invalid(format!(
            "因子 `{}` 的观测成本必须是正有限值，得到 {}",
            probe.factor_id, probe.cost
        )));
    }
    let budget = proposals.proposals.len().max(1);
    let mut weighted_depth = 0.0;
    let mut matched: Vec<String> = Vec::new();
    for proposal in &proposals.proposals {
        if proposal.target_schema.trim().is_empty() {
            return Err(RsiError::Invalid(format!(
                "提案 `{}` 的 target_schema 为空",
                proposal.ticket_id
            )));
        }
        if proposal
            .missing_inputs
            .iter()
            .any(|schema| schema.trim().is_empty())
        {
            return Err(RsiError::Invalid(format!(
                "提案 `{}` 的 missing_inputs 含空 schema",
                proposal.ticket_id
            )));
        }
        if !ticket_is_open(ledger, &proposal.ticket_id)? {
            continue;
        }
        let supplies_missing = proposal
            .missing_inputs
            .iter()
            .any(|schema| probe.produced_schemas.iter().any(|item| item == schema));
        let consumes_target = probe
            .prerequisite_schemas
            .iter()
            .any(|schema| schema == &proposal.target_schema);
        let depth = if supplies_missing {
            let mut visiting = BTreeSet::new();
            1 + downstream_depth(
                &proposal.target_schema,
                &proposals.proposals,
                budget,
                &mut visiting,
            )
        } else if consumes_target {
            let mut visiting = BTreeSet::new();
            1 + downstream_depth(
                &proposal.target_schema,
                &proposals.proposals,
                budget,
                &mut visiting,
            )
        } else {
            continue;
        };
        let weight = proposal.unlocks as f64 + 1.0;
        if !weight.is_finite() {
            return Err(RsiError::Invalid(format!(
                "提案 `{}` 的解锁权重非有限",
                proposal.ticket_id
            )));
        }
        weighted_depth += weight * depth as f64;
        matched.push(format!(
            "{}（unlocks={}，深度={}，方向={}）",
            proposal.ticket_id,
            proposal.unlocks,
            depth,
            if supplies_missing {
                "探针生产"
            } else {
                "提案是探针前置生产者"
            }
        ));
    }
    if !weighted_depth.is_finite() {
        return Err(RsiError::Invalid(format!(
            "因子 `{}` 的下游加权深度非有限",
            probe.factor_id
        )));
    }
    let value = weighted_depth / probe.cost;
    if !value.is_finite() {
        return Err(RsiError::Invalid(format!(
            "因子 `{}` 的债务杠杆非有限",
            probe.factor_id
        )));
    }
    let evidence = if matched.is_empty() {
        "没有匹配的开放提案".to_string()
    } else {
        format!(
            "满足前置的下游加权深度 {weighted_depth:.6}，匹配 {}；观测成本 {:.6}",
            matched.join("；"),
            probe.cost
        )
    };
    Ok((value, evidence))
}
