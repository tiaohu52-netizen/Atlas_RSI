use std::collections::BTreeSet;

use super::{
    cycles, effective, index, local_gaps, ExplanationObligation, ObligationLedger,
    ObligationReport, STATUSES, SCHEMA_EXPLANATION_OBLIGATION, SCHEMA_OBLIGATION_LEDGER,
    SCHEMA_OBLIGATION_REPORT,
};

/// Validate one obligation locally (without resolving dependencies).
pub fn obligation_errors(obligation: &ExplanationObligation) -> Vec<String> {
    local_gaps(obligation)
}

/// Validate one obligation declaration without resolving dependencies.
pub fn obligation_declaration_errors(obligation: &ExplanationObligation) -> Vec<String> {
    let mut errors = Vec::new();
    if obligation.schema != SCHEMA_EXPLANATION_OBLIGATION {
        errors.push(format!(
            "schema 必须是 {SCHEMA_EXPLANATION_OBLIGATION}，实际是 {}",
            obligation.schema
        ));
    }
    if obligation.id.trim().is_empty() {
        errors.push("id 为空".into());
    }
    if obligation.subject_id.trim().is_empty() {
        errors.push("subject_id 为空".into());
    }
    if obligation.owner.trim().is_empty() {
        errors.push("owner 为空".into());
    }
    if obligation.candidate_digest.trim().is_empty() {
        errors.push("candidate_digest 为空".into());
    }
    if !STATUSES.contains(&obligation.status.as_str()) {
        errors.push(format!("未知 status `{}`", obligation.status));
        return errors;
    }
    if obligation.status == "locally_closed" {
        errors.extend(local_gaps(obligation));
        if !obligation.unresolved.is_empty() {
            errors.push("locally_closed 仍带 unresolved".into());
        }
        if !obligation.unavailable_authority.is_empty() {
            errors.push("locally_closed 仍带 unavailable_authority".into());
        }
    }
    if obligation.status == "contradicted" && obligation.counterexample_refs.is_empty() {
        errors.push("contradicted 缺 counterexample_refs".into());
    }
    errors
}

/// Validate a ledger, including dependency existence and cycles.
pub fn ledger_errors(ledger: &ObligationLedger) -> Vec<String> {
    let mut errors = Vec::new();
    if ledger.schema != SCHEMA_OBLIGATION_LEDGER {
        errors.push(format!(
            "schema 必须是 {SCHEMA_OBLIGATION_LEDGER}，实际是 {}",
            ledger.schema
        ));
        return errors;
    }
    let mut seen = BTreeSet::new();
    for obligation in &ledger.obligations {
        if !seen.insert(obligation.id.as_str()) {
            errors.push(format!("重复的 obligation id `{}`", obligation.id));
        }
        errors.extend(
            obligation_declaration_errors(obligation)
                .into_iter()
                .map(|gap| format!("obligation `{}`: {gap}", obligation.id)),
        );
    }
    let by_id = index(ledger);
    for obligation in &ledger.obligations {
        let (effective_status, gaps) = effective(obligation, &by_id);
        if obligation.status == "locally_closed" && effective_status != "locally_closed" {
            errors.push(format!(
                "obligation `{}` 声明 locally_closed，但 effective={effective_status}：{}",
                obligation.id,
                gaps.join("；")
            ));
        }
        if obligation.status == "contradicted" && obligation.counterexample_refs.is_empty() {
            errors.push(format!(
                "obligation `{}` 声明 contradicted，但缺 counterexample_refs",
                obligation.id
            ));
        }
        for dep in &obligation.dependency_obligation_refs {
            if !by_id.contains_key(dep) {
                errors.push(format!(
                    "obligation `{}` 依赖不存在的 `{dep}`",
                    obligation.id
                ));
            }
        }
    }
    for cycle in cycles(&by_id) {
        errors.push(format!("义务依赖环：{}", cycle.join(" -> ")));
    }
    errors
}

/// Validate a report shape. Query execution itself is not a scientific pass.
pub fn report_errors(report: &ObligationReport) -> Vec<String> {
    let mut errors = Vec::new();
    if report.schema != SCHEMA_OBLIGATION_REPORT {
        errors.push(format!(
            "schema 必须是 {SCHEMA_OBLIGATION_REPORT}，实际是 {}",
            report.schema
        ));
    }
    if !matches!(
        report.query.as_str(),
        "status" | "gaps" | "dependency_graph"
    ) {
        errors.push(format!("未知 query `{}`", report.query));
    }
    if !matches!(report.status.as_str(), "ok" | "undetermined" | "error") {
        errors.push(format!("未知 status `{}`", report.status));
    }
    if report.status != "ok" && report.reason.as_deref().unwrap_or("").trim().is_empty() {
        errors.push("非 ok 报告必须给 reason".into());
    }
    if report.query == "dependency_graph" && report.graph.is_none() {
        errors.push("dependency_graph 报告缺 graph".into());
    }
    if let Some(graph) = &report.graph {
        let ids: BTreeSet<&str> = graph.nodes.iter().map(|node| node.id.as_str()).collect();
        for edge in &graph.edges {
            if !ids.contains(edge.from.as_str()) || !ids.contains(edge.to.as_str()) {
                errors.push(format!(
                    "graph edge `{}` -> `{}` 引用了不存在的节点",
                    edge.from, edge.to
                ));
            }
        }
        if !graph.cycles.is_empty() && report.status == "ok" {
            errors.push("graph 有环但报告 status=ok".into());
        }
    }
    errors
}
