use std::collections::BTreeSet;

use super::{
    check_ledger, cycles, effective, gap_of, index, report_base, view, ExplanationObligation,
    ObligationLedger,
    ObligationDependencyGraph, ObligationEdge, ObligationNode, ObligationReport,
};

/// Query obligation status for one subject.
pub fn obligation_status(ledger: &ObligationLedger, subject_id: &str) -> ObligationReport {
    let mut report = report_base("status", Some(subject_id));
    if !check_ledger(ledger, &mut report) {
        return report;
    }
    if subject_id.trim().is_empty() {
        report.status = "error".into();
        report.reason = Some("subject_id 为空".into());
        return report;
    }
    let by_id = index(ledger);
    let selected: Vec<&ExplanationObligation> = ledger
        .obligations
        .iter()
        .filter(|obligation| obligation.subject_id == subject_id)
        .collect();
    if selected.is_empty() {
        report.status = "undetermined".into();
        report.reason = Some(format!("没有 subject_id=`{subject_id}` 的义务"));
        return report;
    }
    report.obligations = selected
        .iter()
        .map(|obligation| view(obligation, &by_id))
        .collect();
    report.gaps = report
        .obligations
        .iter()
        .filter_map(gap_of)
        .collect();
    report.status = if report
        .obligations
        .iter()
        .any(|item| item.effective_status == "invalid")
    {
        "undetermined".into()
    } else {
        "ok".into()
    };
    if report.status == "undetermined" {
        report.reason = Some("至少一个 obligation 的 status 非法".into());
    }
    report
}

/// Return all unresolved gaps in the ledger.
pub fn obligation_gaps(ledger: &ObligationLedger) -> ObligationReport {
    let mut report = report_base("gaps", None);
    if !check_ledger(ledger, &mut report) {
        return report;
    }
    let by_id = index(ledger);
    report.obligations = ledger
        .obligations
        .iter()
        .map(|obligation| view(obligation, &by_id))
        .collect();
    report.gaps = report
        .obligations
        .iter()
        .filter_map(gap_of)
        .collect();
    report.status = if report
        .obligations
        .iter()
        .any(|item| item.effective_status == "invalid")
    {
        "undetermined".into()
    } else {
        "ok".into()
    };
    report
}

/// Return the dependency graph (all obligations) and flag cycles.
pub fn obligation_dependency_graph(ledger: &ObligationLedger) -> ObligationReport {
    let mut report = report_base("dependency_graph", None);
    if !check_ledger(ledger, &mut report) {
        return report;
    }
    let by_id = index(ledger);
    let mut incoming: BTreeSet<&str> = BTreeSet::new();
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    for obligation in &ledger.obligations {
        let (effective_status, gaps) = effective(obligation, &by_id);
        nodes.push(ObligationNode {
            id: obligation.id.clone(),
            subject_id: obligation.subject_id.clone(),
            status: effective_status.clone(),
        });
        if effective_status == "locally_closed" || gaps.is_empty() {
            // still a node; nothing else to do here
        }
        for dep in &obligation.dependency_obligation_refs {
            incoming.insert(obligation.id.as_str());
            edges.push(ObligationEdge {
                from: dep.clone(),
                to: obligation.id.clone(),
            });
        }
    }
    let all_ids: BTreeSet<&str> = by_id.keys().map(String::as_str).collect();
    let roots = all_ids
        .difference(&incoming)
        .map(|id| id.to_string())
        .collect();
    let cycles = cycles(&by_id);
    report.status = if cycles.is_empty() {
        "ok".into()
    } else {
        "undetermined".into()
    };
    if !cycles.is_empty() {
        report.reason = Some("义务依赖图包含环".into());
    }
    report.graph = Some(ObligationDependencyGraph {
        nodes,
        edges,
        roots,
        cycles,
    });
    report
}
