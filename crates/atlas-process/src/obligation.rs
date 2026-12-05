//! Explanation obligation ledger.
//!
//! An obligation records what must be observed, compared, counterexamined or
//! independently verified before a claim may be closed. `locally_closed` is
//! only effective when every required binding, unresolved item, unavailable
//! authority and dependency obligation is satisfied.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};

mod errors;
mod report;
mod types;

/// One explanation obligation.
pub const SCHEMA_EXPLANATION_OBLIGATION: &str = "atlas.explanation_obligation/1";
/// A set of obligations.
pub const SCHEMA_OBLIGATION_LEDGER: &str = "atlas.obligation_ledger/1";
/// Status/gaps/dependency query report.
pub const SCHEMA_OBLIGATION_REPORT: &str = "atlas.obligation_report/1";

const STATUSES: [&str; 4] = ["open", "narrowed", "contradicted", "locally_closed"];

fn index(ledger: &ObligationLedger) -> BTreeMap<String, &ExplanationObligation> {
    ledger
        .obligations
        .iter()
        .map(|obligation| (obligation.id.clone(), obligation))
        .collect()
}

fn local_gaps(obligation: &ExplanationObligation) -> Vec<String> {
    let mut gaps = Vec::new();
    if obligation.subject_id.trim().is_empty() {
        gaps.push("subject_id 为空".into());
    }
    if obligation.owner.trim().is_empty() {
        gaps.push("owner 为空".into());
    }
    if obligation.candidate_digest.trim().is_empty() {
        gaps.push("candidate_digest 为空".into());
    }
    for kind in &obligation.required_evidence.observation_kinds {
        let key = kind.as_str();
        if obligation
            .evidence_bindings
            .get(key)
            .map(Vec::is_empty)
            .unwrap_or(true)
        {
            gaps.push(format!("缺 observation binding `{key}`"));
        }
    }
    for relation in &obligation.required_evidence.comparison_relations {
        if obligation
            .evidence_bindings
            .get(relation)
            .map(Vec::is_empty)
            .unwrap_or(true)
        {
            gaps.push(format!("缺 comparison binding `{relation}`"));
        }
    }
    if obligation.required_evidence.counterfactual_required
        && obligation
            .evidence_bindings
            .get("counterfactual")
            .map(Vec::is_empty)
            .unwrap_or(true)
    {
        gaps.push("缺 counterfactual binding".into());
    }
    if obligation.required_evidence.negative_cases_required
        && obligation
            .evidence_bindings
            .get("negative_cases")
            .map(Vec::is_empty)
            .unwrap_or(true)
    {
        gaps.push("缺 negative_cases binding".into());
    }
    if obligation.required_evidence.independent_verifier_required
        && obligation.verifier_refs.is_empty()
    {
        gaps.push("缺 independent verifier".into());
    }
    if !STATUSES.contains(&obligation.status.as_str()) {
        gaps.push(format!("未知 status `{}`", obligation.status));
    }
    if obligation.dependency_obligation_refs.iter().any(|dep| dep == &obligation.id) {
        gaps.push("依赖自身".into());
    }
    gaps
}

fn effective_with_cache(
    id: &str,
    by_id: &BTreeMap<String, &ExplanationObligation>,
    visiting: &mut BTreeSet<String>,
    cache: &mut BTreeMap<String, (String, Vec<String>)>,
) -> (String, Vec<String>) {
    if let Some(value) = cache.get(id) {
        return value.clone();
    }
    if !visiting.insert(id.to_string()) {
        return ("open".into(), vec![format!("依赖环包含 `{id}`")]);
    }
    let Some(obligation) = by_id.get(id) else {
        visiting.remove(id);
        return ("open".into(), vec![format!("依赖义务 `{id}` 不存在")]);
    };
    let mut gaps = local_gaps(obligation);
    for dep in &obligation.dependency_obligation_refs {
        if !by_id.contains_key(dep) {
            gaps.push(format!("依赖义务 `{dep}` 不存在"));
            continue;
        }
        let (status, dep_gaps) = effective_with_cache(dep, by_id, visiting, cache);
        if status != "locally_closed" {
            gaps.push(format!(
                "依赖义务 `{dep}` 未闭合（effective={status}）{}",
                if dep_gaps.is_empty() {
                    String::new()
                } else {
                    format!("：{}", dep_gaps.join("；"))
                }
            ));
        }
    }
    let status = if !STATUSES.contains(&obligation.status.as_str()) {
        "invalid".to_string()
    } else {
        match obligation.status.as_str() {
            "locally_closed" => {
                if !obligation.unresolved.is_empty()
                    || !obligation.unavailable_authority.is_empty()
                    || !gaps.is_empty()
                {
                    "open".to_string()
                } else {
                    "locally_closed".to_string()
                }
            }
            "contradicted" => {
                if obligation.counterexample_refs.is_empty() {
                    gaps.push("contradicted 缺 counterexample_refs".into());
                    "open".to_string()
                } else {
                    "contradicted".to_string()
                }
            }
            "narrowed" => "narrowed".to_string(),
            "open" => "open".to_string(),
            _ => "invalid".to_string(),
        }
    };
    visiting.remove(id);
    cache.insert(id.to_string(), (status.clone(), gaps.clone()));
    (status, gaps)
}

fn effective(
    obligation: &ExplanationObligation,
    by_id: &BTreeMap<String, &ExplanationObligation>,
) -> (String, Vec<String>) {
    let mut visiting = BTreeSet::new();
    let mut cache = BTreeMap::new();
    effective_with_cache(&obligation.id, by_id, &mut visiting, &mut cache)
}

fn unlock(
    obligation: &ExplanationObligation,
    effective_status: &str,
    gaps: &[String],
) -> Option<String> {
    if effective_status == "locally_closed" {
        return None;
    }
    if let Some(unlock) = &obligation.unlock_condition {
        return Some(unlock.clone());
    }
    let mut parts = Vec::new();
    if !obligation.unresolved.is_empty() {
        parts.push(format!("resolve: {}", obligation.unresolved.join("；")));
    }
    if !obligation.unavailable_authority.is_empty() {
        parts.push(format!(
            "authority: {}",
            obligation.unavailable_authority.join("；")
        ));
    }
    if !gaps.is_empty() {
        parts.push(format!("bind: {}", gaps.join("；")));
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join(" | "))
    }
}

fn view(obligation: &ExplanationObligation, by_id: &BTreeMap<String, &ExplanationObligation>) -> ObligationView {
    let (effective_status, gaps) = effective(obligation, by_id);
    ObligationView {
        id: obligation.id.clone(),
        subject_id: obligation.subject_id.clone(),
        declared_status: obligation.status.clone(),
        unlock_condition: unlock(obligation, &effective_status, &gaps),
        effective_status,
        unresolved: obligation.unresolved.clone(),
        unavailable_authority: obligation.unavailable_authority.clone(),
        missing_evidence: gaps,
    }
}

fn gap_of(view: &ObligationView) -> Option<ObligationGap> {
    if view.effective_status == "locally_closed" {
        return None;
    }
    if view.unresolved.is_empty()
        && view.unavailable_authority.is_empty()
        && view.missing_evidence.is_empty()
    {
        return None;
    }
    Some(ObligationGap {
        obligation_id: view.id.clone(),
        subject_id: view.subject_id.clone(),
        unresolved: view.unresolved.clone(),
        unavailable_authority: view.unavailable_authority.clone(),
        missing_evidence: view.missing_evidence.clone(),
        unlock_condition: view.unlock_condition.clone(),
    })
}

fn report_base(query: &str, subject_id: Option<&str>) -> ObligationReport {
    let mut provenance = Map::new();
    provenance.insert("query".into(), Value::String(query.to_string()));
    ObligationReport {
        schema: SCHEMA_OBLIGATION_REPORT.into(),
        query: query.into(),
        subject_id: subject_id.map(str::to_string),
        obligations: Vec::new(),
        gaps: Vec::new(),
        graph: None,
        status: "undetermined".into(),
        reason: None,
        provenance,
    }
}

fn check_ledger(ledger: &ObligationLedger, report: &mut ObligationReport) -> bool {
    if ledger.schema != SCHEMA_OBLIGATION_LEDGER {
        report.status = "error".into();
        report.reason = Some(format!(
            "ledger.schema 必须是 {SCHEMA_OBLIGATION_LEDGER}，实际是 {}",
            ledger.schema
        ));
        return false;
    }
    let mut seen = BTreeSet::new();
    for obligation in &ledger.obligations {
        if !seen.insert(obligation.id.as_str()) {
            report.status = "undetermined".into();
            report.reason = Some(format!("重复的 obligation id `{}`", obligation.id));
            return false;
        }
    }
    true
}

fn cycles(
    by_id: &BTreeMap<String, &ExplanationObligation>,
) -> Vec<Vec<String>> {
    fn visit(
        id: &str,
        by_id: &BTreeMap<String, &ExplanationObligation>,
        state: &mut BTreeMap<String, u8>,
        stack: &mut Vec<String>,
        out: &mut Vec<Vec<String>>,
    ) {
        let status = state.get(id).copied().unwrap_or(0);
        if status == 1 {
            if let Some(position) = stack.iter().position(|item| item == id) {
                let mut cycle = stack[position..].to_vec();
                cycle.push(id.to_string());
                out.push(cycle);
            }
            return;
        }
        if status == 2 {
            return;
        }
        state.insert(id.to_string(), 1);
        stack.push(id.to_string());
        if let Some(obligation) = by_id.get(id) {
            for dep in &obligation.dependency_obligation_refs {
                if by_id.contains_key(dep) {
                    visit(dep, by_id, state, stack, out);
                }
            }
        }
        stack.pop();
        state.insert(id.to_string(), 2);
    }
    let mut state = BTreeMap::new();
    let mut stack = Vec::new();
    let mut out = Vec::new();
    for id in by_id.keys() {
        visit(id, by_id, &mut state, &mut stack, &mut out);
    }
    out
}

pub use errors::{ledger_errors, obligation_declaration_errors, obligation_errors, report_errors};
pub use report::{obligation_dependency_graph, obligation_gaps, obligation_status};
pub use types::{
    ExplanationObligation, ObligationDependencyGraph, ObligationEdge, ObligationGap,
    ObligationLedger, ObligationNode, ObligationReport, ObligationView, RequiredEvidence,
};
