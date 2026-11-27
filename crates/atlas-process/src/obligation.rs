//! Explanation obligation ledger.
//!
//! An obligation records what must be observed, compared, counterexamined or
//! independently verified before a claim may be closed. `locally_closed` is
//! only effective when every required binding, unresolved item, unavailable
//! authority and dependency obligation is satisfied.

use std::collections::{BTreeMap, BTreeSet};

use atlas_core::OpenName;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// One explanation obligation.
pub const SCHEMA_EXPLANATION_OBLIGATION: &str = "atlas.explanation_obligation/1";
/// A set of obligations.
pub const SCHEMA_OBLIGATION_LEDGER: &str = "atlas.obligation_ledger/1";
/// Status/gaps/dependency query report.
pub const SCHEMA_OBLIGATION_REPORT: &str = "atlas.obligation_report/1";

const STATUSES: [&str; 4] = ["open", "narrowed", "contradicted", "locally_closed"];

/// Required evidence for an obligation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RequiredEvidence {
    /// Observation kinds that must be bound.
    #[serde(default)]
    pub observation_kinds: Vec<OpenName>,
    /// Comparison relations that must be bound.
    #[serde(default)]
    pub comparison_relations: Vec<String>,
    /// Whether a counterfactual observation is required.
    #[serde(default)]
    pub counterfactual_required: bool,
    /// Whether negative cases are required.
    #[serde(default)]
    pub negative_cases_required: bool,
    /// Whether an independent verifier is required.
    #[serde(default)]
    pub independent_verifier_required: bool,
}

/// One obligation record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ExplanationObligation {
    /// Schema id.
    pub schema: String,
    /// Obligation id.
    pub id: String,
    /// Subject (function candidate, unit, claim, session).
    pub subject_id: String,
    /// Open proposition kind.
    pub proposition_kind: OpenName,
    /// Producing operation/session id.
    pub owner: String,
    /// Subject content digest.
    pub candidate_digest: String,
    /// Required evidence.
    pub required_evidence: RequiredEvidence,
    /// Bound evidence refs keyed by observation kind/relation/`counterfactual`/`negative_cases`.
    #[serde(default)]
    pub evidence_bindings: BTreeMap<String, Vec<String>>,
    /// Independent verifier refs.
    #[serde(default)]
    pub verifier_refs: Vec<String>,
    /// Dependency obligation ids.
    #[serde(default)]
    pub dependency_obligation_refs: Vec<String>,
    /// Counterexample refs.
    #[serde(default)]
    pub counterexample_refs: Vec<String>,
    /// Authorities that are needed but unavailable.
    #[serde(default)]
    pub unavailable_authority: Vec<String>,
    /// Known unresolved items.
    #[serde(default)]
    pub unresolved: Vec<String>,
    /// Declared status.
    pub status: String,
    /// Minimal condition to become `locally_closed`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unlock_condition: Option<String>,
    /// Open provenance.
    #[serde(default)]
    pub provenance: Map<String, Value>,
}

/// A set of obligations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ObligationLedger {
    /// Schema id.
    pub schema: String,
    /// Obligations.
    #[serde(default)]
    pub obligations: Vec<ExplanationObligation>,
}

/// One obligation view with declared and effective status.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ObligationView {
    /// Obligation id.
    pub id: String,
    /// Subject.
    pub subject_id: String,
    /// Status declared by the producer.
    pub declared_status: String,
    /// Status after evidence/dependency checks.
    pub effective_status: String,
    /// Conditional unlock.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unlock_condition: Option<String>,
    /// Known unresolved items.
    #[serde(default)]
    pub unresolved: Vec<String>,
    /// Unavailable authorities.
    #[serde(default)]
    pub unavailable_authority: Vec<String>,
    /// Evidence/dependency gaps.
    #[serde(default)]
    pub missing_evidence: Vec<String>,
}

/// One gap row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ObligationGap {
    /// Obligation id.
    pub obligation_id: String,
    /// Subject.
    pub subject_id: String,
    /// Unresolved items.
    #[serde(default)]
    pub unresolved: Vec<String>,
    /// Unavailable authorities.
    #[serde(default)]
    pub unavailable_authority: Vec<String>,
    /// Missing evidence/dependencies.
    #[serde(default)]
    pub missing_evidence: Vec<String>,
    /// Minimal unlock condition.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unlock_condition: Option<String>,
}

/// One node in the dependency graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ObligationNode {
    /// Obligation id.
    pub id: String,
    /// Subject.
    pub subject_id: String,
    /// Effective status.
    pub status: String,
}

/// One dependency edge.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ObligationEdge {
    /// Dependency id.
    pub from: String,
    /// Dependent id.
    pub to: String,
}

/// Dependency graph report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ObligationDependencyGraph {
    /// Nodes.
    #[serde(default)]
    pub nodes: Vec<ObligationNode>,
    /// Edges.
    #[serde(default)]
    pub edges: Vec<ObligationEdge>,
    /// Nodes with no incoming edge.
    #[serde(default)]
    pub roots: Vec<String>,
    /// Cycles, each as an id path.
    #[serde(default)]
    pub cycles: Vec<Vec<String>>,
}

/// Query report shared by `obligation.status/gaps/dependency_graph`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ObligationReport {
    /// Schema id.
    pub schema: String,
    /// `status` / `gaps` / `dependency_graph`.
    pub query: String,
    /// Subject filter, when applicable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject_id: Option<String>,
    /// Obligation views.
    #[serde(default)]
    pub obligations: Vec<ObligationView>,
    /// Gap rows.
    #[serde(default)]
    pub gaps: Vec<ObligationGap>,
    /// Dependency graph, when requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph: Option<ObligationDependencyGraph>,
    /// `ok` / `undetermined` / `error`.
    pub status: String,
    /// Why not ok.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Open provenance.
    #[serde(default)]
    pub provenance: Map<String, Value>,
}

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
