//! Missing-edge derivation: which obligation is still open, and what to do about it.
//!
//! The edge list is a **pure function** of the ledger, so two calls on the same
//! state always name the same edge. Nothing here reads a clock or a counter.

use std::collections::{BTreeMap, BTreeSet};

use atlas_process::{ExplanationObligation, ObligationLedger, RequiredEvidence};
use serde_json::Value;

use crate::{HandcalcEdge, SCHEMA_HANDCALC_EVIDENCE};

/// Fixed order of edge kinds inside one obligation.
pub const KIND_ORDER: [&str; 9] = [
    "declaration",
    "observation",
    "comparison",
    "counterfactual",
    "negative_cases",
    "independent_verifier",
    "dependency",
    "unresolved",
    "unavailable_authority",
];

/// Context needed to phrase one edge for whoever has to close it.
#[derive(Debug, Clone, Default)]
pub struct EdgeContext {
    /// Loop the edges belong to.
    pub loop_id: String,
    /// The claim under examination (quoted in the instruction).
    pub statement: String,
    /// Authority name to Atlas route, declared when the loop was opened.
    pub routes: BTreeMap<String, String>,
    /// Whether the loop budget is exhausted (edges then report blocked_by=budget).
    pub budget_blocked: bool,
}

/// Effective status of every obligation, recomputed from the ledger itself.
pub fn effective_statuses(ledger: &ObligationLedger) -> BTreeMap<String, String> {
    if ledger.schema != atlas_process::SCHEMA_OBLIGATION_LEDGER {
        return BTreeMap::new();
    }
    let report = atlas_process::obligation_gaps(ledger);
    report
        .obligations
        .into_iter()
        .map(|view| (view.id, view.effective_status))
        .collect()
}

/// Obligation ids that take part in a dependency cycle.
pub fn cycle_members(ledger: &ObligationLedger) -> BTreeSet<String> {
    if ledger.schema != atlas_process::SCHEMA_OBLIGATION_LEDGER {
        return BTreeSet::new();
    }
    let report = atlas_process::obligation_dependency_graph(ledger);
    let mut members = BTreeSet::new();
    if let Some(graph) = report.graph {
        for cycle in graph.cycles {
            for id in cycle {
                members.insert(id);
            }
        }
    }
    members
}

/// True when nothing at all has been declared as "what counts as closed".
pub fn requirement_is_empty(requirement: &RequiredEvidence) -> bool {
    requirement.observation_kinds.is_empty()
        && requirement.comparison_relations.is_empty()
        && !requirement.counterfactual_required
        && !requirement.negative_cases_required
        && !requirement.independent_verifier_required
}

fn bound(obligation: &ExplanationObligation, key: &str) -> bool {
    obligation
        .evidence_bindings
        .get(key)
        .map(|values| !values.is_empty())
        .unwrap_or(false)
}

/// Every still-missing edge, in deterministic order.
///
/// Order: dependency-graph roots first, then obligation id, then the fixed
/// edge-kind order, then the edge key.
pub fn derive_edges(ledger: &ObligationLedger, ctx: &EdgeContext) -> Vec<HandcalcEdge> {
    if ledger.schema != atlas_process::SCHEMA_OBLIGATION_LEDGER {
        return Vec::new();
    }
    let ids: BTreeSet<&str> = ledger.obligations.iter().map(|item| item.id.as_str()).collect();
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    let duplicated = ledger
        .obligations
        .iter()
        .any(|item| !seen.insert(item.id.as_str()));
    let cycles = cycle_members(ledger);
    let mut edges: Vec<(bool, String, usize, String, HandcalcEdge)> = Vec::new();

    for obligation in &ledger.obligations {
        let missing_dependencies: Vec<&String> = obligation
            .dependency_obligation_refs
            .iter()
            .filter(|dep| !ids.contains(dep.as_str()))
            .collect();
        let in_cycle = cycles.contains(&obligation.id);
        let blocker = if in_cycle {
            Some("cycle")
        } else if duplicated || !missing_dependencies.is_empty() {
            Some("invalid_ledger")
        } else if ctx.budget_blocked {
            Some("budget")
        } else {
            None
        };
        let root = obligation.dependency_obligation_refs.is_empty();

        let mut push = |kind: &str, key: String, blocked_by: Option<&str>, route: Option<String>| {
            let edge = build_edge(ctx, obligation, kind, &key, blocked_by.map(str::to_string), route);
            let rank = KIND_ORDER
                .iter()
                .position(|item| *item == kind)
                .unwrap_or(KIND_ORDER.len());
            edges.push((
                !root,
                obligation.id.clone(),
                rank,
                key.clone(),
                edge,
            ));
        };

        if requirement_is_empty(&obligation.required_evidence) {
            // Nothing is declared yet: the first edge must be the declaration
            // itself. Atlas does not invent obligations for the caller.
            push("declaration", "declaration".to_string(), blocker.clone(), None);
            continue;
        }

        for kind in &obligation.required_evidence.observation_kinds {
            let key = kind.as_str().to_string();
            if !bound(obligation, &key) {
                push("observation", key, blocker.clone(), None);
            }
        }
        for relation in &obligation.required_evidence.comparison_relations {
            if !bound(obligation, relation) {
                push("comparison", relation.clone(), blocker.clone(), None);
            }
        }
        if obligation.required_evidence.counterfactual_required && !bound(obligation, "counterfactual")
        {
            push(
                "counterfactual",
                "counterfactual".to_string(),
                blocker.clone(),
                None,
            );
        }
        if obligation.required_evidence.negative_cases_required && !bound(obligation, "negative_cases")
        {
            push(
                "negative_cases",
                "negative_cases".to_string(),
                blocker.clone(),
                None,
            );
        }
        if obligation.required_evidence.independent_verifier_required
            && obligation.verifier_refs.is_empty()
        {
            push(
                "independent_verifier",
                "independent_verifier".to_string(),
                blocker.clone(),
                None,
            );
        }
        for dep in &missing_dependencies {
            push(
                "dependency",
                (*dep).clone(),
                Some("invalid_ledger"),
                None,
            );
        }
        for item in &obligation.unresolved {
            push("unresolved", item.clone(), blocker.clone(), None);
        }
        for authority in &obligation.unavailable_authority {
            let route = ctx.routes.get(authority).cloned();
            push(
                "unavailable_authority",
                authority.clone(),
                Some("unavailable_authority"),
                route,
            );
        }
    }

    edges.sort_by(|left, right| {
        left.0
            .cmp(&right.0)
            .then_with(|| left.1.cmp(&right.1))
            .then_with(|| left.2.cmp(&right.2))
            .then_with(|| left.3.cmp(&right.3))
    });
    let mut out: Vec<HandcalcEdge> = Vec::new();
    let mut dedup: BTreeSet<(String, String, String)> = BTreeSet::new();
    for (_, _, _, _, edge) in edges {
        let identity = (
            edge.obligation_id.clone(),
            edge.kind.clone(),
            edge.key.clone(),
        );
        if dedup.insert(identity) {
            out.push(edge);
        }
    }
    out
}

/// Stable identifier of an edge, used in receipts.
pub fn edge_id(edge: &HandcalcEdge) -> String {
    format!("{}:{}:{}", edge.obligation_id, edge.kind, edge.key)
}

fn build_edge(
    ctx: &EdgeContext,
    obligation: &ExplanationObligation,
    kind: &str,
    key: &str,
    blocked_by: Option<String>,
    atlas_route: Option<String>,
) -> HandcalcEdge {
    let unlock = match (&obligation.unlock_condition, kind, &atlas_route) {
        (Some(condition), _, _) => Some(condition.clone()),
        (None, "unavailable_authority", Some(route)) => {
            Some(format!("需要权威 `{key}`；Atlas 侧真实路由：`{route}`"))
        }
        (None, "unavailable_authority", None) => Some(format!(
            "需要权威 `{key}`；Atlas 侧没有可达路由（开 loop 时用 --atlas-routes 登记），手算关不掉这条边"
        )),
        (None, _, _) => Some(format!("补齐 `{kind}` 证据 `{key}`")),
    };
    HandcalcEdge {
        schema: crate::SCHEMA_HANDCALC_EDGE.into(),
        loop_id: ctx.loop_id.clone(),
        obligation_id: obligation.id.clone(),
        subject_id: obligation.subject_id.clone(),
        kind: kind.to_string(),
        key: key.to_string(),
        required: true,
        unlock_condition: unlock,
        instruction: build_instruction(ctx, obligation, kind, key, atlas_route.as_deref()),
        accepted_schema: SCHEMA_HANDCALC_EVIDENCE.into(),
        atlas_route,
        blocked_by,
    }
}

/// Self-contained instruction: what to compute and which fields to fill.
fn build_instruction(
    ctx: &EdgeContext,
    obligation: &ExplanationObligation,
    kind: &str,
    key: &str,
    atlas_route: Option<&str>,
) -> String {
    let mut lines: Vec<String> = Vec::new();
    lines.push(format!(
        "义务 `{}`（subject `{}`）还缺一条 `{}` 边。",
        obligation.id, obligation.subject_id, kind
    ));
    if !ctx.statement.trim().is_empty() {
        lines.push(format!("命题：{}", ctx.statement));
    }
    match kind {
        "declaration" => {
            lines.push("先声明「什么算闭合」——Atlas 不替你编造义务。".into());
            lines.push(
                "在 value 里写 {\"required_evidence\": {...}}，字段含义：".into(),
            );
            lines.push("  observation_kinds: [「要观测的量」] —— 每个都会变成一条观测边".into());
            lines.push("  comparison_relations: [「要比较的关系」] —— 每个都会变成一条比较边".into());
            lines.push("  counterfactual_required: true/false —— 是否必须给反事实".into());
            lines.push("  negative_cases_required: true/false —— 是否必须给反例".into());
            lines.push("  independent_verifier_required: true/false —— 是否必须由独立验证者复核".into());
            lines.push("required_evidence 至少写一项；全空会被拒绝（不能把闭合条件留空）。".into());
        }
        "observation" => {
            lines.push(format!("要观测量 `{key}`：算它的数值或明确结构。").into());
            lines.push("condition 里写清：scope（测哪个范围/哪一层）、unit（单位）、condition（测量条件）、estimator（估计方法）。".into());
            lines.push("value 放这个量的读数；不要把不同单位的数混在一起。".into());
        }
        "comparison" => {
            lines.push(format!("要比较关系 `{key}`：给出被比较的两侧与结论。").into());
            lines.push("condition.reference 必填：写被比较对象的引用（artifact:sha256:... 或明确的 id）。".into());
            lines.push("condition 里同样写清 scope / unit / condition / estimator。".into());
        }
        "counterfactual" => {
            lines.push("要反事实：给出「如果换掉某个条件会怎样」的观测，并写清改了哪个条件。".into());
            lines.push("condition.condition 写被改动的条件，condition.estimator 写反事实的构造方式。".into());
        }
        "negative_cases" => {
            lines.push("要负例：给出至少一个「结论不成立」的案例，并写清它为什么是负例。".into());
            lines.push("value 放负例集合；condition 写该负例成立的范围与条件。".into());
        }
        "independent_verifier" => {
            lines.push("要独立验证：由与原测量无关的验证者复核这条义务。".into());
            lines.push("producer.name 写验证者，producer.method 写复核方法，value 写复核结论。".into());
            lines.push("producer.kind 必须是 external；atlas_computed 必须是 false。".into());
        }
        "dependency" => {
            lines.push(format!(
                "义务 `{}` 依赖 `{key}`，但该依赖在台账里不存在。",
                obligation.id
            ));
            lines.push("这条边不是手算能补的：先修台账（补上依赖义务或删掉悬空引用）。".into());
        }
        "unresolved" => {
            lines.push(format!("要解决未解项 `{key}`。").into());
            lines.push("value 写解决结果；若仍未解决，status 不要写 ok，并在 unresolved 里写明还差什么。".into());
        }
        "unavailable_authority" => {
            lines.push(format!("需要当前拿不到的权威 `{key}`——这条边手算关不掉。").into());
            match atlas_route {
                Some(route) => {
                    lines.push(format!("Atlas 侧真实路由：`{route}`（走这条路由拿权威）。").into())
                }
                None => lines.push("Atlas 侧没有可达路由：只能由用户提供该权威，或改写义务让它不再需要这份权威。".into()),
            }
        }
        _ => {}
    }
    lines.push(format!(
        "产出 schema `{}`：obligation_id=`{}`、edge_kind=`{}`、key=`{}`、status、value、unresolved、producer{{kind,name,method,at}}、condition{{scope,unit,condition,estimator}}、atlas_computed。",
        SCHEMA_HANDCALC_EVIDENCE, obligation.id, kind, key
    ));
    lines.push("status=ok 必须带 value；status≠ok 必须不带 value 且 unresolved 非空（缺失不许折叠成 ok）。".into());
    lines.push("producer.kind 只能是 external，atlas_computed 只能是 false：手算证据不得声称由 Atlas 算出。".into());
    lines.join("\n")
}

/// JSON view of a requirement, used when the declaration is written back.
pub fn requirement_to_value(requirement: &RequiredEvidence) -> Value {
    serde_json::json!({
        "observation_kinds": requirement
            .observation_kinds
            .iter()
            .map(|kind| kind.as_str().to_string())
            .collect::<Vec<String>>(),
        "comparison_relations": requirement.comparison_relations.clone(),
        "counterfactual_required": requirement.counterfactual_required,
        "negative_cases_required": requirement.negative_cases_required,
        "independent_verifier_required": requirement.independent_verifier_required,
    })
}
