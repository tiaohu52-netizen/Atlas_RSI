use super::*;
use crate::cost::Cost;
use crate::reliability::{AllowedUse, Level, Reliability};
use crate::report::{Provenance, SelfReportEntry};
use serde_json::json;

fn entry(
    id: &str,
    band: Option<Band>,
    kind: ReliabilityType,
    statistic: f64,
) -> SelfReportEntry {
    let reliability = Reliability {
        kind,
        radius: None,
        n: Some(5),
        band,
        cond_g: None,
    };
    let mut entry = SelfReportEntry {
        id: id.to_string(),
        level: Level::L1,
        question: "q".to_string(),
        value: json!({"role": statistic}),
        cost: Cost::new("backward", 1.0).unwrap(),
        provenance: Provenance {
            model: "toy".to_string(),
            corpus: "toy".to_string(),
            batch: "d1".to_string(),
            seed: Some(1),
            evidence: vec!["role".to_string()],
        },
        reliability,
        null: None,
        allowed_use: AllowedUse::Exploration,
        cannot_answer: None,
        statistic: Some(statistic),
        threshold: Some(0.0),
        swing: Some(1.0),
        distance: Some(0.0),
    };
    entry.allowed_use = crate::report::derive_allowed_use(&entry).unwrap();
    entry
}

fn ledger(entries: Vec<SelfReportEntry>) -> SelfReportLedger {
    SelfReportLedger {
        schema: crate::report::SCHEMA_SELF_REPORT.to_string(),
        model: "toy".to_string(),
        corpus: "toy".to_string(),
        reports: entries,
        unanswered: Vec::new(),
    }
}

fn candidates(queries: Vec<QueryCandidate>) -> QueryCandidates {
    QueryCandidates {
        schema: SCHEMA_QUERY_CANDIDATES.to_string(),
        unit: "backward".to_string(),
        queries,
    }
}

fn query(id: &str, cost: f64, shrink: f64) -> QueryCandidate {
    QueryCandidate {
        id: id.to_string(),
        kind: QueryKind::Seed,
        cost: Cost::new("backward", cost).unwrap(),
        shrink,
        report: None,
        seeds: Some(1),
        note: None,
    }
}

#[test]
fn exact_decision_needs_no_query() {
    let ledger = ledger(vec![entry("a", None, ReliabilityType::E, 0.3)]);
    let plan = plan(&ledger, &candidates(vec![query("q", 1.0, 0.5)]), 10.0).unwrap();
    assert_eq!(plan.plans[0].status, PlanStatus::Resolved);
    assert_eq!(plan.plans[0].allowed_use, AllowedUse::Decision);
    assert_eq!(plan.spent, 0.0);
}

#[test]
fn crossing_band_is_resolved_by_perfect_query() {
    let band = Band { lo: -0.2, hi: 0.8 };
    let ledger = ledger(vec![entry("a", Some(band), ReliabilityType::S, 0.3)]);
    let plan = plan(&ledger, &candidates(vec![query("q", 0.1, 1.0)]), 10.0).unwrap();
    let decision = &plan.plans[0];
    assert_eq!(decision.status, PlanStatus::Resolved);
    assert_eq!(decision.steps.len(), 1);
    assert_eq!(decision.allowed_use, AllowedUse::Decision);
    assert!((plan.spent - 0.1).abs() < 1e-12);
}

#[test]
fn zero_budget_marks_budget_exhausted() {
    let band = Band { lo: -0.2, hi: 0.8 };
    let ledger = ledger(vec![entry("a", Some(band), ReliabilityType::S, 0.3)]);
    let plan = plan(&ledger, &candidates(vec![query("q", 2.0, 1.0)]), 0.0).unwrap();
    assert_eq!(plan.plans[0].status, PlanStatus::BudgetExhausted);
    assert_eq!(plan.plans[0].escalate_to, Some(ReliabilityType::U));
    assert_eq!(plan.plans[0].allowed_use, AllowedUse::Exploration);
}

#[test]
fn low_voi_is_not_bought() {
    let band = Band { lo: -0.2, hi: 0.8 };
    let mut entry = entry("a", Some(band), ReliabilityType::S, 0.3);
    entry.swing = Some(0.01);
    let ledger = ledger(vec![entry]);
    let plan = plan(&ledger, &candidates(vec![query("q", 100.0, 1.0)]), 1000.0).unwrap();
    assert_eq!(plan.plans[0].status, PlanStatus::Unresolved);
    assert_eq!(plan.plans[0].steps.len(), 0);
    assert_eq!(plan.plans[0].escalate_to, Some(ReliabilityType::U));
}

#[test]
fn unknown_without_band_is_not_planned_or_claimed_crossing() {
    let ledger = ledger(vec![entry("u", None, ReliabilityType::U, 0.3)]);
    let plan = plan(&ledger, &candidates(vec![query("q", 1.0, 0.5)]), 10.0).unwrap();
    assert_eq!(plan.plans[0].status, PlanStatus::Unresolved);
    assert_eq!(plan.plans[0].spent, 0.0);
    assert_eq!(plan.plans[0].escalate_to, Some(ReliabilityType::U));
    assert!(plan.plans[0].note.as_deref().unwrap().contains("band"));
}

#[test]
fn targeted_query_does_not_apply_elsewhere() {
    let band = Band { lo: -0.2, hi: 0.8 };
    let ledger = ledger(vec![entry("a", Some(band), ReliabilityType::S, 0.3)]);
    let mut q = query("q", 1.0, 1.0);
    q.report = Some("other".to_string());
    let plan = plan(&ledger, &candidates(vec![q]), 10.0).unwrap();
    assert_eq!(plan.plans[0].status, PlanStatus::Unresolved);
    assert_eq!(plan.plans[0].steps.len(), 0);
}
