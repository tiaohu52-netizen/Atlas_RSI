use super::*;
use crate::cost::Cost;
use crate::program::{build as build_program, Coverage, ModuleCard};
use crate::reliability::{Band, Level, Reliability};
use crate::report::{Provenance, SelfReportEntry};

fn report_entry(kind: ReliabilityType, allowed: AllowedUse) -> SelfReportEntry {
    SelfReportEntry {
        id: "r1".to_string(),
        level: Level::L1,
        question: "q".to_string(),
        value: serde_json::json!({"role": 0.1}),
        cost: Cost::new("backward", 1.0).unwrap(),
        provenance: Provenance {
            model: "m".to_string(),
            corpus: "c".to_string(),
            batch: "b".to_string(),
            seed: Some(1),
            evidence: vec!["role:r1".to_string()],
        },
        reliability: Reliability {
            kind,
            radius: Some(0.1),
            n: Some(3),
            band: Some(Band { lo: 0.1, hi: 0.3 }),
            cond_g: None,
        },
        null: None,
        allowed_use: allowed,
        cannot_answer: None,
        statistic: Some(0.2),
        threshold: Some(0.0),
        swing: Some(1.0),
        distance: Some(0.0),
    }
}

fn report(entries: Vec<SelfReportEntry>) -> SelfReportLedger {
    SelfReportLedger {
        schema: crate::report::SCHEMA_SELF_REPORT.to_string(),
        model: "m".to_string(),
        corpus: "c".to_string(),
        reports: entries,
        unanswered: Vec::new(),
    }
}

fn role() -> RoleArtifact {
    RoleArtifact {
        schema: crate::role::SCHEMA_ROLE.to_string(),
        model: "m".to_string(),
        corpus: "c".to_string(),
        cond_threshold: 1e8,
        linearization_radius: Some(0.1),
        variables: Vec::new(),
        tasks: Vec::new(),
        data: Vec::new(),
        projection: None,
        cards: Vec::new(),
        missing: Vec::new(),
        data_scalars: Vec::new(),
        replicas: Vec::new(),
    }
}

fn program() -> ProgramLedger {
    build_program(ProgramLedger {
        schema: crate::program::SCHEMA_PROGRAM_LEDGER.to_string(),
        model: "m".to_string(),
        program: "p".to_string(),
        reach_floor: 0.05,
        modules: vec![ModuleCard {
            id: "mod".to_string(),
            name: "mod".to_string(),
            jacobian: vec![vec![1.0]],
            response: vec![1.0],
            gradient: vec![1.0],
            cost: Cost::new("backward", 1.0).unwrap(),
            path: vec!["model".to_string()],
            null: None,
            radius: Some(0.1),
            reach: 0.5,
        }],
        function_effects: Vec::new(),
        effects: Vec::new(),
        coverage: Coverage::default(),
        uncovered_high_reach: Vec::new(),
    })
    .unwrap()
}

#[test]
fn u_entry_in_decision_is_a_violation() {
    let ledger = report(vec![report_entry(ReliabilityType::U, AllowedUse::Decision)]);
    let audit = audit(Some(&ledger), Some(&role()), None, Some(&program()));
    assert!(!audit.ok);
    assert!(audit
        .violations
        .iter()
        .any(|v| v.check == "report:u_p_isolation"));
}

#[test]
fn scalar_without_projection_is_a_violation() {
    let mut role = role();
    role.cards.push(crate::role::RoleCard {
        id: "role:a:b:c".to_string(),
        data: "a".to_string(),
        task: "b".to_string(),
        variable: "c".to_string(),
        loss: 1.0,
        g_z: vec![1.0],
        g_f: vec![1.0],
        g_vv: vec![vec![1.0]],
        influence_profile: Vec::new(),
        novelty: None,
        redundancy: None,
        role: Some(0.5),
        role_samples: Vec::new(),
        scalar: Some(0.5),
        projection: None,
        cond_g: Some(1.0),
        radius: None,
        reliability: Reliability::exact(),
        status: crate::role::RoleStatus::Computed,
        note: None,
        null: None,
        cost: Cost::new("backward", 1.0).unwrap(),
    });
    let audit = audit(None, Some(&role), None, None);
    assert!(!audit.ok);
    assert!(audit
        .violations
        .iter()
        .any(|v| v.check == "role:three_index"));
}

#[test]
fn clean_report_and_program_pass() {
    let ledger = report(vec![report_entry(ReliabilityType::S, AllowedUse::Decision)]);
    let audit = audit(Some(&ledger), Some(&role()), None, Some(&program()));
    assert!(audit.ok, "{:?}", audit.violations);
}
