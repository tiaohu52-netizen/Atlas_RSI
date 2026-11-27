use super::*;
use crate::{DeclarationV3, ObservableQuantity};
use atlas_core::{Scope, Unit};

fn declaration() -> DeclarationV4 {
    DeclarationV4::from_v3(&DeclarationV3 {
        schema: crate::SCHEMA_DECLARATION_V3.to_string(),
        model: "m".to_string(),
        pathways: Vec::new(),
        observables: vec![ObservableQuantity {
            quantity: "attn.entropy".to_string(),
            path: "attention-like:L".to_string(),
            computes: "entropy".to_string(),
            unit: Unit::from_name("bits"),
            axis: Vec::new(),
            estimator: "entropy".to_string(),
            scope: Scope::Train,
            depends_on: Vec::new(),
        }],
    })
}

#[test]
fn inspection_counts_without_inventing_values() {
    let report = DeclarationInspection::of(&declaration());
    assert_eq!(report.n_pathways_declared, 0);
    assert_eq!(report.n_observables, 1);
    assert_eq!(report.n_measurements, 0);
    assert_eq!(report.n_measurements_provided, 0);
    assert!(report.reference_violations.is_empty());
}

#[test]
fn inspection_reports_groups_and_violations() {
    let mut declaration = declaration();
    declaration.variables.push("lora".to_string());
    let report = DeclarationInspection::of(&declaration);
    assert_eq!(report.n_variables, 1);
    assert!(report
        .reference_violations
        .iter()
        .any(|message| message.contains("lora")));
    assert!(report.summary().contains("reference violations: 1"));
}
