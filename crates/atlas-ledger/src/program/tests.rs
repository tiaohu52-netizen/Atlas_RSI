use super::*;

fn module(id: &str, path: &[&str], reach: f64) -> ModuleCard {
    ModuleCard {
        id: id.to_string(),
        name: id.to_string(),
        jacobian: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
        response: vec![0.1, 0.2],
        gradient: vec![0.3, 0.4],
        cost: Cost::new("backward", 1.0).unwrap(),
        path: path.iter().map(|part| part.to_string()).collect(),
        null: None,
        radius: Some(0.1),
        reach,
    }
}

fn effect(id: &str, module: Option<&str>, path: &[&str]) -> FunctionEffect {
    FunctionEffect {
        id: id.to_string(),
        function: "I_f".to_string(),
        value: 0.5,
        unit: "loss".to_string(),
        module: module.map(|value| value.to_string()),
        path: path.iter().map(|part| part.to_string()).collect(),
        note: None,
    }
}

fn ledger(effects: Vec<FunctionEffect>) -> ProgramLedger {
    ProgramLedger {
        schema: SCHEMA_PROGRAM_LEDGER.to_string(),
        model: "toy".to_string(),
        program: "toy".to_string(),
        reach_floor: 0.05,
        modules: vec![
            module("mlp", &["model", "h", "mlp"], 0.8),
            module("attn", &["model", "h", "attn"], 0.6),
            module("shared", &["model", "shared"], 0.02),
        ],
        function_effects: effects,
        effects: Vec::new(),
        coverage: Coverage::default(),
        uncovered_high_reach: Vec::new(),
    }
}

#[test]
fn module_id_maps_to_program_path() {
    let out = build(ledger(vec![effect("e1", Some("mlp"), &["ignored"])])).unwrap();
    assert_eq!(out.effects[0].status, MappingStatus::Mapped);
    assert_eq!(out.effects[0].path, vec!["model", "h", "mlp"]);
    assert_eq!(out.coverage.mapped, 1);
}

#[test]
fn exact_path_maps_and_unmatched_is_unknown() {
    let out = build(ledger(vec![
        effect("e1", None, &["model", "h", "attn"]),
        effect("e2", None, &["model", "missing"]),
    ]))
    .unwrap();
    assert_eq!(out.effects[0].status, MappingStatus::Mapped);
    assert_eq!(out.effects[1].status, MappingStatus::Unknown);
    assert_eq!(out.coverage.unknown, 1);
}

#[test]
fn high_reach_without_effect_is_listed() {
    let out = build(ledger(vec![effect("e1", Some("mlp"), &[])])).unwrap();
    assert_eq!(out.uncovered_high_reach, vec!["attn".to_string()]);
}

#[test]
fn wrong_jacobian_shape_is_rejected() {
    let mut input = ledger(Vec::new());
    input.modules[0].response.pop();
    assert!(build(input).is_err());
}
