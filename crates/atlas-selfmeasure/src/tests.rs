use super::*;

use atlas_core::{Scope, Unit};
use serde_json::json;

fn pathway(id: &str, role: &str, kind: &str) -> InternalPathway {
    InternalPathway {
        id: id.to_string(),
        role: role.to_string(),
        kind: kind.to_string(),
        computes: "算点东西".to_string(),
        state: None,
        table_ref: None,
    }
}

fn observable(quantity: &str, path: &str) -> ObservableQuantity {
    ObservableQuantity {
        quantity: quantity.to_string(),
        path: path.to_string(),
        computes: "模型自己算".to_string(),
        unit: Unit::Nat,
        axis: vec!["head".to_string()],
        estimator: "模型自身分布".to_string(),
        scope: Scope::NotApplicable,
        depends_on: Vec::new(),
    }
}

/// 一个没见过的家族（4 层 attention 通路）—— 新家族零探针的输入。
fn sample_declaration() -> DeclarationV3 {
    let mut pathways = Vec::new();
    for layer in 0..4 {
        pathways.push(pathway(
            &format!("model.layers.{layer}.attn"),
            "attention-like",
            "attention",
        ));
    }
    DeclarationV3 {
        schema: SCHEMA_DECLARATION_V3.to_string(),
        model: "bonsai2:2000".to_string(),
        pathways,
        observables: vec![observable("attn.entropy", "attention-like:L")],
    }
}

#[test]
fn declaration_v3_round_trip() {
    let declaration = sample_declaration();
    let text = serde_json::to_string(&declaration).unwrap();
    let back: DeclarationV3 = serde_json::from_str(&text).unwrap();
    assert_eq!(declaration, back);
}

#[test]
fn quantity_in_many_layers_expands_to_many_items() {
    let plan = observation_plan(&sample_declaration());
    assert_eq!(plan.len(), 4);
    assert!(plan.iter().all(|item| item.is_ready()));
    assert!(plan.iter().all(|item| item.pathway_id.is_some()));
    // 每条都指回声明里的具体通路
    let declaration = sample_declaration();
    assert!(plan.iter().all(|item| {
        item.pathway_id
            .as_deref()
            .map(|id| declaration.pathway(id).is_some())
            .unwrap_or(false)
    }));
}

#[test]
fn single_layer_selector_picks_one_pathway() {
    let mut declaration = sample_declaration();
    declaration.observables = vec![observable("attn.entropy", "attention-like:L2")];
    let plan = observation_plan(&declaration);
    assert_eq!(plan.len(), 1);
    assert_eq!(plan[0].pathway_id.as_deref(), Some("model.layers.2.attn"));
}

#[test]
fn duplicate_observables_are_deduplicated() {
    let mut declaration = sample_declaration();
    declaration
        .observables
        .push(observable("attn.entropy", "attention-like:L"));
    let plan = observation_plan(&declaration);
    assert_eq!(plan.len(), 4);
}

#[test]
fn dependencies_sort_before_dependents() {
    let mut declaration = sample_declaration();
    let mut probs = observable("attn.probs", "attention-like:L");
    probs.depends_on = Vec::new();
    let mut entropy = observable("attn.entropy", "attention-like:L");
    entropy.depends_on = vec!["attn.probs".to_string()];
    // 故意把依赖方写在前面：排序不能受声明顺序影响。
    declaration.observables = vec![entropy, probs];
    let plan = observation_plan(&declaration);
    assert_eq!(plan[0].quantity, "attn.probs");
    assert_eq!(plan.last().unwrap().quantity, "attn.entropy");
}

#[test]
fn budget_truncates_and_reports_dropped() {
    let declaration = sample_declaration();
    let budget = PlanBudget {
        max_items: Some(2),
        max_per_quantity: None,
    };
    let report = observation_plan_with_budget(&declaration, &budget);
    assert_eq!(report.items.len(), 2);
    assert_eq!(report.dropped.len(), 2);
    assert_eq!(report.n_ready, 2);
    assert_eq!(report.n_missing, 0);
}

#[test]
fn per_quantity_cap_keeps_first_instances_only() {
    let declaration = sample_declaration();
    let budget = PlanBudget {
        max_items: None,
        max_per_quantity: Some(1),
    };
    let report = observation_plan_with_budget(&declaration, &budget);
    assert_eq!(report.items.len(), 1);
    assert_eq!(report.dropped.len(), 3);
}

#[test]
fn unmatched_path_is_reported_as_missing() {
    let mut declaration = sample_declaration();
    declaration.observables = vec![observable("ngram.hit", "table-lookup:L")];
    let plan = observation_plan(&declaration);
    assert_eq!(plan.len(), 1);
    assert_eq!(plan[0].status, PlanStatus::Missing);
    assert!(plan[0]
        .reason
        .as_deref()
        .unwrap_or("")
        .contains("该通路不提供此量"));
}

#[test]
fn declared_only_pathway_is_reported_as_missing() {
    let mut declaration = sample_declaration();
    declaration.pathways.push(pathway(
        "model.layers.0.ngram",
        "table-lookup",
        KIND_DECLARED_ONLY,
    ));
    declaration.observables = vec![observable("ngram.hit", "table-lookup:L")];
    let plan = observation_plan(&declaration);
    assert_eq!(plan.len(), 1);
    assert!(plan[0].is_missing());
    assert!(plan[0]
        .reason
        .as_deref()
        .unwrap_or("")
        .contains("该通路不提供此量"));
}

#[test]
fn table_lookup_without_table_ref_is_missing() {
    let mut declaration = sample_declaration();
    declaration.pathways.push(pathway(
        "model.layers.0.ngram",
        "table-lookup",
        KIND_TABLE_LOOKUP,
    ));
    declaration.observables = vec![observable("ngram.hit", "table-lookup:L")];
    let plan = observation_plan(&declaration);
    assert_eq!(plan.len(), 1);
    assert!(plan[0].is_missing());
}

#[test]
fn state_recurrence_without_state_is_missing() {
    let mut declaration = sample_declaration();
    declaration.pathways.push(pathway(
        "model.layers.0.ssm",
        "ssm-like",
        KIND_STATE_RECURRENCE,
    ));
    declaration.observables = vec![observable("ssm.state", "ssm-like:L")];
    let plan = observation_plan(&declaration);
    assert_eq!(plan.len(), 1);
    assert!(plan[0].is_missing());
}

#[test]
fn every_missing_item_states_the_required_phrase() {
    let mut declaration = sample_declaration();
    declaration.pathways.push(pathway(
        "model.layers.0.ngram",
        "table-lookup",
        KIND_TABLE_LOOKUP,
    ));
    declaration.observables = vec![
        observable("ngram.hit", "table-lookup:L"),
        observable("moe.route", "moe-expert:L"),
    ];
    let plan = observation_plan(&declaration);
    let missing: Vec<&PlanItem> = plan.iter().filter(|item| item.is_missing()).collect();
    assert_eq!(missing.len(), 2);
    for item in missing {
        assert!(item
            .reason
            .as_deref()
            .unwrap_or("")
            .contains("该通路不提供此量"));
    }
}

#[test]
fn plan_item_that_cannot_point_back_is_rejected() {
    let declaration = sample_declaration();
    let mut plan = observation_plan(&declaration);
    plan[0].quantity = "attn.invented".to_string();
    assert!(check_grounding(&declaration, &plan).is_err());
    assert!(!grounding_violations(&declaration, &plan).is_empty());
}

#[test]
fn plan_item_with_unknown_pathway_is_rejected() {
    let declaration = sample_declaration();
    let mut plan = observation_plan(&declaration);
    plan[0].pathway_id = Some("model.layers.99.ghost".to_string());
    assert!(check_grounding(&declaration, &plan).is_err());
}

#[test]
fn every_generated_item_points_back_to_the_declaration() {
    let declaration = sample_declaration();
    let plan = observation_plan(&declaration);
    assert!(grounding_violations(&declaration, &plan).is_empty());
    assert!(check_grounding(&declaration, &plan).is_ok());
}

#[test]
fn dependency_cycle_is_rejected() {
    let mut declaration = sample_declaration();
    let mut a = observable("a.q", "attention-like:L");
    a.depends_on = vec!["b.q".to_string()];
    let mut b = observable("b.q", "attention-like:L");
    b.depends_on = vec!["a.q".to_string()];
    declaration.observables = vec![a, b];
    assert!(matches!(
        try_observation_plan(&declaration),
        Err(PlanError::DependencyCycle { .. })
    ));
}

#[test]
fn unknown_dependency_is_rejected() {
    let mut declaration = sample_declaration();
    let mut o = observable("attn.entropy", "attention-like:L");
    o.depends_on = vec!["attn.probs".to_string()];
    declaration.observables = vec![o];
    assert!(matches!(
        try_observation_plan(&declaration),
        Err(PlanError::UnknownDependency { .. })
    ));
}

#[test]
fn unsupported_schema_is_rejected() {
    let mut declaration = sample_declaration();
    declaration.schema = "atlas.declaration/2".to_string();
    assert!(matches!(
        try_observation_plan(&declaration),
        Err(PlanError::UnsupportedSchema { .. })
    ));
}

#[test]
fn duplicate_pathway_id_is_rejected() {
    let mut declaration = sample_declaration();
    declaration.pathways.push(pathway(
        "model.layers.0.attn",
        "attention-like",
        "attention",
    ));
    assert!(matches!(
        try_observation_plan(&declaration),
        Err(PlanError::DuplicatePathwayId { .. })
    ));
}

#[test]
fn conflicting_caliber_for_same_quantity_is_rejected() {
    let mut declaration = sample_declaration();
    let mut other = observable("attn.entropy", "attention-like:L");
    other.estimator = "另一个估计器".to_string();
    declaration.observables.push(other);
    assert!(matches!(
        try_observation_plan(&declaration),
        Err(PlanError::ConflictingObservable { .. })
    ));
}

#[test]
fn invalid_path_pattern_is_rejected() {
    let mut declaration = sample_declaration();
    declaration.observables = vec![observable("attn.entropy", "attention-like:Lx")];
    assert!(matches!(
        try_observation_plan(&declaration),
        Err(PlanError::InvalidPathPattern { .. })
    ));
}

#[test]
fn empty_declaration_yields_empty_plan() {
    let declaration = DeclarationV3 {
        schema: SCHEMA_DECLARATION_V3.to_string(),
        model: String::new(),
        pathways: Vec::new(),
        observables: Vec::new(),
    };
    assert!(observation_plan(&declaration).is_empty());
    assert!(try_observation_plan(&declaration).is_ok());
}

#[test]
fn measure_payload_carries_path_and_quantity() {
    let plan = observation_plan(&sample_declaration());
    let payload = plan[0].measure_payload();
    assert_eq!(payload["quantity"], json!("attn.entropy"));
    assert_eq!(payload["path"], json!("attention-like:L"));
    assert!(payload["pathway_id"].is_string());
}

#[test]
fn declaration_json_round_trip_through_value() {
    let declaration = sample_declaration();
    let value = declaration.to_json_value().unwrap();
    let back = DeclarationV3::from_json_value(&value).unwrap();
    assert_eq!(declaration, back);
}

#[test]
fn observation_plan_preserves_invocation_and_open_execution_parameters() {
    let mut plan = observation_plan(&sample_declaration());
    let mut item = serde_json::to_value(&plan[0]).unwrap();
    item["invocation"] = json!(2);
    item["future_selector"] = json!({"head": 3, "policy": "explicit"});
    plan[0] = serde_json::from_value(item).unwrap();
    let restored: PlanItem = serde_json::from_value(serde_json::to_value(&plan[0]).unwrap()).unwrap();
    assert_eq!(restored.invocation, Some(2));
    assert_eq!(restored.measure_payload()["invocation"], json!(2));
    assert_eq!(restored.measure_payload()["future_selector"], json!({"head":3,"policy":"explicit"}));
}
