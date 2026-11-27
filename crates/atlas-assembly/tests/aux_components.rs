//! Regression for the four formerly unwired arithmetic components.

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use std::collections::BTreeMap;

#[test]
fn auxiliary_components_are_routed_through_the_single_catalog() {
    let catalog = Catalog::discover();
    for operation in [
        "budget.plan",
        "capcurve.fit",
        "routestat.report",
        "capability-ledger.delta",
    ] {
        assert!(
            catalog.operation(operation).is_some(),
            "auxiliary operation `{operation}` 未进入唯一组件目录"
        );
    }
}

#[test]
fn budget_plan_runs_end_to_end_over_declared_inputs() {
    let problem = atlas_budget::BudgetProblem::new(
        "fixture",
        10,
        vec![
            atlas_budget::BudgetItem::new("a", 6, 10.0),
            atlas_budget::BudgetItem::new("b", 5, 9.0),
            atlas_budget::BudgetItem::new("c", 4, 7.0),
        ],
    );
    let mut inputs = BTreeMap::new();
    inputs.insert(
        "problem".to_string(),
        TypedValue {
            schema: atlas_budget::SCHEMA_PROBLEM.to_string(),
            value: serde_json::to_value(&problem).expect("problem serializes"),
        },
    );
    let result = Catalog::discover().invoke("budget.plan", &inputs);
    assert_eq!(result.status, ResultStatus::Ready, "{:?}", result.issues);
    let output = result.output.expect("ready result has output");
    assert_eq!(output.schema, atlas_budget::SCHEMA_SOLUTION);
    let mut selected: Vec<String> = output.value["selected"]
        .as_array()
        .expect("selected is an array")
        .iter()
        .map(|item| item["id"].as_str().expect("item id").to_string())
        .collect();
    selected.sort();
    assert_eq!(selected, vec!["a", "c"]);
    assert_eq!(output.value["status"], "optimal");
    assert_eq!(output.value["total_cost_bytes"], 10);
    assert_eq!(output.value["total_benefit"], 17.0);
}
