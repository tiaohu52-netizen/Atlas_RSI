use super::*;

#[test]
fn real_catalog_plans_a_typed_checker() {
    let catalog = Catalog::discover();
    let operations = operation_specs(&catalog).unwrap();
    let plan = atlas_capability::plan(
        &operations,
        &["atlas.value.json/1"],
        "atlas.check_report/1",
    );
    assert!(plan.complete, "{plan:?}");
    assert_eq!(plan.nodes.len(), 1);
    assert_eq!(plan.nodes[0].operation, "check.artifact");
    assert_eq!(
        plan.inputs,
        vec![atlas_capability::PlanInput {
            name: "atlas.value.json/1".into(),
            schema: "atlas.value.json/1".into(),
        }]
    );
}
