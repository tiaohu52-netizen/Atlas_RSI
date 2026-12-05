//! 目录提升面：发现的公式与组合被实时提升进目录会话。

use super::*;
use atlas_assembly::Catalog;

#[test]
fn catalog_promotes_discovered_formulas_and_compositions_live() {
    let mut catalog = Catalog::new();
    let promoted = catalog
        .promote_discovered_formulas(&[(
            "spectral_gap_test",
            "formula spectral_gap_test<u>(x: u[,]) -> u = max(eigvalsh(x)) - min(eigvalsh(x))",
            "spectral_gap",
        )])
        .expect("promote discovered formula");
    assert_eq!(promoted, vec!["math.discovered.spectral_gap_test".to_string()]);
    // Re-promoting identically is idempotent.
    let again = catalog
        .promote_discovered_formulas(&[(
            "spectral_gap_test",
            "formula spectral_gap_test<u>(x: u[,]) -> u = max(eigvalsh(x)) - min(eigvalsh(x))",
            "spectral_gap",
        )])
        .expect("idempotent promote");
    assert!(again.is_empty());

    let res = catalog.invoke(
        "math.discovered.spectral_gap_test",
        &BTreeMap::from([(
            "tensor".to_string(),
            TypedValue {
                schema: atlas_assembly::SCHEMA_VALUE_JSON.into(),
                value: json!({
                    "schema": atlas_assembly::SCHEMA_VALUE_JSON,
                    "subject": "synth:2x2",
                    "matrix": [[3.0, 0.0], [0.0, 1.0]]
                }),
            },
        )]),
    );
    assert_eq!(res.status, atlas_assembly::ResultStatus::Ready, "{:?}", res.issues);
    let val = res.output.expect("formula output").value["value"].as_f64().unwrap();
    assert!((val - 2.0).abs() < 1e-9, "expected 2.0, got {val}");

    catalog.register(Arithmetic);
    let def = atlas_assembly::CompositionDefinition {
        schema: atlas_assembly::SCHEMA_COMPONENT_DEFINITION.into(),
        id: "math.promoted_add_scale".into(),
        version: "1".into(),
        inputs: vec![
            atlas_assembly::Port {
                name: "x".into(),
                schema: "atlas.value.scalar/1".into(),
                description: "x".into(),
                required: true,
            },
            atlas_assembly::Port {
                name: "y".into(),
                schema: "atlas.value.scalar/1".into(),
                description: "y".into(),
                required: true,
            },
            atlas_assembly::Port {
                name: "k".into(),
                schema: "atlas.value.scalar/1".into(),
                description: "k".into(),
                required: true,
            },
        ],
        steps: vec![
            atlas_assembly::CompositionStep {
                id: "s0".into(),
                operation: "arithmetic.add".into(),
                inputs: BTreeMap::from([
                    (
                        "a".into(),
                        atlas_assembly::InputValue::Named {
                            name: "x".into(),
                            schema: "atlas.value.scalar/1".into(),
                        },
                    ),
                    (
                        "b".into(),
                        atlas_assembly::InputValue::Named {
                            name: "y".into(),
                            schema: "atlas.value.scalar/1".into(),
                        },
                    ),
                ]),
            },
            atlas_assembly::CompositionStep {
                id: "s1".into(),
                operation: "arithmetic.scale".into(),
                inputs: BTreeMap::from([
                    (
                        "value".into(),
                        atlas_assembly::InputValue::Step {
                            step: "s0".into(),
                            pointer: String::new(),
                            schema: "atlas.value.scalar/1".into(),
                        },
                    ),
                    (
                        "factor".into(),
                        atlas_assembly::InputValue::Named {
                            name: "k".into(),
                            schema: "atlas.value.scalar/1".into(),
                        },
                    ),
                ]),
            },
        ],
        outputs: vec!["s1".into()],
        locked_operations: BTreeMap::new(),
        typed_output: Some(atlas_assembly::TypedOutput {
            step: "s1".into(),
            schema: "atlas.value.scalar/1".into(),
        }),
    };
    assert_eq!(catalog.promote_composition(def.clone()).unwrap(), true);
    assert_eq!(catalog.promote_composition(def).unwrap(), false);
    let comp_res = catalog.invoke(
        "math.promoted_add_scale",
        &BTreeMap::from([
            ("x".into(), scalar(2.0)),
            ("y".into(), scalar(3.0)),
            ("k".into(), scalar(4.0)),
        ]),
    );
    assert_eq!(comp_res.status, atlas_assembly::ResultStatus::Ready, "{:?}", comp_res.issues);
    assert_eq!(comp_res.output.unwrap().value, json!(20.0));
}

