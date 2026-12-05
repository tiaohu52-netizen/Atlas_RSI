use atlas_assembly::*;
use serde_json::json;
use std::collections::BTreeMap;

fn value(schema: &str, value: serde_json::Value) -> InputValue {
    inline(schema, value)
}

fn named(name: &str, schema: &str) -> InputValue {
    InputValue::Named {
        name: name.into(),
        schema: schema.into(),
    }
}

fn direct(schema: &str, value: serde_json::Value) -> TypedValue {
    TypedValue {
        schema: schema.into(),
        value,
    }
}

fn step(id: &str, operation: &str, inputs: BTreeMap<String, InputValue>) -> CompositionStep {
    CompositionStep {
        id: id.into(),
        operation: operation.into(),
        inputs,
    }
}

fn run(
    catalog: &Catalog,
    inputs: BTreeMap<String, InputValue>,
    steps: Vec<CompositionStep>,
    outputs: Vec<&str>,
) -> CompositionResult {
    compose(
        catalog,
        None,
        &Composition {
            schema: "atlas.assembly.composition/1".into(),
            id: "cross-component-derivation".into(),
            inputs,
            steps,
            outputs: outputs.into_iter().map(Into::into).collect(),
        },
    )
}

fn readout(id: &str, scalar: f64) -> serde_json::Value {
    json!({
        "key": id, "kind": "scalar", "unit": "count", "shape": [1], "values": [scalar],
        "caliber": {
            "estimator": "fixture", "rowset": "fixture", "n": 1,
            "aggregation": "mean", "scope": "not_applicable", "extra": {}
        }
    })
}

#[path = "all_components/catalog_families.rs"]
mod catalog_families;
#[path = "all_components/compare_semantics.rs"]
mod compare_semantics;
#[path = "all_components/inquiry_capability.rs"]
mod inquiry_capability;
#[path = "all_components/missing_semantics.rs"]
mod missing_semantics;
#[path = "all_components/registered_components.rs"]
mod registered_components;
#[path = "all_components/token_composition.rs"]
mod token_composition;
#[path = "all_components/uncertainty_provenance.rs"]
mod uncertainty_provenance;
#[path = "all_components/weights_components.rs"]
mod weights_components;
