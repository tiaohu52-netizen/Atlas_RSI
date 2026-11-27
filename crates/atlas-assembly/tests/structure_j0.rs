use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use atlas_structure::{SCHEMA_CANONICAL_REQUEST, SCHEMA_CANONICAL_RESULT, SCHEMA_MODEL_GRAPH};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue {
        schema: schema.into(),
        value,
    }
}

#[test]
fn canonical_compare_is_discoverable_and_preserves_uncertainty() {
    let graph = |ids: [&str; 3], inputs: [&str; 2]| {
        json!({
            "schema": SCHEMA_MODEL_GRAPH,
            "model_digest": "provenance-is-not-structure",
            "nodes": [
            {"id": ids[0], "kind": "constant", "inputs": [], "origin": "source-a"},
            {"id": ids[1], "kind": "parameter", "inputs": [], "origin": "source-b"},
                {"id": ids[2], "kind": "element_wise", "inputs": inputs, "attrs": {"op": "combine"}}
            ]
        })
    };
    let invoke = |left, right, budget| {
        let request = json!({
            "schema": SCHEMA_CANONICAL_REQUEST,
            "left": left,
            "right": right,
            "filtered_fields": [],
            "budget": budget
        });
        let inputs = BTreeMap::from([(
            "request".into(),
            direct(SCHEMA_CANONICAL_REQUEST, request),
        )]);
        Catalog::discover().invoke("structure.canonical.compare", &inputs)
    };

    let first = graph(["a", "b", "c"], ["a", "b"]);
    let renamed = graph(["x", "y", "z"], ["x", "y"]);
    let identical = invoke(first.clone(), renamed, 10_000);
    assert_eq!(identical.status, ResultStatus::Ready, "{identical:#?}");
    let identical = identical.output.unwrap();
    assert_eq!(identical.schema, SCHEMA_CANONICAL_RESULT);
    assert_eq!(identical.value["status"], "identical_canonical");

    let swapped = graph(["x", "y", "z"], ["y", "x"]);
    let unresolved = invoke(first.clone(), swapped, 10_000);
    assert_eq!(unresolved.status, ResultStatus::Ready, "{unresolved:#?}");
    assert_eq!(unresolved.output.unwrap().value["status"], "unresolved");

    let mut different = first.clone();
    different["nodes"].as_array_mut().unwrap().pop();
    let different = invoke(first.clone(), different, 10_000);
    assert_eq!(different.status, ResultStatus::Ready, "{different:#?}");
    assert_eq!(different.output.unwrap().value["status"], "different");

    let exhausted = invoke(first.clone(), first, 0);
    assert_eq!(exhausted.status, ResultStatus::Ready, "{exhausted:#?}");
    assert_eq!(exhausted.output.unwrap().value["status"], "unresolved");
}
