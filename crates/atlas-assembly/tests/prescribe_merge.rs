use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue { TypedValue { schema: schema.into(), value } }

#[test]
fn merge_analysis_routes_explicit_tensor_maps() {
    let request = json!({
        "base": {"w": {"shape": [2], "values": [1.0, 2.0]}},
        "tasks": [
            {"id": "a", "tensors": {"w": {"shape": [2], "values": [3.0, 0.0]}}},
            {"id": "b", "tensors": {"w": {"shape": [2], "values": [4.0, 2.0]}}}
        ],
        "weights": [0.5, 0.5], "ties_density": 1.0,
        "dare_drop_probability": 0.0, "seed": 7
    });
    let inputs = BTreeMap::from([("request".into(), direct(atlas_prescribe::schema::SCHEMA_MERGE_ANALYSIS_REQUEST, request))]);
    let result = Catalog::discover().invoke("merge.analyze", &inputs);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_prescribe::schema::SCHEMA_MERGE_ANALYSIS_RESULT);
    assert_eq!(output.value["task_vectors"][0]["tensors"]["w"]["values"], json!([2.0, -2.0]));
    assert_eq!(output.value["weighted_soup"]["tensors"]["w"]["values"], json!([2.5, -1.0]));
}
