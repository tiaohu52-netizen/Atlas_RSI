use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue { TypedValue { schema: schema.into(), value } }

#[test]
fn activation_compare_routes_explicit_aligned_matrices() {
    let input = json!({
        "schema": atlas_prescribe::activation::SCHEMA_ACTIVATION_COMPARISON_INPUT,
        "left": [[1.0,0.0],[0.0,1.0],[-1.0,-1.0]],
        "right": [[3.0,0.0],[0.0,3.0],[-3.0,-3.0]],
        "row_alignment": {"declaration":"same_sample_ids_same_order","left_sample_ids":["a","b","c"],"right_sample_ids":["a","b","c"]},
        "provenance": "caller_supplied_explicit_matrices"
    });
    let inputs = BTreeMap::from([("input".into(), direct(atlas_prescribe::activation::SCHEMA_ACTIVATION_COMPARISON_INPUT, input))]);
    let result = Catalog::discover().invoke("representation.compare", &inputs);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_prescribe::activation::SCHEMA_ACTIVATION_COMPARISON);
    assert_eq!(output.value["linear_cka"]["similarity"], 1.0);
    assert_eq!(output.value["provenance_declaration"], "仅计算调用方提供的矩阵；本结果不声明真实模型行为已采集");
}
