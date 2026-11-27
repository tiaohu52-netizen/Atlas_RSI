use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue { TypedValue { schema: schema.into(), value } }

#[test]
fn scaling_fit_consumes_only_declared_empirical_observations() {
    let observations = [[1.0,1.0,5.0],[2.0,1.0,4.0],[4.0,1.0,3.0],[8.0,1.0,2.5]];
    let request = json!({
        "schema": atlas_capcurve::schema::SCHEMA_SCALING_INPUT,
        "model": "single_axis_power",
        "axes": ["parameters"],
        "observations": observations.iter().map(|p| json!({"scales":[p[0]],"value":p[2],"weight":1.0,"source":"fixture"})).collect::<Vec<_>>(),
        "target_scales": [16.0],
        "threshold": 10.0,
        "budget": null,
        "confidence_z": 1.96
    });
    let inputs = BTreeMap::from([("input".into(), direct(atlas_capcurve::schema::SCHEMA_SCALING_INPUT, request))]);
    let result = Catalog::discover().invoke("scaling.fit", &inputs);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_capcurve::schema::SCHEMA_SCALING_ESTIMATE);
    assert_eq!(output.value["empirical_only"], true);
    assert_eq!(output.value["prediction_status"], "extrapolated");
}
