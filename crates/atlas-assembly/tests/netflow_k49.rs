//! K49 接入集成测试：`compute.network_flow_duality` 走 Catalog → adapter → atlas-netflow。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "compute.network_flow_duality",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_netflow::SCHEMA_NETFLOW_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "maxflow": 5.0, "mincut": 5.0}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_netflow::SCHEMA_NETFLOW);
    assert_eq!(output.value["duality_gap"], 0.0);}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "maxflow": 5.0, "mincut": 5.0}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
