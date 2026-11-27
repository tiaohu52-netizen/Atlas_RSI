use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue {
        schema: schema.into(),
        value,
    }
}

fn request_body() -> Value {
    json!({
        "op": {"kind": "matmul", "m": 2, "k": 3, "n": 4},
        "dtype": "f32",
        "hardware": {
            "schema": "atlas.hardware_params/1",
            "p_peak": 1.0e12,
            "b_fast": 1.0e11,
            "s_fast": 16777216,
            "p_io": 4
        },
        "graph": [{"from": "a", "to": "b"}],
        "fusion_group": ["a", "b"],
        "tensor_elements": {"a": 100, "b": 100},
        "checkpoint": {"layers": 12.0, "per_layer_bytes": 100.0, "per_ckpt_bytes": 1.0},
        "io": {"n": 8, "s": 16, "block": 2}
    })
}

fn inputs() -> BTreeMap<String, TypedValue> {
    BTreeMap::from([(
        "request".into(),
        direct(atlas_cost::SCHEMA_COST_REQUEST, request_body()),
    )])
}

#[test]
fn op_cost_matches_closed_form() {
    let result = Catalog::discover().invoke("cost.op", &inputs());
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_cost::SCHEMA_OP_COST);
    assert_eq!(output.value["flops"], 48);
    assert_eq!(output.value["bytes"], 104);
    assert_eq!(output.value["roofline_class"], "memory_bound");
    // AI = 48/104
    let ai = output.value["arithmetic_intensity"].as_f64().unwrap();
    assert!((ai - 48.0 / 104.0).abs() < 1e-12);
}

#[test]
fn io_bound_matches_hk_closed_form() {
    let result = Catalog::discover().invoke("cost.io", &inputs());
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_cost::SCHEMA_IO_BOUND);
    // Q_min = 8³/√16 = 128
    assert_eq!(output.value["q_min"], 128.0);
    // 分块 b=2：Q = 2·64 + 2·512/2 = 640
    assert_eq!(output.value["q_upper"], 640.0);
    assert_eq!(output.value["model"], "matmul_classical");
}

#[test]
fn fusion_legal_when_acyclic() {
    let result = Catalog::discover().invoke("cost.fusion", &inputs());
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_cost::SCHEMA_FUSION_CERTIFICATE);
    assert_eq!(output.value["verdict"], "legal");
    assert_eq!(output.value["failed_conditions"], json!([]));
}

#[test]
fn fusion_illegal_when_cyclic() {
    let mut body = request_body();
    body["graph"] = json!([{"from": "a", "to": "b"}, {"from": "b", "to": "a"}]);
    let inputs = BTreeMap::from([(
        "request".into(),
        direct(atlas_cost::SCHEMA_COST_REQUEST, body),
    )]);
    let result = Catalog::discover().invoke("cost.fusion", &inputs);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["verdict"], "illegal");
}

#[test]
fn checkpoint_matches_closed_form() {
    let result = Catalog::discover().invoke("cost.checkpoint", &inputs());
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_cost::SCHEMA_CHECKPOINT_PLAN);
    let expect = 1200.0f64.sqrt();
    assert!((output.value["k_star"].as_f64().unwrap() - expect).abs() < 1e-12);
}

#[test]
fn unknown_dtype_is_needs_input() {
    let mut body = request_body();
    body["dtype"] = json!("int8");
    let inputs = BTreeMap::from([(
        "request".into(),
        direct(atlas_cost::SCHEMA_COST_REQUEST, body),
    )]);
    let result = Catalog::discover().invoke("cost.op", &inputs);
    assert_eq!(result.status, ResultStatus::NeedsInput, "{result:#?}");
}

#[test]
fn unknown_cost_operation_is_error() {
    let result = Catalog::discover().invoke("cost.nope", &BTreeMap::new());
    assert_eq!(result.status, ResultStatus::Error, "{result:#?}");
}
