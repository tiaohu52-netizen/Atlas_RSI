use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue {
        schema: schema.into(),
        value,
    }
}

fn declaration_body() -> Value {
    json!({
        "schema": "atlas.arch_declaration/1",
        "rope_theta": 10000.0,
        "rope_dim": 64,
        "max_position_embeddings": 4096,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "hidden_size": 4096,
        "num_hidden_layers": 32,
        "bytes_per_element": 2,
        "saturation": {"n": 100, "delta": 0.05},
        "entropy": {"n": 100, "range": 0.0}
    })
}

fn inputs() -> BTreeMap<String, TypedValue> {
    BTreeMap::from([(
        "declaration".into(),
        direct(atlas_attention::SCHEMA_ARCH_DECLARATION, declaration_body()),
    )])
}

#[test]
fn rope_is_catalog_callable_and_matches_closed_form() {
    let result = Catalog::discover().invoke("attention.rope", &inputs());
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_attention::SCHEMA_ROPE_SPECTRUM);
    let waves = output.value["wavelengths"].as_array().unwrap();
    assert_eq!(waves.len(), 32);
    // λ_0 = 2π
    assert!((waves[0].as_f64().unwrap() - 2.0 * std::f64::consts::PI).abs() < 1e-12);
    // 相邻波长比 = 10000^{-2/64}
    let ratio = output.value["rho_lambda"].as_f64().unwrap();
    assert!((ratio - 10000.0f64.powf(-2.0 / 64.0)).abs() < 1e-15);
}

#[test]
fn resolution_reports_empty_alias_set() {
    let result = Catalog::discover().invoke("attention.resolution", &inputs());
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_attention::SCHEMA_POSITION_RESOLUTION);
    // 负结果：标准 RoPE 约定无精确混叠
    assert_eq!(output.value["exact_alias_set"], json!([]));
}

#[test]
fn saturation_matches_closed_form() {
    let result = Catalog::discover().invoke("attention.saturation", &inputs());
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_attention::SCHEMA_ATTENTION_SATURATION);
    let expect = ((99.0 * 0.95 / 0.05f64).ln());
    assert!((output.value["r_sat"].as_f64().unwrap() - expect).abs() < 1e-12);
    let expect_h = 100.0f64.ln();
    assert!((output.value["entropy_lower_bound"].as_f64().unwrap() - expect_h).abs() < 1e-12);
}

#[test]
fn gqa_matches_closed_form() {
    let result = Catalog::discover().invoke("attention.gqa", &inputs());
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_attention::SCHEMA_GQA_QUOTIENT);
    assert_eq!(output.value["group_size"], 4);
    // 2·8·128·2 = 4096
    assert_eq!(output.value["kv_cache_bytes"], 4096);
    assert_eq!(output.value["compression_ratio"], 4.0);
}

#[test]
fn inconsistent_grouping_is_undetermined() {
    let body = json!({
        "schema": "atlas.arch_declaration/1",
        "num_attention_heads": 30,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "bytes_per_element": 2
    });
    let inputs = BTreeMap::from([(
        "declaration".into(),
        direct(atlas_attention::SCHEMA_ARCH_DECLARATION, body),
    )]);
    let result = Catalog::discover().invoke("attention.gqa", &inputs);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "undetermined");
    assert_eq!(output.value["group_size"], Value::Null);
    // 已算出的 cache 字节保留
    assert!(output.value["kv_cache_bytes"].is_number());
}

#[test]
fn missing_rope_theta_is_needs_input() {
    let body = json!({"schema": "atlas.arch_declaration/1", "rope_dim": 64});
    let inputs = BTreeMap::from([(
        "declaration".into(),
        direct(atlas_attention::SCHEMA_ARCH_DECLARATION, body),
    )]);
    let result = Catalog::discover().invoke("attention.rope", &inputs);
    assert_eq!(result.status, ResultStatus::NeedsInput, "{result:#?}");
}

#[test]
fn linear_state_is_catalog_callable() {
    let body = json!({
        "schema": "atlas.arch_declaration/1",
        "linear": {
            "num_key_heads": 4,
            "num_value_heads": 4,
            "key_head_dim": 64,
            "value_head_dim": 64
        }
    });
    let inputs = BTreeMap::from([(
        "declaration".into(),
        direct(atlas_attention::SCHEMA_ARCH_DECLARATION, body),
    )]);
    let result = Catalog::discover().invoke("attention.linear_state", &inputs);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_attention::SCHEMA_LINEAR_ATTENTION_STATE);
    assert_eq!(output.value["rank_bound"], 64);
}

#[test]
fn unknown_attention_operation_is_error() {
    let result = Catalog::discover().invoke("attention.nope", &BTreeMap::new());
    assert_eq!(result.status, ResultStatus::Error, "{result:#?}");
}
