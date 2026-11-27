//! K71 接入集成测试：`attention.{alibi_decay,rope_extrapolation,length_shift}`
//! 走 Catalog → adapter → atlas-extrap。
//!
//! 断言的是 K71 §7.1 的实测对照值与三态语义，不复用被测内核。
//! 本测试不读任何 payload、不加载模型、不执行前向。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue {
        schema: schema.into(),
        value,
    }
}

fn invoke(operation: &str, value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        operation,
        &BTreeMap::from([(
            "declaration".into(),
            direct(atlas_extrap::SCHEMA_LENGTH_EXTRAPOLATION, value),
        )]),
    )
}

fn alibi_body() -> Value {
    json!({
        "method": "alibi",
        "n_heads": 8,
        "l_train": 4096,
        "l_test": 100000,
        "eps_sat": 1e-3,
        "window": 16
    })
}

#[test]
fn alibi_decay_matches_hand_values() {
    let result = invoke("attention.alibi_decay", alibi_body());
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_extrap::SCHEMA_ALIBI_DECAY);
    assert_eq!(output.value["status"], "ready", "{output:#?}");
    // 斜率梯 m_h = 2^{−h}（n_heads=8）。
    for (h, slope) in output.value["slopes"].as_array().unwrap().iter().enumerate() {
        assert!((slope.as_f64().unwrap() - 2.0f64.powi(-(h as i32 + 1))).abs() < 1e-15);
    }
    // total_reach 接近渐近值 ln2·510 − 8（截断修正 < 1e-3）。
    let reach = output.value["total_reach"].as_f64().unwrap();
    assert!((reach - (2.0f64.ln() * 510.0 - 8.0)).abs() < 1e-3, "{reach}");
    // L_train=4096 ≥ 全部 L_sat ⇒ TV ≤ ε（推论 3.1）。
    for tv in output.value["tv_shift"].as_array().unwrap() {
        assert!(tv.as_f64().unwrap() <= 1e-3, "{tv}");
    }
}

#[test]
fn rope_pi_identity_and_ntk_geo_mean() {
    let result = invoke(
        "attention.rope_extrapolation",
        json!({
            "method": "pi", "rope_theta": 10000.0, "rope_dim": 64,
            "l_train": 4096, "l_test": 32768
        }),
    );
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_extrap::SCHEMA_ROPE_EXTRAPOLATION);
    assert_eq!(output.value["status"], "ready", "{output:#?}");
    assert!((output.value["geo_mean_stretch"].as_f64().unwrap() - 8.0).abs() < 1e-12);
    assert_eq!(output.value["geo_mean_closed_form"], 8.0);
    // PI 恒等式（定理 5）：d_scaled(Δ) = d_base(Δ/s)。
    let thetas = atlas_extrap::rope_thetas(10000.0, 64).unwrap();
    for point in output.value["discriminability_grid"].as_array().unwrap() {
        let delta = point["delta"].as_f64().unwrap();
        let expected = atlas_extrap::discriminability(&thetas, delta / 8.0);
        assert!(
            (point["d_scaled"].as_f64().unwrap() - expected).abs() < 1e-12,
            "Δ={delta}: {} vs {expected}",
            point["d_scaled"]
        );
    }

    let result = invoke(
        "attention.rope_extrapolation",
        json!({
            "method": "ntk", "rope_theta": 10000.0, "rope_dim": 64,
            "l_train": 4096, "l_test": 32768
        }),
    );
    let output = result.output.unwrap();
    // NTK 几何平均拉伸 = √s（与 d 无关）。
    assert!((output.value["geo_mean_stretch"].as_f64().unwrap() - 8.0f64.sqrt()).abs() < 1e-12);
    assert_eq!(output.value["geo_mean_closed_form"], 8.0f64.sqrt());
}

#[test]
fn length_shift_carries_null_reference_and_verdicts() {
    let result = invoke("attention.length_shift", alibi_body());
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_extrap::SCHEMA_ATTENTION_LENGTH_SHIFT);
    assert_eq!(output.value["status"], "ready", "{output:#?}");
    let null = &output.value["null_reference"];
    assert!((null["h_train"].as_f64().unwrap() - 4096.0f64.ln()).abs() < 1e-12);
    assert!((null["tv"].as_f64().unwrap() - 1.918080).abs() < 1e-12);
    for verdict in output.value["saturation_verdict"].as_array().unwrap() {
        assert_eq!(verdict["saturated"], true, "{verdict}");
    }
}

#[test]
fn honest_status_paths() {
    // d 奇 ⇒ undetermined。
    let result = invoke(
        "attention.rope_extrapolation",
        json!({"method": "ntk", "rope_theta": 10000.0, "rope_dim": 63, "l_train": 4096, "l_test": 8192}),
    );
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
    assert_eq!(result.issues[0].code, "attention_undetermined");

    // L_test < L_train ⇒ undetermined。
    let result = invoke(
        "attention.rope_extrapolation",
        json!({"method": "pi", "rope_theta": 10000.0, "rope_dim": 64, "l_train": 8192, "l_test": 4096}),
    );
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
    assert!(result.issues[0].message.contains("not_extrapolation"));

    // 缺 rope_theta ⇒ needs_input。
    let result = invoke(
        "attention.rope_extrapolation",
        json!({"method": "pi", "rope_dim": 64, "l_train": 4096, "l_test": 8192}),
    );
    assert_eq!(result.status, ResultStatus::NeedsInput, "{result:#?}");
    assert_eq!(result.issues[0].code, "attention_declaration_missing");

    // method 非 alibi 却问 ALiBi 衰减 ⇒ undetermined。
    let result = invoke(
        "attention.alibi_decay",
        json!({"method": "pi", "n_heads": 8, "l_train": 4096, "l_test": 8192, "eps_sat": 1e-3, "window": 16}),
    );
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
    assert!(result.issues[0].message.contains("method_not_alibi"));
}
