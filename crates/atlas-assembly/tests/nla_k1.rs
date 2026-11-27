//! K1 接入集成测试：`compute.instantiate_bound` 走 Catalog → adapter → atlas-compute。
//!
//! 断言的是**闭式手算值**与三态语义（ready / missing / undetermined / needs_backend），
//! 不复用被测内核。本测试不读任何 payload、不加载模型。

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
        "problem_class": "linear_system",
        "method_id": "lu_gepp",
        "structure_decl": {"symmetric": true, "spd": true, "diag_dominant": true},
        "n": 8,
        "m": 8,
        "dtype": "f64",
        "kappa": 10.0,
        "rho": 1.0
    })
}

fn invoke(body: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "compute.instantiate_bound",
        &BTreeMap::from([(
            "request".into(),
            direct(atlas_compute::SCHEMA_NLA_CERTIFICATE_REQUEST, body),
        )]),
    )
}

#[test]
fn instantiate_bound_matches_hand_computed_closed_form() {
    let result = invoke(request_body());
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_compute::SCHEMA_NLA_STABILITY_CERTIFICATE);
    assert_eq!(output.value["status"], "ready", "{output:#?}");
    assert_eq!(output.value["method_id"], "lu_gepp");
    // η = γ_{3n}·n²·ρ = γ₂₄·64；u = 2^-53。
    let u = 2.0f64.powi(-53);
    let ku = 24.0 * u;
    let expected_eta = (ku / (1.0 - ku)) * 64.0;
    let eta = output.value["eta_bound"].as_f64().unwrap();
    assert!((eta - expected_eta).abs() < 1e-18, "{eta} vs {expected_eta}");
    // forward = κη/(1−κη)。
    let ke = 10.0 * expected_eta;
    let expected_forward = ke / (1.0 - ke);
    let forward = output.value["forward_bound"].as_f64().unwrap();
    assert!((forward - expected_forward).abs() < 1e-15, "{forward} vs {expected_forward}");
    // flops = 2n³/3 = 2·512/3。
    let flops = output.value["flops_estimate"].as_f64().unwrap();
    assert!((flops - 2.0 / 3.0 * 512.0).abs() < 1e-12, "{flops}");
    assert_eq!(output.value["conditions"]["gamma_defined"], true);
    assert_eq!(output.value["provenance"]["table_row"], "lu_gepp");
    assert!(output.value["provenance"]["doi"].as_str().unwrap().contains("10.1137"));
}

#[test]
fn missing_kappa_downgrades_but_keeps_partial_results() {
    let mut body = request_body();
    body["kappa"] = Value::Null;
    let result = invoke(body);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "missing", "{output:#?}");
    assert!(output.value["reason"].as_str().unwrap().contains("kappa"));
    assert!(output.value["eta_bound"].is_number(), "η 不依赖 κ，必须保留");
    assert!(output.value["forward_bound"].is_null());
}

#[test]
fn missing_rho_is_not_substituted_by_one() {
    let mut body = request_body();
    body["rho"] = Value::Null;
    let result = invoke(body);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "missing", "{output:#?}");
    assert!(output.value["eta_bound"].is_null(), "ρ 缺失时不得用 1 顶替");
    assert!(output.value["flops_estimate"].is_number());
}

#[test]
fn vacuous_forward_bound_is_undetermined() {
    let mut body = request_body();
    body["kappa"] = json!(1e18);
    let result = invoke(body);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "undetermined", "{output:#?}");
    assert!(output.value["reason"].as_str().unwrap().contains("forward_bound_vacuous"));
    assert_eq!(output.value["conditions"]["kappa_eta_below_one"], false);
}

#[test]
fn unknown_method_row_is_needs_input() {
    let mut body = request_body();
    body["method_id"] = json!("qr_algorithm");
    let result = invoke(body);
    assert_eq!(result.status, ResultStatus::NeedsInput, "{result:#?}");
    assert_eq!(result.issues[0].code, "nla_input_missing");
}

#[test]
fn unknown_dtype_is_needs_input() {
    let mut body = request_body();
    body["dtype"] = json!("int8");
    let result = invoke(body);
    assert_eq!(result.status, ResultStatus::NeedsInput, "{result:#?}");
    assert_eq!(result.issues[0].code, "nla_input_missing");
}

#[test]
fn declared_real_weights_target_is_needs_component() {
    let mut body = request_body();
    body["rho"] = Value::Null;
    body["target"] = json!("real_weights");
    let result = invoke(body);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "needs_backend", "{output:#?}");
    assert!(output.value["reason"].as_str().unwrap().contains("rho_unmeasured"));
}

#[test]
fn gamma_undefined_is_undetermined() {
    // f16：u = 2^-11；lu_gepp 的 γ_{3n} 在 n ≥ 683 时无定义。
    let mut body = request_body();
    body["dtype"] = json!("f16");
    body["n"] = json!(1024);
    body["m"] = json!(1024);
    let result = invoke(body);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.value["status"], "undetermined", "{output:#?}");
    assert!(output.value["reason"].as_str().unwrap().contains("gamma_undefined"));
    assert_eq!(output.value["conditions"]["gamma_defined"], false);
}

#[test]
fn every_method_row_is_reachable_through_the_operation() {
    for method in [
        "lu_gepp",
        "lu_gepp_row_diag_dominant",
        "cholesky",
        "householder_qr_ls",
        "normal_equations_ls",
    ] {
        let mut body = request_body();
        body["method_id"] = json!(method);
        body["problem_class"] = if method == "cholesky" {
            json!("spd_factorization")
        } else if method.contains("ls") {
            json!("least_squares")
        } else {
            json!("linear_system")
        };
        let result = invoke(body);
        assert_eq!(result.status, ResultStatus::Ready, "{method}: {result:#?}");
        let output = result.output.unwrap();
        assert_eq!(output.value["status"], "ready", "{method}: {output:#?}");
        assert!(output.value["eta_bound"].as_f64().unwrap() > 0.0, "{method}");
        assert!(output.value["flops_estimate"].as_f64().unwrap() > 0.0, "{method}");
    }
}
