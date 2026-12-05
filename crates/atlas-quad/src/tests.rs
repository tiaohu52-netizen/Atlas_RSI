//! K26 接入测试：闭式参照全部手算（Gauss 精确度、谱精度界），独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::quad::*;

#[test]
fn quadrature_laws_match_hand_values() {
    assert_eq!(gauss_exactness_degree(3), 5);
    // C=1, ρ=2, n=3 ⇒ 2^(−6) = 1/64。
    assert!((spectral_error_bound(3, 2.0, 1.0).unwrap() - 1.0 / 64.0).abs() < 1e-15);
    match spectral_error_bound(3, 1.0, 1.0) {
        Err(QuadError::Undetermined(reason)) => {
            assert!(reason.contains("rho_not_analytic"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn evaluate_paths_are_honest() {
    let reading = evaluate_quad(&serde_json::from_value(json!({"n": 3, "rho": 2.0})).unwrap())
        .unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert_eq!(reading.exactness_degree, 5);
    assert!((reading.spectral_error_bound.unwrap() - 1.0 / 64.0).abs() < 1e-15);
    assert_eq!(reading.spectral_accuracy, Some(true));

    let reading = evaluate_quad(&serde_json::from_value(json!({"n": 0})).unwrap()).unwrap();
    assert_eq!(reading.status, "undetermined", "{reading:#?}");
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading =
        evaluate_quad(&serde_json::from_value(json!({"n": 3, "rho": 2.0})).unwrap()).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(
        bindings["spectral_error_bound"].as_str(),
        Some("quad_spectral_error_bound")
    );
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(
        lib.get("quad_spectral_error_bound").is_some(),
        "绑定的公式必须可解析"
    );
    let formula_bound = match lib
        .eval(
            "quad_spectral_error_bound",
            &[Value::Scalar(1.0), Value::Scalar(2.0), Value::Scalar(3.0)],
        )
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("quad_spectral_error_bound 应返回标量，得到 {other:?}"),
    };
    assert_eq!(
        reading.spectral_error_bound,
        Some(formula_bound),
        "生产值必须来自公式求值器"
    );
    // exactness_degree 是 u32 整数饱和记账，不是公式量（见 quad.rs 的诚实边界注释）。
    assert_eq!(reading.exactness_degree, 5);
}

#[test]
fn spectral_bound_matches_independent_oracle_across_facts() {
    // 手算 C·ρ^{−2n}（独立算出的十进制常量，不取自被测实现）。
    for (n, rho, c, expect) in [
        (3u32, 2.0f64, 1.0f64, 0.015625f64),
        (1, 2.0, 1.0, 0.25),
        (2, 3.0, 2.0, 0.024691358024691357),
        (4, 1.5, 1.0, 0.03901844231062338),
        (2, 2.0, 0.0, 0.0),
    ] {
        let got = spectral_error_bound(n, rho, c).unwrap();
        assert!(
            (got - expect).abs() <= 1e-12 * expect.abs().max(1.0),
            "n={n} rho={rho} C={c}: expected {expect}, got {got}"
        );
        let reading = evaluate_quad(
            &serde_json::from_value(json!({"n": n, "rho": rho, "constant": c})).unwrap(),
        )
        .unwrap();
        assert_eq!(reading.status, "ready", "{reading:#?}");
        let bound = reading.spectral_error_bound.unwrap();
        assert!((bound - expect).abs() <= 1e-12 * expect.abs().max(1.0));
        assert_eq!(reading.spectral_accuracy, Some(true));
        // 精确度是整数记账：手算 2n−1。
        assert_eq!(reading.exactness_degree, 2 * n - 1);
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    // n = 0 / ρ ≤ 1 / C < 0：定义域外。
    let err = spectral_error_bound(0, 2.0, 1.0).unwrap_err();
    assert!(matches!(err, QuadError::Undetermined(_)), "{err:?}");
    assert!(err.reason().contains("n_invalid"), "{err:?}");
    for rho in [1.0f64, 0.5, -2.0] {
        let err = spectral_error_bound(3, rho, 1.0).unwrap_err();
        assert!(err.reason().contains("rho_not_analytic"), "{err:?}");
    }
    let err = spectral_error_bound(3, 2.0, -1.0).unwrap_err();
    assert!(err.reason().contains("constant_invalid"), "{err:?}");
    // 非有限输入不得被兜底成数。
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            spectral_error_bound(3, bad, 1.0),
            Err(QuadError::Undetermined(_))
        ));
        assert!(matches!(
            spectral_error_bound(3, 2.0, bad),
            Err(QuadError::Undetermined(_))
        ));
    }
    // 请求路径：ρ ≤ 1 保留读数但内在 status 如实 undetermined，不伪造界。
    let reading =
        evaluate_quad(&serde_json::from_value(json!({"n": 3, "rho": 0.5})).unwrap()).unwrap();
    assert_eq!(reading.status, "undetermined", "{reading:#?}");
    assert_eq!(reading.spectral_error_bound, None);
    assert_eq!(reading.spectral_accuracy, Some(false));
    // n = 0 同样保留读数（整数饱和记账给 0），不顶层拒绝。
    let reading = evaluate_quad(&serde_json::from_value(json!({"n": 0})).unwrap()).unwrap();
    assert_eq!(reading.status, "undetermined", "{reading:#?}");
    assert_eq!(reading.exactness_degree, 0);
    assert_eq!(reading.spectral_error_bound, None);
}

/// 整数饱和记账是**显式不迁**：provenance 标 independent_reference，且库内登记行口径不同。
#[test]
fn exactness_degree_is_declared_not_formula_and_the_library_row_has_a_different_scope() {
    let reading =
        evaluate_quad(&serde_json::from_value(json!({"n": 3, "rho": 2.0})).unwrap()).unwrap();
    assert_eq!(reading.provenance["source"].as_str(), Some("declared_inputs"));
    let label = &reading.provenance["declared_not_formula"]["exactness_degree"];
    assert_eq!(label["kind"].as_str(), Some("independent_reference"), "{label:?}");
    assert_eq!(label["subkind"].as_str(), Some("integer_saturation"), "{label:?}");
    assert!(
        reading.provenance["formula_bindings"]
            .get("exactness_degree")
            .is_none(),
        "整数饱和记账不得出现在 formula_bindings 里"
    );

    // 口径差：库内登记行是 scalar `2n−1`，无法表达 u32 饱和与 n=0 的既有约定。
    let lib = library();
    let formula_at_zero = match lib
        .eval("quad_gauss_exactness", &[Value::Scalar(0.0)])
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("quad_gauss_exactness 应返回标量，得到 {other:?}"),
    };
    assert_eq!(formula_at_zero, -1.0, "公式在 n=0 给 −1");
    assert_eq!(gauss_exactness_degree(0), 0, "crate 在 n=0 给 0（既有约定）");

    // n = 2^31：scalar 2n−1 = 2^32−1，而 u32 饱和记账给 u32::MAX−1。
    let n = 1u32 << 31;
    let formula_at_saturation = match lib
        .eval("quad_gauss_exactness", &[Value::Scalar(n as f64)])
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("quad_gauss_exactness 应返回标量，得到 {other:?}"),
    };
    assert_eq!(formula_at_saturation, 4294967295.0, "公式给 2^32−1");
    assert_eq!(gauss_exactness_degree(n), u32::MAX - 1, "饱和记账给 u32::MAX−1");
    assert_eq!(gauss_exactness_degree(u32::MAX), u32::MAX - 1);
    assert_ne!(formula_at_saturation as u64, gauss_exactness_degree(n) as u64);
}
