//! K27 接入测试：闭式参照全部手算（Koksma–Hlawka、Sobol 型星偏差、MC 率），独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::qmc::*;

#[test]
fn discrepancy_laws_match_hand_values() {
    // n=100, d=2 ⇒ (ln 100)^2 / 100 = 0.2120...
    let expected = (2.0f64 * (100.0f64).ln().ln()).exp() / 100.0;
    assert!((sobol_star_discrepancy(100, 2).unwrap() - expected).abs() < 1e-15);
    assert_eq!(koksma_hlawka_bound(2.0, 0.1).unwrap(), 0.2);
    assert_eq!(mc_rate(100).unwrap(), 0.1);
}

#[test]
fn evaluate_paths_are_honest() {
    let reading = evaluate_qmc(
        &serde_json::from_value(json!({"n": 100, "d": 2, "variation": 2.0})).unwrap(),
    )
    .unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert!((reading.koksma_hlawka_bound.unwrap() - 0.4240).abs() < 1e-3);
    assert_eq!(reading.mc_rate, 0.1);

    match evaluate_qmc(&serde_json::from_value(json!({"n": 1, "d": 2})).unwrap()) {
        Err(QmcError::Undetermined(reason)) => assert!(reason.contains("n_invalid"), "{reason}"),
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn formula_rows_agree_with_the_rust_evaluator() {
    let lib = library();
    let scalar = |name: &str, args: &[Value]| -> f64 {
        match lib.eval(name, args).unwrap().unwrap() {
            Value::Scalar(value) => value,
            other => panic!("{name} 应返回标量，得到 {other:?}"),
        }
    };
    assert_eq!(
        scalar("qmc_koksma_hlawka", &[Value::Scalar(2.0), Value::Scalar(0.1)]),
        0.2
    );
    assert_eq!(scalar("qmc_mc_rate", &[Value::Scalar(100.0)]), 0.1);
    let sob = scalar("qmc_sobol_discrepancy", &[Value::Scalar(100.0), Value::Scalar(2.0)]);
    assert!((sob - (2.0f64 * (100.0f64).ln().ln()).exp() / 100.0).abs() < 1e-15);
    assert_eq!(
        scalar("qmc_rate_ratio", &[Value::Scalar(0.2), Value::Scalar(0.1)]),
        2.0
    );
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_qmc(
        &serde_json::from_value(json!({"n": 100, "d": 2, "variation": 2.0})).unwrap(),
    )
    .unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(
        bindings["star_discrepancy"].as_str(),
        Some("qmc_sobol_discrepancy")
    );
    assert_eq!(
        bindings["koksma_hlawka_bound"].as_str(),
        Some("qmc_koksma_hlawka")
    );
    assert_eq!(bindings["mc_rate"].as_str(), Some("qmc_mc_rate"));
    assert_eq!(bindings["rate_ratio"].as_str(), Some("qmc_rate_ratio"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    for name in [
        "qmc_sobol_discrepancy",
        "qmc_koksma_hlawka",
        "qmc_mc_rate",
        "qmc_rate_ratio",
    ] {
        assert!(lib.get(name).is_some(), "绑定的公式 {name} 必须可解析");
    }
    let scalar = |name: &str, args: &[Value]| -> f64 {
        match lib.eval(name, args).unwrap().unwrap() {
            Value::Scalar(value) => value,
            other => panic!("{name} 应返回标量，得到 {other:?}"),
        }
    };
    assert_eq!(
        reading.star_discrepancy,
        scalar(
            "qmc_sobol_discrepancy",
            &[Value::Scalar(100.0), Value::Scalar(2.0)]
        ),
        "生产值必须来自公式求值器"
    );
    assert_eq!(reading.mc_rate, scalar("qmc_mc_rate", &[Value::Scalar(100.0)]));
    assert_eq!(
        reading.koksma_hlawka_bound,
        Some(scalar(
            "qmc_koksma_hlawka",
            &[Value::Scalar(2.0), Value::Scalar(reading.star_discrepancy)]
        )),
        "生产值必须来自公式求值器"
    );
    assert_eq!(
        reading.rate_ratio,
        scalar(
            "qmc_rate_ratio",
            &[
                Value::Scalar(reading.star_discrepancy),
                Value::Scalar(reading.mc_rate)
            ]
        ),
        "生产值必须来自公式求值器"
    );
}

#[test]
fn qmc_matches_independent_oracle_across_facts() {
    // 手算常数：(ln n)^d / n（独立算出的十进制常量，不取自被测实现）。
    for (n, d, expect) in [
        (100u32, 1u32, 0.04605170185988092f64),
        (100, 2, 0.21207592441913595),
        (4, 1, 0.34657359027997264),
        (16, 2, 0.48045301391820133),
        (1000, 3, 0.32961793195154315),
    ] {
        let got = sobol_star_discrepancy(n, d).unwrap();
        assert!(
            (got - expect).abs() <= 1e-12 * expect.max(1.0),
            "n={n} d={d}: expected {expect}, got {got}"
        );
    }
    // 手算 1/√n。
    for (n, expect) in [(1u32, 1.0f64), (4, 0.5), (100, 0.1), (10000, 0.01)] {
        assert_eq!(mc_rate(n).unwrap(), expect);
    }
    // 手算 V(f)·D*。
    for (v, d, expect) in [
        (2.0f64, 0.1f64, 0.2f64),
        (1.5, 0.4, 0.6),
        (0.0, 0.5, 0.0),
        (3.0, 0.25, 0.75),
    ] {
        let got = koksma_hlawka_bound(v, d).unwrap();
        assert!(
            (got - expect).abs() <= 1e-12 * expect.max(1.0),
            "V={v} D*={d}: expected {expect}, got {got}"
        );
    }
    // 请求路径：显式 D* 时 rate_ratio = D*/(1/√n) 的手算值。
    let reading = evaluate_qmc(
        &serde_json::from_value(
            json!({"n": 100, "d": 2, "variation": 2.0, "star_discrepancy": 0.2}),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(reading.star_discrepancy, 0.2);
    assert_eq!(reading.mc_rate, 0.1);
    assert_eq!(reading.koksma_hlawka_bound, Some(0.4));
    assert_eq!(reading.rate_ratio, 2.0);
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    // n < 2 / d = 0：Sobol 型估计的定义域外。
    let err = sobol_star_discrepancy(1, 2).unwrap_err();
    assert!(matches!(err, QmcError::Undetermined(_)), "{err:?}");
    assert!(err.reason().contains("n_invalid"), "{err:?}");
    let err = sobol_star_discrepancy(100, 0).unwrap_err();
    assert!(err.reason().contains("d_zero"), "{err:?}");
    let err = mc_rate(0).unwrap_err();
    assert!(err.reason().contains("n_zero"), "{err:?}");
    // 负变差 / 负星偏差。
    assert!(matches!(
        koksma_hlawka_bound(-1.0, 0.1),
        Err(QmcError::Undetermined(_))
    ));
    assert!(matches!(
        koksma_hlawka_bound(1.0, -0.1),
        Err(QmcError::Undetermined(_))
    ));
    // 非有限输入不得被兜底成数。
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            koksma_hlawka_bound(bad, 0.1),
            Err(QmcError::Undetermined(_))
        ));
        assert!(matches!(
            koksma_hlawka_bound(1.0, bad),
            Err(QmcError::Undetermined(_))
        ));
    }
    // 请求路径：n = 0 即使给了显式 D*，MC 对照仍无定义。
    let err = evaluate_qmc(
        &serde_json::from_value(json!({"n": 0, "d": 2, "star_discrepancy": 0.2})).unwrap(),
    )
    .unwrap_err();
    assert!(matches!(err, QmcError::Undetermined(_)), "{err:?}");
    // 显式 D* 为负 ⇒ 如实拒绝，不取绝对值。
    let err = evaluate_qmc(
        &serde_json::from_value(json!({"n": 100, "d": 2, "star_discrepancy": -0.2})).unwrap(),
    )
    .unwrap_err();
    assert!(err.reason().contains("discrepancy_invalid"), "{err:?}");
}
