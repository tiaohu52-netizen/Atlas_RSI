//! K86 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::bayes::*;

fn request(samples: u32, alpha: f64, n: u32) -> BayesRequest {
    serde_json::from_value(json!({
        "n": n, "samples": samples, "alpha": alpha
    }))
    .unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_bayes(&request(100, 1.0, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["contraction_rate"].as_str(), Some("bayes_contraction"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("bayes_contraction").is_some(), "绑定的公式必须可解析");
    let formula_rate = match lib.eval("bayes_contraction", &[Value::Scalar(100.0), Value::Scalar(1.0)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("bayes_contraction 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.contraction_rate, formula_rate, "生产值必须来自公式求值器");
}

#[test]
fn contraction_matches_independent_oracle_across_points() {
    // 独立手算闭式：rate = n^{−α/(2α+1)}，用幂函数直接求值（不经过 exp/log，也不取自被测实现）。
    for (samples, alpha) in [(2u32, 0.5f64), (10, 1.0), (100, 1.0), (1000, 2.0), (1_000_000, 0.25)] {
        let reading = evaluate_bayes(&request(samples, alpha, 1)).unwrap();
        let oracle = (samples as f64).powf(-alpha / (2.0 * alpha + 1.0));
        assert!(
            (reading.contraction_rate - oracle).abs() <= 1e-12 * oracle.abs().max(1.0),
            "samples={samples}, alpha={alpha}: got {}, oracle {oracle}",
            reading.contraction_rate
        );
        assert_eq!(reading.status, "ready");
    }
    // 手算常数点：100^{−1/3} ≈ 0.21544346900318834；(10^6)^{−(0.25/1.5)} = 10^{−1} = 0.1。
    let reading = evaluate_bayes(&request(100, 1.0, 1)).unwrap();
    assert!((reading.contraction_rate - 0.21544346900318834).abs() < 1e-15);
    let reading = evaluate_bayes(&request(1_000_000, 0.25, 1)).unwrap();
    assert!((reading.contraction_rate - 0.1).abs() < 1e-15);
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    for bad_samples in [0u32, 1] {
        let err = evaluate_bayes(&request(bad_samples, 1.0, 1)).unwrap_err();
        assert!(matches!(err, BayesError::Undetermined(_)), "samples={bad_samples} 应 undetermined，得 {err:?}");
    }
    for bad_alpha in [0.0, -1.0] {
        let err = evaluate_bayes(&request(100, bad_alpha, 1)).unwrap_err();
        assert!(matches!(err, BayesError::Undetermined(_)), "alpha={bad_alpha} 应 undetermined，得 {err:?}");
    }
    let err = evaluate_bayes(&request(100, 1.0, 0)).unwrap_err();
    assert!(matches!(err, BayesError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
    // 非有限值无法经 JSON 抵达（serde_json 映成 null）；直接构造请求/调函数验有限性守卫。
    let inf = BayesRequest { n: 1, samples: 100, alpha: f64::INFINITY };
    assert!(matches!(evaluate_bayes(&inf), Err(BayesError::Undetermined(_))));
    assert!(matches!(contraction_rate(100, f64::NAN), Err(BayesError::Undetermined(_))));
}
