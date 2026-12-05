//! K43 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::streaming::*;

fn request(epsilon: f64, alg: Option<f64>, opt: Option<f64>, n: u32) -> StreamingRequest {
    let mut payload = json!({"n": n, "epsilon": epsilon});
    if let Some(a) = alg {
        payload["alg"] = json!(a);
    }
    if let Some(o) = opt {
        payload["opt"] = json!(o);
    }
    serde_json::from_value(payload).unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_streaming(&request(0.1, Some(3.0), Some(2.0), 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(
        bindings["heavy_hitter_space"].as_str(),
        Some("streaming_heavy_hitter_space")
    );
    assert_eq!(
        bindings["competitive_ratio"].as_str(),
        Some("streaming_competitive_ratio")
    );
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    for name in [
        "streaming_heavy_hitter_space",
        "streaming_competitive_ratio",
    ] {
        assert!(lib.get(name).is_some(), "绑定的公式 {name} 必须可解析");
    }
    let scalar = |name: &str, args: &[Value]| -> f64 {
        match lib.eval(name, args).unwrap().unwrap() {
            Value::Scalar(v) => v,
            other => panic!("{name} 应返回标量，得到 {other:?}"),
        }
    };
    assert_eq!(
        reading.heavy_hitter_space,
        scalar("streaming_heavy_hitter_space", &[Value::Scalar(0.1)]),
        "生产值必须来自公式求值器"
    );
    assert_eq!(
        reading.competitive_ratio,
        Some(scalar(
            "streaming_competitive_ratio",
            &[Value::Scalar(3.0), Value::Scalar(2.0)]
        )),
        "生产值必须来自公式求值器"
    );
}

#[test]
fn streaming_matches_independent_oracle() {
    // 空间下界：独立手算 1/ε。
    for epsilon in [0.5f64, 0.25, 0.1, 0.01] {
        let reading = evaluate_streaming(&request(epsilon, None, None, 1)).unwrap();
        assert_eq!(reading.heavy_hitter_space, 1.0 / epsilon, "ε={epsilon}");
        assert_eq!(reading.competitive_ratio, None, "缺 alg/opt 不报竞争比");
        assert_eq!(reading.status, "ready");
    }
    // 竞争比：独立手算 alg/opt。
    for (alg, opt) in [(3.0f64, 2.0f64), (1.0, 1.0), (7.5, 2.5)] {
        let reading = evaluate_streaming(&request(0.1, Some(alg), Some(opt), 1)).unwrap();
        assert_eq!(reading.competitive_ratio, Some(alg / opt), "alg={alg} opt={opt}");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    for eps in [0.0f64, -0.1, f64::NAN, f64::INFINITY] {
        let err = heavy_hitter_space(eps).unwrap_err();
        assert!(matches!(err, StreamingError::Undetermined(_)), "ε={eps} ⇒ {err:?}");
    }
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            competitive_ratio(bad, 2.0),
            Err(StreamingError::Undetermined(_))
        ));
        assert!(matches!(
            competitive_ratio(3.0, bad),
            Err(StreamingError::Undetermined(_))
        ));
    }
    assert!(matches!(
        competitive_ratio(3.0, 0.0),
        Err(StreamingError::Undetermined(_))
    ));
    let err = evaluate_streaming(&request(0.1, Some(3.0), Some(0.0), 1)).unwrap_err();
    assert!(matches!(err, StreamingError::Undetermined(_)), "{err:?}");
    let err = evaluate_streaming(&request(0.1, None, None, 0)).unwrap_err();
    assert!(matches!(err, StreamingError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
}
