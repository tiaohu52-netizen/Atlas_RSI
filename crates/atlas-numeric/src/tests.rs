//! crate 级集成测试：端口往返、三态语义与零 payload 纪律。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::numeric::{associativity_bound, condition_number_from_sums, evaluate_numeric, gamma, sequential_depth, summation_abs_bound, unit_roundoff, Condition, ConditionState, NumericRequest, NumericScheme, TopologyDeclaration, TopologyKind};
use crate::{NumericError, ESTIMATOR_NUMERIC_REDUCTION, SCHEMA_NUMERIC_BOUND};

fn scheme(p: u32) -> NumericScheme {
    NumericScheme {
        schema: crate::SCHEMA_NUMERIC_SCHEME.into(),
        significand_bits: p,
        rounding: "nearest_even".into(),
        fma_contraction: "off".into(),
        overflow_observed: None,
        underflow_ftz: None,
    }
}

fn request() -> NumericRequest {
    NumericRequest {
        scheme: scheme(24),
        topology: TopologyDeclaration {
            n: 64,
            kind: TopologyKind::Pairwise,
            leaf_order_digest: Some("ascending".into()),
        },
        sum_abs: 640.0,
        abs_sum: Some(600.0),
        second_topology: None,
        measured_abs_error: None,
        conditions: vec![
            Condition {
                id: "C1".into(),
                state: ConditionState::Holds,
            },
            Condition {
                id: "C2".into(),
                state: ConditionState::Holds,
            },
            Condition {
                id: "C3".into(),
                state: ConditionState::Unknown,
            },
            Condition {
                id: "C4".into(),
                state: ConditionState::Holds,
            },
            Condition {
                id: "C5".into(),
                state: ConditionState::Holds,
            },
        ],
    }
}

#[test]
fn bound_json_round_trip() {
    let bound = evaluate_numeric(&request()).expect("ready");
    let text = serde_json::to_string(&bound).expect("serialize");
    let back: crate::numeric::NumericBound = serde_json::from_str(&text).expect("deserialize");
    assert_eq!(back, bound);
    assert_eq!(back.schema, SCHEMA_NUMERIC_BOUND);
}

#[test]
fn estimator_name_is_registered() {
    assert_eq!(ESTIMATOR_NUMERIC_REDUCTION, "numeric_reduction");
}

#[test]
fn missing_significand_bits_is_missing_not_defaulted() {
    let bound = evaluate_numeric(&NumericRequest {
        scheme: NumericScheme {
            significand_bits: 0,
            ..scheme(24)
        },
        ..request()
    });
    match bound {
        Err(NumericError::Missing(reason)) => {
            assert!(reason.contains("significand_bits_absent"), "{reason}");
        }
        other => panic!("缺 p 必须产出 Missing，得到 {other:?}"),
    }
}

#[test]
fn certificate_verdict_is_carried_and_undetermined_on_unknown() {
    let bound = evaluate_numeric(&request()).expect("ready");
    assert_eq!(bound.certificate.verdict, "undetermined");
    assert_eq!(bound.certificate.reasons, vec!["C3".to_string()]);
    // 证书不成立不阻挡界：界照常产出
    assert!(bound.abs_bound.is_some());
}

#[test]
fn bad_bound_needs_second_topology() {
    let without = evaluate_numeric(&request()).expect("ready");
    assert!(without.bad_bound.is_none());

    let with = evaluate_numeric(&NumericRequest {
        second_topology: Some(TopologyDeclaration {
            n: 64,
            kind: TopologyKind::Serial,
            leaf_order_digest: None,
        }),
        ..request()
    })
    .expect("ready");
    assert!(with.bad_bound.is_some());
}

#[test]
fn provenance_does_not_claim_model_measurement() {
    let bound = evaluate_numeric(&request()).expect("ready");
    let text = serde_json::to_string(&bound.provenance).expect("serialize");
    assert!(!text.contains("model_measurement"));
    assert!(bound.provenance["estimator"] == "numeric_reduction");
    assert!(bound.provenance["inputs"] == "declared");
}

#[test]
fn zero_exact_sum_is_undetermined_not_default() {
    let bound = evaluate_numeric(&NumericRequest {
        abs_sum: Some(0.0),
        ..request()
    })
    .expect("ready");
    assert_eq!(bound.condition_number, None);
    assert!(bound.status == "undetermined");
    assert!(bound.reason.as_ref().unwrap().contains("zero_exact_sum"));
}

#[test]
fn json_fixture_is_accepted() {
    let value = json!({
        "scheme": {
            "schema": "atlas.numeric_scheme/1",
            "significand_bits": 53,
            "rounding": "nearest_even",
            "fma_contraction": "on",
            "overflow_observed": null,
            "underflow_ftz": null
        },
        "topology": {"n": 256, "kind": {"kind": "blocked", "block": 32}, "leaf_order_digest": null},
        "sum_abs": 2560.0,
        "abs_sum": 2500.0,
        "second_topology": {"n": 256, "kind": {"kind": "lane", "lanes": 8}, "leaf_order_digest": null},
        "measured_abs_error": 0.25,
        "conditions": [
            {"id": "C1", "state": "holds"},
            {"id": "C2", "state": "holds"},
            {"id": "C3", "state": "holds"},
            {"id": "C4", "state": "holds"},
            {"id": "C5", "state": "holds"}
        ]
    });
    let request: NumericRequest = serde_json::from_value(value).expect("deserialize");
    let bound = evaluate_numeric(&request).expect("ready");
    // blocked(256, 32) = 31 + (8 - 1) = 38
    assert_eq!(bound.topology.depth_k, 38);
    assert_eq!(bound.certificate.verdict, "certified");
    assert!(bound.bad_bound.is_some());
}

/// 串行拓扑请求：深度是公式量，便于逐条核对绑定。
fn serial_request() -> NumericRequest {
    NumericRequest {
        scheme: scheme(24),
        topology: TopologyDeclaration {
            n: 16,
            kind: TopologyKind::Serial,
            leaf_order_digest: None,
        },
        sum_abs: 100.0,
        abs_sum: Some(80.0),
        second_topology: Some(TopologyDeclaration {
            n: 16,
            kind: TopologyKind::Serial,
            leaf_order_digest: None,
        }),
        measured_abs_error: Some(0.5),
        conditions: Vec::new(),
    }
}

fn formula_scalar(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let bound = evaluate_numeric(&serial_request()).expect("ready");
    let bindings = &bound.provenance["formula_bindings"];
    assert_eq!(bindings["gamma_k"].as_str(), Some("numeric_gamma"));
    assert_eq!(bindings["abs_bound"].as_str(), Some("numeric_sum_abs_bound"));
    assert_eq!(bindings["condition_number"].as_str(), Some("numeric_sum_condition"));
    assert_eq!(bindings["bad_bound"].as_str(), Some("numeric_bad_bound"));
    assert_eq!(bindings["measured_ratio"].as_str(), Some("numeric_measured_ratio"));
    assert_eq!(bindings["topology.depth_k"].as_str(), Some("numeric_depth_serial"));
    assert_eq!(bound.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    for name in [
        "numeric_gamma",
        "numeric_depth_serial",
        "numeric_sum_abs_bound",
        "numeric_sum_condition",
        "numeric_bad_bound",
        "numeric_measured_ratio",
    ] {
        assert!(lib.get(name).is_some(), "绑定的公式 {name} 必须可解析");
    }
    let u = unit_roundoff(24);
    assert_eq!(bound.topology.depth_k, 15);
    assert_eq!(
        bound.gamma_k,
        Some(formula_scalar("numeric_gamma", &[Value::Scalar(15.0), Value::Scalar(u)])),
        "生产值必须来自公式求值器"
    );
    assert_eq!(
        bound.abs_bound,
        Some(formula_scalar(
            "numeric_sum_abs_bound",
            &[Value::Scalar(15.0), Value::Scalar(u), Value::Scalar(100.0)]
        )),
        "生产值必须来自公式求值器"
    );
    assert_eq!(
        bound.condition_number,
        Some(formula_scalar(
            "numeric_sum_condition",
            &[Value::Scalar(100.0), Value::Scalar(80.0)]
        )),
        "生产值必须来自公式求值器"
    );
    assert_eq!(
        bound.bad_bound,
        Some(formula_scalar(
            "numeric_bad_bound",
            &[
                Value::Scalar(15.0),
                Value::Scalar(15.0),
                Value::Scalar(u),
                Value::Scalar(1.25)
            ]
        )),
        "生产值必须来自公式求值器"
    );
    assert_eq!(
        bound.measured_ratio,
        Some(formula_scalar(
            "numeric_measured_ratio",
            &[Value::Scalar(0.5), Value::Scalar(bound.abs_bound.unwrap())]
        )),
        "生产值必须来自公式求值器"
    );
    // pairwise 拓扑的深度不是公式量：绑定里不得冒充。
    let pairwise = evaluate_numeric(&request()).expect("ready");
    assert_eq!(pairwise.topology.depth_k, 6);
    assert!(pairwise.provenance["formula_bindings"]["topology.depth_k"].is_null());
}

#[test]
fn numeric_matches_independent_oracle_across_facts() {
    // γ_k 的手算闭式 ku/(1−ku)，不取自被测实现。
    for (k, p) in [(2u64, 24u32), (15, 53), (2047, 11)] {
        let u = unit_roundoff(p);
        let ku = k as f64 * u;
        let expect = ku / (1.0 - ku);
        let got = gamma(k, u).unwrap();
        assert!((got - expect).abs() <= 1e-12 * expect.max(1.0), "k={k} p={p}");
    }
    // f32 的 γ_2 手算常数 ≈ 1.19209304e-7。
    assert!((gamma(2, unit_roundoff(24)).unwrap() - 1.19209304e-7).abs() < 1e-13);
    // 串行深度手算 n−1。
    for (n, expect) in [(1u64, 0u64), (5, 4), (16, 15), (4096, 4095)] {
        assert_eq!(sequential_depth(n).unwrap(), expect);
    }
    // 绝对界手算 γ_k·Σ|x|。
    let u = unit_roundoff(24);
    let ku = 15.0 * u;
    let expect_bound = (ku / (1.0 - ku)) * 100.0;
    let got = summation_abs_bound(15, u, 100.0).unwrap();
    assert!((got - expect_bound).abs() <= 1e-12 * expect_bound);
    // κ 手算 Σ|x|/|Σx|。
    assert_eq!(condition_number_from_sums(33554433.0, 1.0).unwrap(), 33554433.0);
    assert_eq!(condition_number_from_sums(100.0, 80.0).unwrap(), 1.25);
    // BAD 手算 (γ_ka+γ_kb)·κ；k=2、p=24、κ=2^25+1 ⇒ 略大于 8。
    let bad = associativity_bound(2, 2, u, 33554433.0).unwrap();
    assert!(bad > 8.0 && bad < 8.000002, "{bad}");
    // 实测比值手算 measured/bound。
    let bound = evaluate_numeric(&serial_request()).expect("ready");
    let expect_ratio = 0.5 / bound.abs_bound.unwrap();
    assert!((bound.measured_ratio.unwrap() - expect_ratio).abs() <= 1e-12 * expect_ratio);
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    // ku ≥ 1：界语言失效，不是「误差变大」。
    let err = gamma(4095, unit_roundoff(11)).unwrap_err();
    assert!(matches!(err, NumericError::Undetermined(_)), "{err:?}");
    assert!(err.reason().contains("ku_ge_1"), "{err:?}");
    // 空输入拓扑。
    assert!(matches!(
        sequential_depth(0),
        Err(NumericError::Undetermined(_))
    ));
    // 精确和为零 ⇒ 相对量无定义。
    let err = condition_number_from_sums(2.0, 0.0).unwrap_err();
    assert!(err.reason().contains("zero_exact_sum"), "{err:?}");
    // 非有限输入不得被兜底成数。
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            summation_abs_bound(15, unit_roundoff(24), bad),
            Err(NumericError::Undetermined(_))
        ));
        assert!(matches!(
            condition_number_from_sums(bad, 1.0),
            Err(NumericError::Undetermined(_))
        ));
        assert!(matches!(
            condition_number_from_sums(1.0, bad),
            Err(NumericError::Undetermined(_))
        ));
        assert!(matches!(
            associativity_bound(2, 2, unit_roundoff(24), bad),
            Err(NumericError::Undetermined(_))
        ));
    }
    // 两侧 ku 都必须 < 1。
    assert!(matches!(
        associativity_bound(4095, 12, unit_roundoff(11), 1.0),
        Err(NumericError::Undetermined(_))
    ));
    // 实测误差为 NaN ⇒ 顶层如实拒绝。
    let err = evaluate_numeric(&NumericRequest {
        measured_abs_error: Some(f64::NAN),
        ..serial_request()
    })
    .unwrap_err();
    assert!(matches!(err, NumericError::Undetermined(_)), "{err:?}");
    // 缺 p ⇒ missing，不用默认 dtype 顶替。
    let err = evaluate_numeric(&NumericRequest {
        scheme: NumericScheme {
            significand_bits: 0,
            ..scheme(24)
        },
        ..serial_request()
    })
    .unwrap_err();
    assert!(matches!(err, NumericError::Missing(_)), "{err:?}");
}
