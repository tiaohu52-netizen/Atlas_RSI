//! crate 级集成测试：端口往返、三态语义与零 payload 纪律。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::learning::{
    evaluate_bound, evaluate_gap, evaluate_grade, fano_lower_bound, kl_gaussian, le_cam_lower_bound,
    stability_beta, vc_bound, BoundFamily, BoundRequest,
};
use crate::{LearningError, SCHEMA_BOUND_GAP, SCHEMA_GENERALIZATION_BOUND};

fn request(family: BoundFamily) -> BoundRequest {
    BoundRequest {
        family,
        n: Some(1000),
        d_vc: Some(50),
        num_hypotheses: Some(100),
        c: Some(2.0),
        b: Some(1.0),
        x_max: Some(4.0),
        kl: Some(2.0),
        lipschitz: Some(2.0),
        lambda: Some(0.5),
        l_max: Some(1.0),
        delta: Some(0.05),
        mutual_info: Some(0.5),
        total_variation: Some(0.2),
        weights: Some(1000),
        layers: Some(12),
        constant: Some(1.0),
    }
}

#[test]
fn bound_json_round_trip() {
    let bound = evaluate_bound(&request(BoundFamily::Vc)).expect("ready");
    let text = serde_json::to_string(&bound).expect("serialize");
    let back: crate::learning::GeneralizationBound =
        serde_json::from_str(&text).expect("deserialize");
    assert_eq!(back, bound);
    assert_eq!(back.schema, SCHEMA_GENERALIZATION_BOUND);
}

#[test]
fn gap_json_round_trip() {
    let gap = evaluate_gap(Some(0.5), Some(0.3), false).expect("ready");
    let text = serde_json::to_string(&gap).expect("serialize");
    let back: crate::learning::BoundGap = serde_json::from_str(&text).expect("deserialize");
    assert_eq!(back, gap);
    assert_eq!(back.schema, SCHEMA_BOUND_GAP);
}

#[test]
fn missing_family_input_is_missing() {
    let bound = evaluate_bound(&BoundRequest {
        family: BoundFamily::Vc,
        n: None,
        ..request(BoundFamily::Vc)
    });
    match bound {
        Err(LearningError::Missing(reason)) => {
            assert!(reason.contains("n_absent"), "{reason}");
        }
        other => panic!("缺 n 必须产出 Missing，得到 {other:?}"),
    }
}

#[test]
fn violated_bound_is_undetermined_not_silent() {
    match evaluate_gap(Some(0.2), Some(0.3), false) {
        Err(LearningError::Undetermined(reason)) => {
            assert!(reason.contains("bound_violated"), "{reason}");
        }
        other => panic!("实测超过界必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn vacuous_bound_is_flagged_not_dropped() {
    let bound = evaluate_bound(&request(BoundFamily::Vc)).expect("ready");
    // l_max 默认 1.0；VC 界可能 > 1 ⇒ 空泛标记
    if bound.bound_value.unwrap() > 1.0 {
        assert!(bound.vacuous);
        assert!(bound.conditions.iter().any(|c| c.contains("vacuous")));
    }
}

#[test]
fn nfl_is_exact_identity() {
    let bound = evaluate_bound(&request(BoundFamily::Nfl)).expect("ready");
    assert_eq!(bound.bound_value, Some(0.5));
    assert_eq!(bound.status, "ready");
}

#[test]
fn grade_table_covers_three_levels() {
    assert_eq!(
        evaluate_grade("vc_upper_bound").grade,
        crate::learning::Grade::ComputableFromKa0Ka1
    );
    assert_eq!(
        evaluate_grade("empirical_rademacher").grade,
        crate::learning::Grade::NeedsBackend
    );
    assert_eq!(
        evaluate_grade("unknown_term").grade,
        crate::learning::Grade::Undetermined
    );
}

#[test]
fn json_fixture_is_accepted() {
    let value = json!({
        "family": "pac_bayes",
        "n": 500,
        "kl": 1.5,
        "delta": 0.1
    });
    let request: BoundRequest = serde_json::from_value(value).expect("deserialize");
    let bound = evaluate_bound(&request).expect("ready");
    assert_eq!(bound.status, "ready");
    assert!(bound.bound_value.is_some());
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let lib = library();
    // request(family) 的声明值 ⇒ 每个 family 的公式实参（与生产路径逐一对应）。
    let cases: Vec<(BoundFamily, &str, Vec<Value>)> = vec![
        (BoundFamily::Vc, "learn_vc_bound", vec![Value::Scalar(1000.0), Value::Scalar(50.0), Value::Scalar(0.05)]),
        (BoundFamily::MassartRademacher, "learn_massart_rademacher_bound", vec![Value::Scalar(100.0), Value::Scalar(2.0), Value::Scalar(1000.0)]),
        (BoundFamily::NormRademacher, "learn_norm_rademacher_bound", vec![Value::Scalar(1.0), Value::Scalar(4.0), Value::Scalar(1000.0)]),
        (BoundFamily::PacBayes, "learn_pac_bayes_bound", vec![Value::Scalar(1000.0), Value::Scalar(2.0), Value::Scalar(0.05)]),
        (BoundFamily::Stability, "learn_stability_bound", vec![Value::Scalar(2.0), Value::Scalar(0.5), Value::Scalar(1000.0), Value::Scalar(1.0), Value::Scalar(0.05)]),
        (BoundFamily::Fano, "learn_fano_lower_bound", vec![Value::Scalar(100.0), Value::Scalar(0.5)]),
        (BoundFamily::LeCam, "learn_le_cam_lower_bound", vec![Value::Scalar(0.2)]),
    ];
    for (family, id, args) in cases {
        let bound = evaluate_bound(&request(family)).expect("ready");
        assert_eq!(bound.provenance["evaluator"].as_str(), Some("atlas_formula"), "{family:?}");
        assert_eq!(
            bound.provenance["formula_bindings"]["bound_value"].as_str(),
            Some(id),
            "{family:?}"
        );
        assert!(lib.get(id).is_some(), "绑定的公式 {id} 必须可解析");
        let formula = match lib.eval(id, &args).unwrap().unwrap() {
            Value::Scalar(v) => v,
            other => panic!("{id} 应返回标量，得到 {other:?}"),
        };
        assert_eq!(bound.bound_value, Some(formula), "{family:?} 生产值必须来自公式求值器");
    }
    // NFL 是精确恒等式 1/2（声明回显），不绑定公式。
    let nfl = evaluate_bound(&request(BoundFamily::Nfl)).expect("ready");
    assert_eq!(nfl.bound_value, Some(0.5));
    assert_eq!(nfl.provenance["evaluator"].as_str(), Some("atlas_formula"));
    assert!(nfl.provenance["formula_bindings"].as_object().unwrap().is_empty());
}

/// 因子 2 回归：非零 KL 的多点独立手算对照（同分布时 log 项为 0 会掩盖偏差）。
#[test]
fn kl_gaussian_nonzero_matches_hand_computed_divergence() {
    // Q=N(0,1)、P=N(1,2)：KL = (1+1)/4 − 1/2 + 0.5·ln2 = 0.5·ln2。
    let first = kl_gaussian(0.0, 1.0, 1.0, 2.0).unwrap();
    let expect_first = 0.5 * 2.0f64.ln();
    assert!((first - expect_first).abs() < 1e-12, "KL={first}");
    // Q=N(2,0.5)、P=N(0,3)：KL = (0.5+4)/6 − 1/2 + 0.5·ln6。
    let second = kl_gaussian(2.0, 0.5, 0.0, 3.0).unwrap();
    let expect_second = 4.5 / 6.0 - 0.5 + 0.5 * 6.0f64.ln();
    assert!((second - expect_second).abs() < 1e-12, "KL={second}");
    // 同分布 KL=0。
    assert!(kl_gaussian(0.5, 2.0, 0.5, 2.0).unwrap().abs() < 1e-12);
}

#[test]
fn gap_binds_formula_not_shadow_arithmetic() {
    let gap = evaluate_gap(Some(0.5), Some(0.3), false).expect("ready");
    assert_eq!(gap.provenance["evaluator"].as_str(), Some("atlas_formula"));
    assert_eq!(gap.provenance["formula_bindings"]["gap"].as_str(), Some("learn_generalization_gap"));
    let lib = library();
    assert!(lib.get("learn_generalization_gap").is_some(), "绑定的公式必须可解析");
    let formula = match lib
        .eval("learn_generalization_gap", &[Value::Scalar(0.5), Value::Scalar(0.3)])
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("learn_generalization_gap 应返回标量，得到 {other:?}"),
    };
    assert_eq!(gap.gap, Some(formula), "生产值必须来自公式求值器");
    assert!((gap.gap.unwrap() - 0.2).abs() < 1e-12);
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    // 缺事实 ⇒ missing（不补 0、不猜）。
    assert!(matches!(
        evaluate_bound(&BoundRequest { family: BoundFamily::Vc, n: None, ..request(BoundFamily::Vc) }),
        Err(LearningError::Missing(_))
    ));
    // 定理条件不成立 ⇒ undetermined。
    assert!(matches!(vc_bound(10, 21, 0.05), Err(LearningError::Undetermined(_))));
    assert!(matches!(stability_beta(2.0, 0.0, 100), Err(LearningError::Undetermined(_))));
    assert!(matches!(le_cam_lower_bound(1.5), Err(LearningError::Undetermined(_))));
    assert!(matches!(kl_gaussian(0.0, 0.0, 1.0, 2.0), Err(LearningError::Undetermined(_))));
    // M < 2 ⇒ Fano 不适用（missing）。
    assert!(matches!(fano_lower_bound(1, 0.0), Err(LearningError::Missing(_))));
    // 实测 > 界 / 空泛界 ⇒ 差距 undetermined（保留两侧数值）。
    assert!(matches!(evaluate_gap(Some(0.2), Some(0.3), false), Err(LearningError::Undetermined(_))));
    assert!(matches!(evaluate_gap(Some(0.5), Some(0.3), true), Err(LearningError::Undetermined(_))));
    // 缺界值 / 缺实测 ⇒ missing。
    assert!(matches!(evaluate_gap(None, Some(0.3), false), Err(LearningError::Missing(_))));
    assert!(matches!(evaluate_gap(Some(0.5), None, false), Err(LearningError::Missing(_))));
}
