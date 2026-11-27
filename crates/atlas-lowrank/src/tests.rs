//! crate 级集成测试：端口往返、三态语义与零 payload 纪律。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::lowrank::{evaluate_lowrank, subspace_bound, LowrankRequest, Norm};
use crate::{LowrankError, SCHEMA_LOWRANK_BOUND};

fn geometric(sigma1: f64, rho: f64, p: usize) -> Vec<f64> {
    (0..p).map(|i| sigma1 * rho.powi(i as i32)).collect()
}

fn request() -> LowrankRequest {
    LowrankRequest {
        spectrum: geometric(2.0, 0.5, 8),
        norm: Norm::Frobenius,
        rank_budget: Some(3),
        target_precision: Some(0.5),
        perturbation_bound: Some(0.2),
        rank_threshold: None,
        cluster_index: Some(2),
    }
}

#[test]
fn bound_json_round_trip() {
    let bound = evaluate_lowrank(&request()).expect("ready");
    let text = serde_json::to_string(&bound).expect("serialize");
    let back: crate::lowrank::LowrankBound = serde_json::from_str(&text).expect("deserialize");
    assert_eq!(back, bound);
    assert_eq!(back.schema, SCHEMA_LOWRANK_BOUND);
}

#[test]
fn structured_no_go_is_in_the_product() {
    let bound = evaluate_lowrank(&request()).expect("ready");
    let note = bound
        .structured_no_go
        .as_deref()
        .expect("结构约束 no-go 必须出现在产物里");
    assert!(note.contains("NP-hard"), "{note}");
    assert!(bound.structured_lower_bound.is_none());
}

#[test]
fn empty_spectrum_is_missing_not_defaulted() {
    let bound = evaluate_lowrank(&LowrankRequest {
        spectrum: Vec::new(),
        ..request()
    });
    match bound {
        Err(LowrankError::Missing(reason)) => {
            assert!(reason.contains("spectrum_absent"), "{reason}");
        }
        other => panic!("空谱必须产出 Missing，得到 {other:?}"),
    }
}

#[test]
fn non_descending_spectrum_is_rejected_not_reordered() {
    let bound = evaluate_lowrank(&LowrankRequest {
        spectrum: vec![1.0, 3.0, 2.0],
        ..request()
    });
    match bound {
        Err(LowrankError::Missing(reason)) => {
            assert!(reason.contains("spectrum_not_descending"), "{reason}");
        }
        other => panic!("未降序谱必须产出 Missing，得到 {other:?}"),
    }
}

#[test]
fn non_identifiable_rank_keeps_interval() {
    let bound = evaluate_lowrank(&LowrankRequest {
        spectrum: vec![5.0, 4.0, 3.0, 2.0, 1.0],
        norm: Norm::Spectral,
        rank_budget: Some(1),
        target_precision: None,
        perturbation_bound: Some(0.6),
        rank_threshold: Some(2.5),
        cluster_index: None,
    })
    .expect("ready");
    assert_eq!(bound.status, "undetermined");
    assert_eq!(bound.rank_interval, Some([2, 4]));
}

#[test]
fn json_fixture_is_accepted() {
    let value = json!({
        "spectrum": [2.0, 1.0, 0.5, 0.25],
        "norm": "nuclear",
        "rank_budget": 2,
        "target_precision": 0.4,
        "perturbation_bound": 0.05,
        "rank_threshold": 0.6,
        "cluster_index": 1
    });
    let request: LowrankRequest = serde_json::from_value(value).expect("deserialize");
    let bound = evaluate_lowrank(&request).expect("ready");
    // 核范数尾部 r=2：0.5 + 0.25 = 0.75
    assert!((bound.tail_error.unwrap() - 0.75).abs() < 1e-12);
    // 核范数尾部：r=2 → 0.75 > 0.4，r=3 → 0.25 ≤ 0.4 ⇒ r_min=3
    assert_eq!(bound.required_rank, Some(3));
    // τ=0.6, η=0.05：#{σ>0.65}=2, #{σ>0.55}=2
    assert_eq!(bound.rank_interval, Some([2, 2]));
}

#[test]
fn structured_constraint_is_needs_backend() {
    let error = crate::lowrank::associativity_no_go();
    match error {
        LowrankError::NeedsBackend(reason) => {
            assert!(reason.contains("nphard"), "{reason}");
        }
        other => panic!("结构约束 no-go 必须是 NeedsBackend，得到 {other:?}"),
    }
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    // request() 的 cluster_index=2 ⇒ gap_A = σ_2 − σ_3 = 0.5 − 0.25 = 0.25，η = 0.2。
    let bound = evaluate_lowrank(&request()).expect("ready");
    let bindings = &bound.provenance["formula_bindings"];
    assert_eq!(bindings["subspace_bound"].as_str(), Some("lowrank_subspace_bound"));
    assert_eq!(bound.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("lowrank_subspace_bound").is_some(), "绑定的公式必须可解析");
    let formula = match lib
        .eval("lowrank_subspace_bound", &[Value::Scalar(0.25), Value::Scalar(0.2)])
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("lowrank_subspace_bound 应返回标量，得到 {other:?}"),
    };
    assert_eq!(bound.subspace_bound, Some(formula), "生产值必须来自公式求值器");
}

#[test]
fn subspace_bound_matches_independent_oracle() {
    // 独立手算闭式真值 η/(gap−η)，不取自被测实现。
    for (gap, eta) in [(0.5, 0.1), (0.25, 0.2), (1.0, 0.25), (2.0, 1.0)] {
        let oracle = eta / (gap - eta);
        let got = subspace_bound(gap, eta).unwrap();
        assert!((got - oracle).abs() < 1e-12, "gap={gap}, η={eta}: {got} vs {oracle}");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    // gap ≤ η ⇒ DK 分母非正，数学不适用。
    assert!(matches!(subspace_bound(0.1, 0.5), Err(LowrankError::Undetermined(_))));
    assert!(matches!(subspace_bound(0.5, 0.5), Err(LowrankError::Undetermined(_))));
    // 非有限输入。
    assert!(matches!(subspace_bound(f64::NAN, 0.1), Err(LowrankError::Undetermined(_))));
    // η < 0 是契约违例 ⇒ missing。
    assert!(matches!(subspace_bound(0.5, -0.1), Err(LowrankError::Missing(_))));
}
