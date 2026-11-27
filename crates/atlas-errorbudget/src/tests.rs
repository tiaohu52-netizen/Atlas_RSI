//! M19 接入测试：闭式参照全部手算（通用哈希碰撞、Hoeffding/Bennett/Chebyshev、
//! Yao 极小极大），独立于被测实现。

use crate::errorbudget::*;
use crate::SCHEMA_ERROR_BUDGET_REQUEST;

fn hash_request(decl: HashDecl) -> ErrorBudgetRequest {
    ErrorBudgetRequest {
        schema: Some(SCHEMA_ERROR_BUDGET_REQUEST.into()),
        id: Some("eb-test".into()),
        mode: MODE_HASH.into(),
        hash: Some(decl),
        concentration: None,
        yao: None,
    }
}

fn concentration_request(decl: ConcentrationDecl) -> ErrorBudgetRequest {
    ErrorBudgetRequest {
        schema: Some(SCHEMA_ERROR_BUDGET_REQUEST.into()),
        id: Some("eb-test".into()),
        mode: MODE_CONCENTRATION.into(),
        hash: None,
        concentration: Some(decl),
        yao: None,
    }
}

fn yao_request(decl: YaoDecl) -> ErrorBudgetRequest {
    ErrorBudgetRequest {
        schema: Some(SCHEMA_ERROR_BUDGET_REQUEST.into()),
        id: Some("eb-test".into()),
        mode: MODE_YAO.into(),
        hash: None,
        concentration: None,
        yao: Some(decl),
    }
}

#[test]
fn universal_hash_collision_budget_is_hand_computed() {
    // 64 位摘要、1024 个键：单对碰撞 ≤ 2^-64；对数 = 1024·1023/2 = 523776。
    let reading = evaluate(&hash_request(HashDecl {
        family: "carter_wegman".into(),
        bits: 64,
        n_keys: 1024,
        target_error: 1e-9,
        cert_kind: "proven".into(),
        t: None,
    }))
    .unwrap();
    assert_eq!(reading.status, "ready");
    let p_pair = 2.0f64.powi(-64);
    let pairs = 1024u64 * 1023 / 2;
    let expected = pairs as f64 * p_pair;
    assert!((reading.bound.unwrap() - expected).abs() < 1e-25);
    assert_eq!(reading.required_bits, Some(49));
    assert_eq!(reading.upgrade_ceiling, Some("proven".into()));
    assert_eq!(reading.cert_kind, "proven");
}

#[test]
fn required_bits_inverts_the_collision_probability() {
    // 2 个键 ⇒ 1 对；目标 0.5 ⇒ 1 位；目标 0.25 ⇒ 2 位。
    let reading = evaluate(&hash_request(HashDecl {
        family: "polynomial".into(),
        bits: 1,
        n_keys: 2,
        target_error: 0.5,
        cert_kind: "proven".into(),
        t: None,
    }))
    .unwrap();
    assert_eq!(reading.required_bits, Some(1));
    let reading = evaluate(&hash_request(HashDecl {
        family: "polynomial".into(),
        bits: 2,
        n_keys: 2,
        target_error: 0.25,
        cert_kind: "proven".into(),
        t: None,
    }))
    .unwrap();
    assert_eq!(reading.required_bits, Some(2));
}

#[test]
fn short_digest_cannot_upgrade_to_proven() {
    // 8 位摘要 ⇒ 单对碰撞 ≤ 2^-8 ≈ 0.0039；目标 1e-9 更强 ⇒ 升级上限是 conjectured。
    let reading = evaluate(&hash_request(HashDecl {
        family: "multiply_shift".into(),
        bits: 8,
        n_keys: 2,
        target_error: 1e-9,
        cert_kind: "proven".into(),
        t: None,
    }))
    .unwrap();
    assert_eq!(reading.status, "partial");
    assert_eq!(reading.upgrade_ceiling, Some("conjectured".into()));
    assert!(reading.gaps.iter().any(|gap| gap.contains("cert_kind_exceeds_ceiling")));
}

#[test]
fn hoeffding_bound_matches_closed_form() {
    // exp(-2·100·0.1² / 1²) = exp(-2) ≈ 0.135335。
    let reading = evaluate(&concentration_request(ConcentrationDecl {
        inequality: "hoeffding".into(),
        n: 100,
        epsilon: 0.1,
        scheme: SchemeDecl {
            independence: "declared".into(),
            per_sample_range: Some(1.0),
            variance: None,
            bound: None,
            martingale_difference: None,
            expectation: None,
        },
    }))
    .unwrap();
    assert_eq!(reading.status, "ready");
    assert!((reading.bound.unwrap() - (-2.0f64).exp()).abs() < 1e-15);
    assert_eq!(reading.theorem_used, "hoeffding");
    assert_eq!(reading.scheme_gate, "passed");
}

#[test]
fn scheme_gate_refuses_hoeffding_without_independence() {
    let reading = evaluate(&concentration_request(ConcentrationDecl {
        inequality: "hoeffding".into(),
        n: 100,
        epsilon: 0.1,
        scheme: SchemeDecl {
            independence: "not_assumed".into(),
            per_sample_range: Some(1.0),
            variance: None,
            bound: None,
            martingale_difference: None,
            expectation: None,
        },
    }));
    match reading {
        Err(ErrorBudgetError::Undetermined(reason)) => {
            assert!(
                reason.contains("scheme_gate_refuses_hoeffding_without_independence"),
                "{reason}"
            )
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn bennett_bound_matches_closed_form() {
    // σ²=1, M=1, n=100, ε=0.5：u=0.5，h(u)=(1+u)ln(1+u)−u≈0.108198，
    // 界 = exp(−σ²/M²·h(u)) = exp(−0.108198) ≈ 0.897457。
    let reading = evaluate(&concentration_request(ConcentrationDecl {
        inequality: "bennett".into(),
        n: 100,
        epsilon: 0.5,
        scheme: SchemeDecl {
            independence: "declared".into(),
            per_sample_range: None,
            variance: Some(1.0),
            bound: Some(1.0),
            martingale_difference: None,
            expectation: None,
        },
    }))
    .unwrap();
    let u = 0.5f64;
    let h = (1.0 + u) * (1.0 + u).ln() - u;
    let expected = (-h).exp();
    assert!((reading.bound.unwrap() - expected).abs() < 1e-15);
}

#[test]
fn chebyshev_without_independence_uses_the_worst_case_variance() {
    // 未声明独立 ⇒ Var(mean) ≤ M² ⇒ 界 = M²/ε² = 1/0.01 = 100（平凡但成立）。
    let reading = evaluate(&concentration_request(ConcentrationDecl {
        inequality: "chebyshev".into(),
        n: 100,
        epsilon: 0.1,
        scheme: SchemeDecl {
            independence: "not_assumed".into(),
            per_sample_range: None,
            variance: Some(0.25),
            bound: Some(1.0),
            martingale_difference: None,
            expectation: None,
        },
    }))
    .unwrap();
    assert!((reading.bound.unwrap() - 100.0).abs() < 1e-12);
    assert_eq!(reading.scheme_gate, "not_applicable");
}

#[test]
fn chebyshev_with_independence_uses_the_variance() {
    // 声明独立 ⇒ 界 = σ²/(n ε²) = 0.25/(100·0.01) = 0.25。
    let reading = evaluate(&concentration_request(ConcentrationDecl {
        inequality: "chebyshev".into(),
        n: 100,
        epsilon: 0.1,
        scheme: SchemeDecl {
            independence: "declared".into(),
            per_sample_range: None,
            variance: Some(0.25),
            bound: None,
            martingale_difference: None,
            expectation: None,
        },
    }))
    .unwrap();
    assert!((reading.bound.unwrap() - 0.25).abs() < 1e-12);
}

#[test]
fn yao_lower_bound_is_the_expected_best_deterministic_cost() {
    // 分布 [0.5, 0.5]，最优确定性代价 [1, 3] ⇒ 下界 = 2。
    let reading = evaluate(&yao_request(YaoDecl {
        distribution: vec![0.5, 0.5],
        min_deterministic_cost: vec![1.0, 3.0],
        randomized_worst_case: Some(2.5),
        tolerance: Some(1e-12),
    }))
    .unwrap();
    assert_eq!(reading.status, "ready");
    assert!((reading.bound.unwrap() - 2.0).abs() < 1e-15);
    assert_eq!(reading.theorem_used, "yao_minimax_principle");
    assert!(reading.gaps.iter().any(|gap| gap.contains("下界成立")));
}

#[test]
fn yao_violation_is_undetermined() {
    // 下界 2 超过声明的随机算法最坏代价 1.5 ⇒ 声明不一致。
    // 实现把违反作为读数状态返回（status = undetermined），而不是 Err。
    let reading = evaluate(&yao_request(YaoDecl {
        distribution: vec![0.5, 0.5],
        min_deterministic_cost: vec![1.0, 3.0],
        randomized_worst_case: Some(1.5),
        tolerance: Some(1e-12),
    }))
    .unwrap();
    assert_eq!(reading.status, "undetermined");
    assert!(reading.reason.unwrap_or_default().contains("yao_violation"));
}

#[test]
fn missing_hash_declaration_is_missing() {
    let req = ErrorBudgetRequest {
        schema: Some(SCHEMA_ERROR_BUDGET_REQUEST.into()),
        id: Some("eb-test".into()),
        mode: MODE_HASH.into(),
        hash: None,
        concentration: None,
        yao: None,
    };
    match evaluate(&req) {
        Err(ErrorBudgetError::Missing(reason)) => {
            assert!(reason.contains("hash_missing"), "{reason}")
        }
        other => panic!("必须产出 Missing，得到 {other:?}"),
    }
}
