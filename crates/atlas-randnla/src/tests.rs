//! K12 接入测试：闭式参照全部手算（HMT 定理 10.7 的因子、JL 指数），独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::randnla::*;

fn request(body: serde_json::Value) -> RandnlaRequest {
    serde_json::from_value(body).expect("deserialize request")
}

#[test]
fn eckart_young_tail_matches_hand_value() {
    // 谱 [4,3,2,1]：k=2 的 Frobenius 尾部 = sqrt(2²+1²) = sqrt(5)。
    let sigma = vec![4.0, 3.0, 2.0, 1.0];
    let bound = eckart_young_bound(&sigma, 2, BoundNorm::Frobenius).unwrap();
    assert!((bound - 5.0f64.sqrt()).abs() < 1e-15, "{bound}");
    // 谱范数尾部 = σ_3 = 2。
    let bound = eckart_young_bound(&sigma, 2, BoundNorm::Spectral).unwrap();
    assert!((bound - 2.0).abs() < 1e-15, "{bound}");
}

#[test]
fn hmt_frobenius_bound_is_the_theorem() {
    // HMT 定理 10.7：E‖A − QQᵀA‖_F ≤ sqrt(1 + k/(p−1))·sqrt(Σ_{j>k} σ_j²)。
    let sigma = vec![4.0, 3.0, 2.0, 1.0];
    let bound = hmt_frobenius_bound(&sigma, 2, 2).unwrap();
    assert!((bound - 5.0f64.sqrt() * 3.0f64.sqrt()).abs() < 1e-15, "{bound}");
    // p=6：因子 = sqrt(1 + 2/5) = sqrt(1.4)。
    let bound = hmt_frobenius_bound(&sigma, 2, 6).unwrap();
    assert!((bound - 5.0f64.sqrt() * 1.4f64.sqrt()).abs() < 1e-15, "{bound}");
    // p=1 ⇒ 无定义（HMT 要求 p > 1）。
    match hmt_frobenius_bound(&sigma, 2, 1) {
        Err(RandnlaError::Undetermined(reason)) => {
            assert!(reason.contains("oversampling_too_small"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn power_iteration_factor_matches_hand_value() {
    // (σ_3/σ_2)^{2q} = (2/3)^{2q}。
    let sigma = vec![4.0, 3.0, 2.0, 1.0];
    let factor = power_iteration_factor(&sigma, 2, 1).unwrap();
    assert!((factor - 4.0 / 9.0).abs() < 1e-15, "{factor}");
    let factor = power_iteration_factor(&sigma, 2, 3).unwrap();
    assert!((factor - (4.0 / 9.0f64).powi(3)).abs() < 1e-15, "{factor}");
    // σ_k = 0 ⇒ 无定义。
    match power_iteration_factor(&[1.0, 0.0, 0.5], 2, 1) {
        Err(RandnlaError::Undetermined(reason)) => {
            assert!(reason.contains("spectral_gap_degenerate"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn jl_failure_probability_matches_hand_value() {
    // 2·exp(−c·ε²·m)。
    let p = jl_failure_probability(0.1, 100, 1.0).unwrap();
    assert!((p - 2.0 * (-1.0f64).exp()).abs() < 1e-15, "{p}");
    // ε 越界 / m=0 / c≤0 ⇒ undetermined。
    for (eps, m, c) in [(0.0, 10, 1.0), (1.5, 10, 1.0), (0.1, 0, 1.0), (0.1, 10, 0.0), (0.1, 10, -1.0)] {
        match jl_failure_probability(eps, m, c) {
            Err(RandnlaError::Undetermined(_)) => {}
            other => panic!("({eps},{m},{c}) 必须产出 Undetermined，得到 {other:?}"),
        }
    }
}

#[test]
fn evaluate_paths_are_honest() {
    // 全字段 ⇒ ready。
    let reading = evaluate_randnla(&request(json!({
        "singular_values": [4.0, 3.0, 2.0, 1.0],
        "k": 2, "oversampling": 6, "power_iterations": 2,
        "jl_epsilon": 0.1, "jl_dim": 100, "jl_constant": 1.0
    })))
    .unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    let expected_hmt = 5.0f64.sqrt() * 1.4f64.sqrt();
    assert!((reading.hmt_bound - expected_hmt).abs() < 1e-15, "{}", reading.hmt_bound);
    assert!((reading.deterministic_bound - 5.0f64.sqrt()).abs() < 1e-15);
    // price = hmt / ey = sqrt(1.4)。
    assert!((reading.price_of_randomness - 1.4f64.sqrt()).abs() < 1e-15);
    assert_eq!(reading.norm, "F");
    // 幂迭代因子 (2/3)^4。
    let factor = reading.power_iteration_factor.unwrap();
    assert!((factor - (2.0 / 3.0f64).powi(4)).abs() < 1e-15, "{factor}");
    let jl = reading.jl_failure_probability.unwrap();
    assert!((jl - 2.0 * (-1.0f64).exp()).abs() < 1e-15, "{jl}");

    // 无 JL 参数 ⇒ 该读数缺失但不影响主读数。
    let reading = evaluate_randnla(&request(json!({
        "singular_values": [4.0, 3.0, 2.0, 1.0],
        "k": 2, "oversampling": 6
    })))
    .unwrap();
    assert_eq!(reading.status, "ready");
    assert!(reading.jl_failure_probability.is_none());
    assert!(reading.power_iteration_factor.is_none());

    // 谱长 = k ⇒ undetermined（无尾部）。
    match evaluate_randnla(&request(json!({
        "singular_values": [4.0, 3.0], "k": 2, "oversampling": 4
    }))) {
        Err(RandnlaError::Undetermined(reason)) => assert!(reason.contains("no_tail"), "{reason}"),
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // k=0 ⇒ undetermined。
    match evaluate_randnla(&request(json!({
        "singular_values": [4.0, 3.0, 2.0], "k": 0, "oversampling": 4
    }))) {
        Err(RandnlaError::Undetermined(reason)) => assert!(reason.contains("k_zero"), "{reason}"),
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // 负奇异值 ⇒ undetermined。
    match evaluate_randnla(&request(json!({
        "singular_values": [4.0, -1.0, 2.0], "k": 1, "oversampling": 4
    }))) {
        Err(RandnlaError::Undetermined(reason)) => assert!(reason.contains("sigma_invalid"), "{reason}"),
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // 谱乱序 ⇒ undetermined（不静默重排）。
    match evaluate_randnla(&request(json!({
        "singular_values": [4.0, 2.0, 3.0], "k": 1, "oversampling": 4
    }))) {
        Err(RandnlaError::Undetermined(reason)) => {
            assert!(reason.contains("sigma_not_descending"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // NaN 奇异值 ⇒ undetermined（json! 不能承载非有限浮点，直接构造请求）。
    let request = RandnlaRequest {
        singular_values: vec![4.0, f64::NAN, 2.0],
        k: 1,
        oversampling: 4,
        power_iterations: 0,
        jl_epsilon: None,
        jl_dim: None,
        jl_constant: None,
    };
    match evaluate_randnla(&request) {
        Err(RandnlaError::Undetermined(reason)) => assert!(reason.contains("sigma_invalid"), "{reason}"),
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
    // HMT 因子 sqrt(1 + k/(p−1))。
    let factor = scalar("randnla_hmt_factor", &[Value::Scalar(2.0), Value::Scalar(2.0)]);
    assert!((factor - 3.0f64.sqrt()).abs() < 1e-15, "{factor}");
    let factor = scalar("randnla_hmt_factor", &[Value::Scalar(2.0), Value::Scalar(6.0)]);
    assert!((factor - 1.4f64.sqrt()).abs() < 1e-15, "{factor}");
    // JL 失败概率 2·exp(−c·ε²·m)。
    let p = scalar(
        "randnla_jl_failure",
        &[Value::Scalar(0.1), Value::Scalar(100.0), Value::Scalar(1.0)],
    );
    assert!((p - 2.0 * (-1.0f64).exp()).abs() < 1e-15, "{p}");
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_randnla(&request(json!({
        "singular_values": [4.0, 3.0, 2.0, 1.0],
        "k": 2, "oversampling": 6, "power_iterations": 2,
        "jl_epsilon": 0.1, "jl_dim": 100, "jl_constant": 1.0
    })))
    .unwrap();
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["hmt_bound"].as_str(), Some("randnla_hmt_factor"));
    assert_eq!(
        bindings["power_iteration_factor"].as_str(),
        Some("randnla_power_iteration_factor")
    );
    assert_eq!(
        bindings["jl_failure_probability"].as_str(),
        Some("randnla_jl_failure")
    );
    let lib = library();
    for name in [
        "randnla_hmt_factor",
        "randnla_power_iteration_factor",
        "randnla_jl_failure",
    ] {
        assert!(lib.get(name).is_some(), "绑定的公式必须可解析：{name}");
    }
    // 逐位对照：因子与 JL 概率必须等于求值器在同一实参下的取值。
    let scalar = |name: &str, args: &[Value]| -> f64 {
        match lib.eval(name, args).unwrap().unwrap() {
            Value::Scalar(v) => v,
            other => panic!("{name} 应返回标量，得到 {other:?}"),
        }
    };
    let factor = scalar(
        "randnla_hmt_factor",
        &[Value::Scalar(2.0), Value::Scalar(6.0)],
    );
    let tail = 5.0f64.sqrt(); // 独立手算：sqrt(2²+1²)
    assert_eq!(reading.hmt_bound, factor * tail);
    let power = scalar(
        "randnla_power_iteration_factor",
        &[Value::Scalar(2.0), Value::Scalar(3.0), Value::Scalar(2.0)],
    );
    assert_eq!(reading.power_iteration_factor, Some(power));
    let jl = scalar(
        "randnla_jl_failure",
        &[Value::Scalar(0.1), Value::Scalar(100.0), Value::Scalar(1.0)],
    );
    assert_eq!(reading.jl_failure_probability, Some(jl));
}

#[test]
fn closed_forms_match_independent_oracles_across_inputs() {
    let sigma = vec![9.0, 7.0, 5.0, 3.0, 1.0];
    // HMT 因子 sqrt(1 + k/(p−1))，尾部 sqrt(Σ_{j>k} σ_j²)：全部手算。
    for (k, p) in [(1u32, 2u32), (2, 3), (3, 6), (4, 10)] {
        let got = hmt_frobenius_bound(&sigma, k, p).unwrap();
        let tail: f64 = sigma[k as usize..].iter().map(|v| v * v).sum::<f64>().sqrt();
        let oracle = (1.0 + k as f64 / (p as f64 - 1.0)).sqrt() * tail;
        assert!((got - oracle).abs() < 1e-14, "k={k}, p={p}: {got} vs {oracle}");
    }
    // 幂迭代因子 (σ_{k+1}/σ_k)^{2q}：手算逐次乘法，不取 exp/log 路径。
    for (k, q) in [(1u32, 1u32), (2, 2), (3, 4)] {
        let got = power_iteration_factor(&sigma, k, q).unwrap();
        let ratio = sigma[k as usize] / sigma[(k - 1) as usize];
        let mut oracle = 1.0f64;
        for _ in 0..(2 * q) {
            oracle *= ratio;
        }
        assert!((got - oracle).abs() < 1e-15, "k={k}, q={q}: {got} vs {oracle}");
    }
    // JL 失败概率 2·exp(−c·ε²·m)：手算。
    for (eps, m, c) in [(0.05f64, 64u32, 0.5f64), (0.2, 200, 1.0), (0.9, 32, 2.0)] {
        let got = jl_failure_probability(eps, m, c).unwrap();
        let oracle = 2.0 * (-c * eps * eps * m as f64).exp();
        assert!((got - oracle).abs() < 1e-15, "({eps},{m},{c}): {got} vs {oracle}");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    // 零尾奇异值：登记公式 exp(2q·ln(·)) 的定义域要求正比值 ⇒ undetermined，不手写 0。
    let err = power_iteration_factor(&[3.0, 2.0, 0.0], 2, 1).unwrap_err();
    assert!(matches!(err, RandnlaError::Undetermined(_)), "{err:?}");
    assert!(err.reason().contains("spectral_gap_degenerate"), "{}", err.reason());
    // 主读数里这条启发式读数缺席，但整体仍 ready（登记过的诚实边界）。
    let reading = evaluate_randnla(&request(json!({
        "singular_values": [3.0, 2.0, 0.0], "k": 2, "oversampling": 4, "power_iterations": 1
    })))
    .unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert!(reading.power_iteration_factor.is_none());
    // 缺事实：无尾部 / k=0 / p<2 ⇒ undetermined。
    for body in [
        json!({"singular_values": [4.0, 3.0], "k": 2, "oversampling": 4}),
        json!({"singular_values": [4.0, 3.0, 2.0], "k": 0, "oversampling": 4}),
        json!({"singular_values": [4.0, 3.0, 2.0], "k": 1, "oversampling": 1}),
    ] {
        let err = evaluate_randnla(&request(body.clone())).unwrap_err();
        assert!(
            matches!(err, RandnlaError::Undetermined(_)),
            "{body} 应 undetermined，得 {err:?}"
        );
    }
}
