//! K83 接入测试：闭式参照取自 K83 §7 的实测对照表与手算值，独立于被测实现。

use atlas_formula::{library, Value};

use crate::localrad::*;

/// K83 §7 的精确枚举对照：`N=2, n=2`、`F={(1,1),(1,-1)}`、`c=1`。
fn counterexample_values() -> Vec<Vec<f64>> {
    vec![vec![1.0, 1.0], vec![1.0, -1.0]]
}

#[test]
fn exact_rademacher_matches_hand_enumeration() {
    // 四个 σ 符号下 max 都是 1 ⇒ R = 1.0。
    let value = exact_rademacher_enum(&counterexample_values(), 2).unwrap();
    assert!((value - 1.0).abs() < 1e-15, "{value}");
}

#[test]
fn k8_log_n_form_is_violated_but_two_sided_form_holds() {
    // K83 §7：K8 的 `c·sqrt(2 ln N/n)` 被精确值 1.0 违反；两尾形式 `ln(2N)` 成立。
    let exact = exact_rademacher_enum(&counterexample_values(), 2).unwrap();
    let log_n = (2.0f64 * 2.0f64.ln() / 2.0).sqrt();
    let two_sided = local_massart_bound(1.0, 2, 2).unwrap();
    assert!(log_n < exact, "K8 形式 {log_n} 违反精确值 {exact}");
    assert!((two_sided - (2.0f64 * (2.0 * 2.0f64).ln() / 2.0).sqrt()).abs() < 1e-15);
    assert!(two_sided >= exact, "两尾形式 {two_sided} 必须盖住 {exact}");
}

#[test]
fn exact_local_rademacher_matches_hand_value() {
    // pf2 = [0, 1]、r = 0.5 ⇒ 局部集 {f1}；R = E|σ1+σ2|/2 = (2+0+0+2)/4/2 = 0.5。
    let value = exact_local_rademacher_enum(&counterexample_values(), &[0.0, 1.0], 0.5).unwrap();
    assert!((value - 0.5).abs() < 1e-15, "{value}");
    // 局部集为空 ⇒ missing。
    match exact_local_rademacher_enum(&counterexample_values(), &[1.0, 1.0], 0.5) {
        Err(LocalradError::Missing(reason)) => assert!(reason.contains("local_set_empty"), "{reason}"),
        other => panic!("必须产出 Missing，得到 {other:?}"),
    }
}

#[test]
fn enumeration_limit_is_honest() {
    // n > 16 ⇒ undetermined（2^n 枚举超出本线自限）。
    let values = vec![vec![0.0; 17]; 1];
    match exact_rademacher_enum(&values, 17) {
        Err(LocalradError::Undetermined(reason)) => {
            assert!(reason.contains("enumeration_size_exceeded"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn upper_incomplete_gamma_matches_the_two_independent_paths() {
    // K83 §7：级数 0.471911628053264；Simpson 0.471911628053048（差 2.16e-13）。
    let gamma = upper_incomplete_gamma_3_2(3.0f64.ln()).unwrap();
    assert!((gamma - 0.471911628053264).abs() < 1e-12, "{gamma}");
    // Simpson 独立路径（400001 网格）：Γ(3/2, a) = ∫_a^∞ sqrt(t) e^{−t} dt。
    let a = 3.0f64.ln();
    let upper = a + 40.0;
    let steps = 400_000u32;
    let f = |t: f64| t.sqrt() * (-t).exp();
    let h = (upper - a) / steps as f64;
    let mut simpson = f(a) + f(upper);
    for i in 1..steps {
        simpson += (if i % 2 == 1 { 4.0 } else { 2.0 }) * f(a + i as f64 * h);
    }
    simpson *= h / 3.0;
    assert!((gamma - simpson).abs() < 1e-10, "{gamma} vs {simpson}");
}

#[test]
fn dudley_and_khintchine_match_hand_values() {
    // K83 §7：C_D=12, B=X_max=1, d=10, n=100 ⇒ Dudley 5.372336156279。
    let dudley = dudley_entropy_integral_l2_ball(12.0, 1.0, 1.0, 10, 100).unwrap();
    assert!((dudley - 5.372336156279).abs() < 1e-9, "{dudley}");
    // Khintchine 界 = 1/10。
    let khintchine = khintchine_bound(1.0, 1.0, 100).unwrap();
    assert!((khintchine - 0.1).abs() < 1e-15, "{khintchine}");
    // 比值 ≈ 53.723362（熵积分对线性类比 Khintchine 松）。
    assert!((dudley / khintchine - 53.723362).abs() < 1e-5);
    // n=8 时 Dudley 18.994076634594、Khintchine 0.353553390593。
    let dudley = dudley_entropy_integral_l2_ball(12.0, 1.0, 1.0, 10, 8).unwrap();
    assert!((dudley - 18.994076634594).abs() < 1e-9, "{dudley}");
    let khintchine = khintchine_bound(1.0, 1.0, 8).unwrap();
    assert!((khintchine - 0.353553390593).abs() < 1e-12, "{khintchine}");
}

#[test]
fn local_global_gap_matches_hand_values() {
    // K83 §7：N=100, N_r=1, n=1000 ⇒ 0.06570698。
    let gap = local_global_gap(1.0, 1000, 100, 1).unwrap();
    assert!((gap - 0.06570698).abs() < 1e-8, "{gap}");
    // N_r = N ⇒ 0。
    assert!(local_global_gap(1.0, 100, 100, 100).unwrap().abs() < 1e-15);
}

#[test]
fn fast_rate_and_subroot_match_hand_values() {
    // K83 §7：n=1000, δ=0.05, K=1。
    let beta_one = fast_rate_bound(1000, 0.05, 1.0, 1.0, 1.0).unwrap();
    assert!((beta_one - 20.0f64.ln() / 1000.0).abs() < 1e-12, "{beta_one}");
    // β=0.5 ⇒ 指数 1/(2−0.5) = 2/3。
    let beta_half = fast_rate_bound(1000, 0.05, 0.5, 1.0, 1.0).unwrap();
    let expected = (20.0f64.ln() / 1000.0).powf(2.0 / 3.0);
    assert!((beta_half - expected).abs() < 1e-12, "{beta_half} vs {expected}");
    let subroot = subroot_fixed_point(1.0, 1.0, 1000, 0.05).unwrap();
    assert!((subroot - 20.0f64.ln() / 1000.0).abs() < 1e-12, "{subroot}");
}

#[test]
fn concentration_bounds_match_hand_values() {
    // K83 §7：McDiarmid（n=8,c=1,t=0.5）= 2·exp(−0.25/16) = 1.968993（空泛 >1）。
    let mc = mcdiarmid_bound(8, 1.0, 0.5).unwrap();
    assert!((mc - 2.0 * (-0.25f64 / 16.0).exp()).abs() < 1e-15, "{mc}");
    assert!(mc > 1.0, "小 t 下 McDiarmid 空泛");
    // Talagrand 型（t=0.5, v=8, c_T=2）= exp(−0.25/18) = 0.986207。
    let tal = talagrand_bound(0.5, 8.0, 2.0).unwrap();
    assert!((tal - (-0.25f64 / 18.0).exp()).abs() < 1e-15, "{tal}");
}

#[test]
fn bernstein_predicate_is_pure_arithmetic() {
    // Pf²=0.25 ≤ K·Pf^{2−β} = 1·0.5 = 0.5 ⇒ 成立。
    assert!(bernstein_condition(0.5, 0.25, 1.0, 1.0).unwrap());
    // Pf²=0.6 > K·Pf^{2−β}=0.5 ⇒ 不成立。
    assert!(!bernstein_condition(0.5, 0.6, 1.0, 1.0).unwrap());
    // β ∉ (0,1] ⇒ undetermined。
    match bernstein_condition(0.5, 0.25, 1.0, 0.0) {
        Err(LocalradError::Undetermined(reason)) => {
            assert!(reason.contains("beta_out_of_range"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn evaluate_paths_are_honest() {
    // 精确枚举：ready。
    let request = LocalRademacherRequest {
        method: "exact_enum".into(),
        n: Some(2),
        values: Some(counterexample_values()),
        c: Some(1.0),
        ..Default::default()
    };
    let reading = evaluate_local_rademacher(&request).unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert!((reading.rademacher_value.unwrap() - 1.0).abs() < 1e-15);

    // 缺 values ⇒ missing。
    let request = LocalRademacherRequest {
        method: "exact_enum".into(),
        n: Some(2),
        ..Default::default()
    };
    match evaluate_local_rademacher(&request) {
        Err(LocalradError::Missing(reason)) => assert!(reason.contains("values"), "{reason}"),
        other => panic!("必须产出 Missing，得到 {other:?}"),
    }

    // 未知 method ⇒ undetermined。
    let request = LocalRademacherRequest {
        method: "monte_carlo".into(),
        ..Default::default()
    };
    match evaluate_local_rademacher(&request) {
        Err(LocalradError::Undetermined(reason)) => {
            assert!(reason.contains("method_unknown"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }

    // 快速率：ready + Bernstein 谓词。
    let request = FastRateRequest {
        n: Some(1000),
        delta: Some(0.05),
        beta: Some(1.0),
        k: Some(1.0),
        c_beta: Some(1.0),
        pf: Some(0.5),
        pf2: Some(0.25),
    };
    let bound = evaluate_fast_rate(&request).unwrap();
    assert_eq!(bound.status, "ready", "{bound:#?}");
    assert_eq!(bound.bernstein_holds, Some(true));
    assert!((bound.exponent.unwrap() - 1.0).abs() < 1e-15);

    // 缺 δ ⇒ missing。
    let request = FastRateRequest {
        n: Some(1000),
        beta: Some(1.0),
        k: Some(1.0),
        c_beta: Some(1.0),
        ..Default::default()
    };
    match evaluate_fast_rate(&request) {
        Err(LocalradError::Missing(reason)) => assert!(reason.contains("delta"), "{reason}"),
        other => panic!("必须产出 Missing，得到 {other:?}"),
    }
}

#[test]
fn missing_c_is_named_missing_not_not_vacuous() {
    // c（函数类一致上界）未声明时，空泛判定的「> c」这一支无法计算：
    // 不得折成「不空泛」（false），必须具名缺失（c）。
    let request = LocalRademacherRequest {
        method: "exact_enum".into(),
        n: Some(2),
        values: Some(counterexample_values()),
        ..Default::default()
    };
    match evaluate_local_rademacher(&request) {
        Err(LocalradError::Missing(reason)) => assert!(reason.contains("c"), "{reason}"),
        other => panic!("缺 c 必须产出 Missing，得到 {other:?}"),
    }
}

#[test]
fn complexity_profiles_are_graded() {
    let exact = complexity_profile("exact_local_rademacher").unwrap();
    assert_eq!(exact.grade, "computable_from_KA0_KA1");
    let empirical = complexity_profile("empirical_local_rademacher").unwrap();
    assert_eq!(empirical.grade, "needs_backend");
    assert_eq!(empirical.required_level.as_deref(), Some("L1"));
    assert!(empirical.already_computed.is_some());
    let coverage = complexity_profile("coverage_function").unwrap();
    assert_eq!(coverage.grade, "undetermined");
    assert!(complexity_profile("not_a_term").is_none());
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
    // 局部 Massart（两尾形式）。
    let bound = scalar(
        "learn_local_massart_bound",
        &[Value::Scalar(1.0), Value::Scalar(2.0), Value::Scalar(2.0)],
    );
    assert!((bound - local_massart_bound(1.0, 2, 2).unwrap()).abs() < 1e-15);
    // Khintchine。
    let khintchine = scalar(
        "learn_khintchine_bound",
        &[Value::Scalar(1.0), Value::Scalar(1.0), Value::Scalar(8.0)],
    );
    assert!((khintchine - khintchine_bound(1.0, 1.0, 8).unwrap()).abs() < 1e-15);
    // 快速率界**不入公式**：`K^{1/(2−β)}` 与 `(log(1/δ)/n)^{1/(2−β)}` 都含变量指数，
    // `pow` 只收数字字面量 ⇒ 只保留 β=1 的 sub-root 端点公式（下面一条）。
    assert!(lib.eval("learn_fast_rate_bound", &[]).is_none());
    // sub-root 不动点。
    let subroot = scalar(
        "learn_subroot_fixed_point",
        &[Value::Scalar(1.0), Value::Scalar(1.0), Value::Scalar(1000.0), Value::Scalar(0.05)],
    );
    assert!((subroot - 20.0f64.ln() / 1000.0).abs() < 1e-12, "{subroot}");
    // McDiarmid / Talagrand。
    let mc = scalar(
        "learn_mcdiarmid_bound",
        &[Value::Scalar(8.0), Value::Scalar(1.0), Value::Scalar(0.5)],
    );
    assert!((mc - mcdiarmid_bound(8, 1.0, 0.5).unwrap()).abs() < 1e-15);
    let tal = scalar(
        "learn_talagrand_bound",
        &[Value::Scalar(0.5), Value::Scalar(8.0), Value::Scalar(2.0)],
    );
    assert!((tal - talagrand_bound(0.5, 8.0, 2.0).unwrap()).abs() < 1e-15);
    // 局部 vs 全局差距。
    let gap = scalar(
        "learn_local_global_gap",
        &[Value::Scalar(1.0), Value::Scalar(1000.0), Value::Scalar(100.0), Value::Scalar(1.0)],
    );
    assert!((gap - 0.06570698).abs() < 1e-8, "{gap}");
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let lib = library();
    let scalar = |name: &str, args: &[Value]| -> f64 {
        match lib.eval(name, args).unwrap().unwrap() {
            Value::Scalar(v) => v,
            other => panic!("{name} 应返回标量，得到 {other:?}"),
        }
    };
    // local_massart：生产读数必须逐位等于公式取值。
    let reading = evaluate_local_rademacher(&LocalRademacherRequest {
        method: "local_massart".into(),
        n: Some(100),
        c: Some(1.0),
        pf2: Some(vec![0.01, 0.02, 0.5]),
        r: Some(0.15),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    assert_eq!(
        reading.provenance["formula_bindings"]["rademacher_value"].as_str(),
        Some("learn_local_massart_bound")
    );
    assert!(lib.get("learn_local_massart_bound").is_some());
    // 局部集 = #{pf2 ≤ r² = 0.0225} = 2（手算）。
    let expected = scalar(
        "learn_local_massart_bound",
        &[Value::Scalar(1.0), Value::Scalar(100.0), Value::Scalar(2.0)],
    );
    assert_eq!(reading.rademacher_value, Some(expected));
    assert_eq!(reading.local_set_size, Some(2));

    // khintchine：同一口径。
    let reading = evaluate_local_rademacher(&LocalRademacherRequest {
        method: "khintchine".into(),
        n: Some(8),
        b: Some(1.0),
        x_max: Some(2.0),
        c: Some(1.0),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(
        reading.provenance["formula_bindings"]["rademacher_value"].as_str(),
        Some("learn_khintchine_bound")
    );
    let expected = scalar(
        "learn_khintchine_bound",
        &[Value::Scalar(1.0), Value::Scalar(2.0), Value::Scalar(8.0)],
    );
    assert_eq!(reading.rademacher_value, Some(expected));

    // dudley_entropy（ℓ2 球）：Γ(3/2, ln3) 取登记常数，不再走级数。
    let reading = evaluate_local_rademacher(&LocalRademacherRequest {
        method: "dudley_entropy".into(),
        n: Some(100),
        c_d: Some(12.0),
        b: Some(1.0),
        x_max: Some(1.0),
        d: Some(10),
        c: Some(1.0),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(
        reading.provenance["formula_bindings"]["rademacher_value"].as_str(),
        Some("learn_dudley_entropy_integral_l2_ball")
    );
    let expected = scalar(
        "learn_dudley_entropy_integral_l2_ball",
        &[
            Value::Scalar(12.0),
            Value::Scalar(1.0),
            Value::Scalar(1.0),
            Value::Scalar(10.0),
            Value::Scalar(100.0),
        ],
    );
    assert_eq!(reading.rademacher_value, Some(expected));

    // exact_enum 与幂律覆盖：没有可登记公式 ⇒ 绑定为空，不冒充公式来源。
    let reading = evaluate_local_rademacher(&LocalRademacherRequest {
        method: "exact_enum".into(),
        n: Some(2),
        values: Some(vec![vec![1.0, 1.0], vec![1.0, -1.0]]),
        c: Some(1.0),
        ..Default::default()
    })
    .unwrap();
    assert!(reading.provenance["formula_bindings"]
        .as_object()
        .unwrap()
        .is_empty());
    let reading = evaluate_local_rademacher(&LocalRademacherRequest {
        method: "dudley_entropy".into(),
        n: Some(100),
        c_d: Some(12.0),
        eps0: Some(1.0),
        p: Some(2.0),
        diam: Some(0.5),
        c: Some(1.0),
        ..Default::default()
    })
    .unwrap();
    assert!(reading.provenance["formula_bindings"]
        .as_object()
        .unwrap()
        .is_empty());

    // 快速率读数：只有指数进公式，界本身仍是 Rust 的变量指数实现。
    let bound = evaluate_fast_rate(&FastRateRequest {
        n: Some(1000),
        delta: Some(0.05),
        beta: Some(0.5),
        k: Some(1.0),
        c_beta: Some(1.0),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(bound.provenance["evaluator"].as_str(), Some("atlas_formula"));
    assert_eq!(
        bound.provenance["formula_bindings"]["exponent"].as_str(),
        Some("learn_fast_rate_exponent")
    );
    assert!(lib.get("learn_fast_rate_exponent").is_some());
    assert_eq!(
        bound.exponent,
        Some(scalar("learn_fast_rate_exponent", &[Value::Scalar(0.5)]))
    );
    assert!(lib.eval("learn_fast_rate_bound", &[]).is_none());
}

#[test]
fn closed_forms_match_independent_oracles_across_inputs() {
    // 局部 Massart：c·sqrt(2 ln(2N_r)/n)，手算。
    for (c, n, local) in [(1.0f64, 100u32, 10u32), (0.5, 8, 2), (2.0, 1000, 100)] {
        let got = local_massart_bound(c, n, local).unwrap();
        let oracle = c * (2.0 * (2.0 * local as f64).ln() / n as f64).sqrt();
        assert!((got - oracle).abs() < 1e-15, "({c},{n},{local}): {got} vs {oracle}");
    }
    // Khintchine：B·X_max/√n。
    for (b, x_max, n) in [(1.0f64, 1.0f64, 8u32), (2.0, 3.0, 100), (0.5, 4.0, 1)] {
        let got = khintchine_bound(b, x_max, n).unwrap();
        let oracle = b * x_max / (n as f64).sqrt();
        assert!((got - oracle).abs() < 1e-15, "({b},{x_max},{n}): {got} vs {oracle}");
    }
    // McDiarmid：2·exp(−t²/(2nc²))。
    for (n, c, t) in [(8u32, 1.0f64, 0.5f64), (100, 2.0, 3.0), (1, 1.0, 0.1)] {
        let got = mcdiarmid_bound(n, c, t).unwrap();
        let oracle = 2.0 * (-(t * t) / (2.0 * n as f64 * c * c)).exp();
        assert!((got - oracle).abs() < 1e-15, "({n},{c},{t}): {got} vs {oracle}");
    }
    // Talagrand：exp(−t²/(2(v+c_T·t)))。
    for (t, v, c_t) in [(0.5f64, 8.0f64, 2.0f64), (1.0, 0.0, 1.0), (3.0, 2.0, 0.5)] {
        let got = talagrand_bound(t, v, c_t).unwrap();
        let oracle = (-(t * t) / (2.0 * (v + c_t * t))).exp();
        assert!((got - oracle).abs() < 1e-15, "({t},{v},{c_t}): {got} vs {oracle}");
    }
    // sub-root：c²·K·ln(1/δ)/n。
    for (c, k, n, delta) in [(1.0f64, 1.0f64, 1000u32, 0.05f64), (2.0, 3.0, 100, 0.1)] {
        let got = subroot_fixed_point(c, k, n, delta).unwrap();
        let oracle = c * c * k * (1.0 / delta).ln() / n as f64;
        assert!((got - oracle).abs() < 1e-15, "({c},{k},{n},{delta}): {got} vs {oracle}");
    }
    // 局部 vs 全局差距：c·sqrt(2/n)·(sqrt(ln 2N) − sqrt(ln 2N_r))。
    for (c, n, n_total, n_local) in [(1.0f64, 1000u32, 100u32, 1u32), (1.0, 64, 64, 8)] {
        let got = local_global_gap(c, n, n_total, n_local).unwrap();
        let oracle = c * (2.0 / n as f64).sqrt()
            * ((2.0 * n_total as f64).ln().sqrt() - (2.0 * n_local as f64).ln().sqrt());
        assert!((got - oracle).abs() < 1e-15, "({c},{n},{n_total},{n_local}): {got} vs {oracle}");
    }
    // Dudley ℓ2 球：(C_D/√n)·3·B·X_max·√d·Γ(3/2, ln3)，Γ 用手算级数独立复算。
    let gamma = upper_incomplete_gamma_3_2(3.0f64.ln()).unwrap();
    for (c_d, b, x_max, d, n) in [(12.0f64, 1.0f64, 1.0f64, 10u32, 100u32), (12.0, 1.0, 1.0, 10, 8)] {
        let got = dudley_entropy_integral_l2_ball(c_d, b, x_max, d, n).unwrap();
        let oracle = (c_d / (n as f64).sqrt()) * 3.0 * b * x_max * (d as f64).sqrt() * gamma;
        assert!((got - oracle).abs() < 1e-9, "({c_d},{b},{x_max},{d},{n}): {got} vs {oracle}");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    // n=0 / N_r=0 / c<0 ⇒ 三态如实，不补 0。
    assert!(matches!(
        local_massart_bound(1.0, 0, 10),
        Err(LocalradError::Undetermined(_))
    ));
    assert!(matches!(
        local_massart_bound(1.0, 10, 0),
        Err(LocalradError::Missing(_))
    ));
    assert!(matches!(
        local_massart_bound(-1.0, 10, 10),
        Err(LocalradError::Undetermined(_))
    ));
    assert!(matches!(
        khintchine_bound(1.0, 1.0, 0),
        Err(LocalradError::Undetermined(_))
    ));
    assert!(matches!(
        mcdiarmid_bound(8, 0.0, 0.5),
        Err(LocalradError::Undetermined(_))
    ));
    assert!(matches!(
        talagrand_bound(0.0, 8.0, 2.0),
        Err(LocalradError::Undetermined(_))
    ));
    assert!(matches!(
        subroot_fixed_point(1.0, 1.0, 100, 1.0),
        Err(LocalradError::Undetermined(_))
    ));
    assert!(matches!(
        local_global_gap(1.0, 100, 10, 100),
        Err(LocalradError::Undetermined(_))
    ));
    assert!(matches!(
        dudley_entropy_integral_l2_ball(12.0, 1.0, 1.0, 0, 100),
        Err(LocalradError::Undetermined(_))
    ));
    // 非有限输入：公式求值器拒绝 NaN/Inf，不冒充读数。
    assert!(matches!(
        khintchine_bound(f64::NAN, 1.0, 8),
        Err(LocalradError::Undetermined(_))
    ));
    assert!(matches!(
        mcdiarmid_bound(8, 1.0, f64::INFINITY),
        Err(LocalradError::Undetermined(_))
    ));
    // 快速率：β 越界 ⇒ undetermined（指数公式的定义域由 crate 校验守住）。
    let error = evaluate_fast_rate(&FastRateRequest {
        n: Some(100),
        delta: Some(0.05),
        beta: Some(2.0),
        k: Some(1.0),
        c_beta: Some(1.0),
        ..Default::default()
    })
    .unwrap_err();
    assert!(matches!(error, LocalradError::Undetermined(_)), "{error:?}");
}
