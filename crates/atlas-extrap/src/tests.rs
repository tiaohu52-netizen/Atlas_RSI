//! K71 接入测试：闭式参照取自 K71 §7.1 的实测对照表与手算值，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::extrap::*;

fn declaration(body: serde_json::Value) -> LengthExtrapolation {
    serde_json::from_value(body).expect("deserialize declaration")
}

fn alibi_declaration() -> LengthExtrapolation {
    declaration(json!({
        "method": "alibi",
        "n_heads": 8,
        "l_train": 4096,
        "l_test": 100000,
        "eps_sat": 1e-3,
        "window": 16
    }))
}

#[test]
fn truncated_geometric_entropy_matches_hand_value() {
    // K71 §7.1：H(0.5, 4095) = 1.7034991708355878。
    let entropy = truncated_geometric_entropy(0.5, 4095.0).unwrap();
    assert!((entropy - 1.7034991708355878).abs() < 1e-12, "{entropy}");
}

#[test]
fn half_mass_and_saturation_match_hand_values() {
    // D_{1/2}(0.5, ∞) = ln2/0.5 − 1 = 0.3862943611198906。
    let half = half_mass_distance(0.5, 1.0e12).unwrap();
    assert!((half - (2.0f64.ln() / 0.5 - 1.0)).abs() < 1e-9, "{half}");
    // L_sat(0.5, 1e-3) = ceil(ln 2000/0.5) − 1 = 15。
    assert_eq!(saturation_length(0.5, 1e-3).unwrap(), 15);
}

#[test]
fn tv_shift_matches_hand_value() {
    // TV(0.5, 9, ∞) = 2e^{−5} = 0.013475893998170934。
    let tv = tv_shift(0.5, 9.0, 1.0e12).unwrap();
    assert!((tv - 2.0 * (-5.0f64).exp()).abs() < 1e-15, "{tv}");
    // TV_null(4096, 1e5) = 2(1 − 4096/1e5) = 1.918080。
    let null = null_tv(4096.0, 100_000.0).unwrap();
    assert!((null - 1.918080).abs() < 1e-12, "{null}");
}

#[test]
fn alibi_total_reach_matches_hand_value() {
    // total_reach(8) = ln2·(2+4+…+256) − 8 = ln2·510 − 8 = 345.505062。
    let decay = evaluate_alibi_decay(&alibi_declaration()).unwrap();
    // 渐近值（ln2·510 − 8）与截断修正的差在 1e-3 内：截断几何在 L_train 有限时更紧。
    let asymptotic = 2.0f64.ln() * 510.0 - 8.0;
    assert!((decay.total_reach - asymptotic).abs() < 1e-3, "{} vs {asymptotic}", decay.total_reach);
    assert_eq!(decay.slopes.len(), 8);
    // 斜率梯 m_h = 2^{−8h/8} = 2^{−h}。
    for (h, slope) in decay.slopes.iter().enumerate() {
        assert!((slope - 2.0f64.powi(-(h as i32 + 1))).abs() < 1e-15, "h={h}");
    }
    // L_train=4096 ≥ 全部 L_sat ⇒ 饱和（推论 3.1）。
    assert!(decay.tv_shift.iter().all(|&tv| tv <= 1e-3), "{:?}", decay.tv_shift);
}

#[test]
fn rope_pi_identity_and_ntk_geo_mean() {
    // PI：d'(Δ) = d(Δ/s) 精确（定理 5），拉伸恒为 s。
    let decl = declaration(json!({
        "method": "pi", "rope_theta": 10000.0, "rope_dim": 64,
        "l_train": 4096, "l_test": 32768
    }));
    let reading = evaluate_rope_extrapolation(&decl).unwrap();
    let scale = 8.0f64;
    assert!((reading.geo_mean_stretch - scale).abs() < 1e-12);
    assert_eq!(reading.geo_mean_closed_form, Some(scale));
    for point in &reading.discriminability_grid {
        let expected = discriminability(&rope_thetas(10000.0, 64).unwrap(), point.delta / scale);
        assert!((point.d_scaled - expected).abs() < 1e-12, "Δ={}", point.delta);
    }
    // NTK：几何平均拉伸 = √s（定理 4，与 d 无关）。
    let decl = declaration(json!({
        "method": "ntk", "rope_theta": 10000.0, "rope_dim": 64,
        "l_train": 4096, "l_test": 32768
    }));
    let reading = evaluate_rope_extrapolation(&decl).unwrap();
    assert!((reading.geo_mean_stretch - scale.sqrt()).abs() < 1e-12);
    assert_eq!(reading.geo_mean_closed_form, Some(scale.sqrt()));
    // NTK 端点：θ'_0 = θ_0、λ'_{last} = λ_{last}/s。
    assert!((reading.stretch_first - 1.0).abs() < 1e-12);
    assert!((reading.stretch_last - scale).abs() < 1e-12);
}

#[test]
fn discriminability_matches_hand_value() {
    // K71 §7.1：b=10000, d=64, Δ=1 ⇒ d(Δ) = 1.4718480481224778。
    let thetas = rope_thetas(10000.0, 64).unwrap();
    let value = discriminability(&thetas, 1.0);
    assert!((value - 1.4718480481224778).abs() < 1e-12, "{value}");
}

#[test]
fn zero_model_variance_is_delta_invariant() {
    // 负结果：Var(q·R(Δ)k) = d·σ⁴，与 Δ 无关。
    let variance = zero_model_score_variance(64.0, 1.0).unwrap();
    assert_eq!(variance, 64.0);
    // σ² = 2 ⇒ σ⁴ = 4 ⇒ Var = d·σ⁴ = 256。
    assert_eq!(zero_model_score_variance(64.0, 2.0).unwrap(), 64.0 * 4.0);
}

#[test]
fn yarn_endpoints_and_validation() {
    let thetas = rope_thetas(10000.0, 64).unwrap();
    let wavelengths = rope_wavelengths(&thetas);
    // γ=0（L_train 极小）⇒ 等同 PI；γ=1（L_train 极大）⇒ 等同 identity。
    let pi_like = yarn_thetas(&thetas, &wavelengths, 8.0, 1.0, 32.0, 1.0).unwrap();
    let identity = yarn_thetas(&thetas, &wavelengths, 8.0, 1.0e12, 32.0, 1.0).unwrap();
    let pi = pi_thetas(&thetas, 8.0).unwrap();
    for (a, b) in pi_like.iter().zip(pi.iter()) {
        assert!((a - b).abs() < 1e-12, "{a} vs {b}");
    }
    for (a, b) in identity.iter().zip(thetas.iter()) {
        assert!((a - b).abs() < 1e-12, "{a} vs {b}");
    }
    // β_fast ≤ β_slow ⇒ undetermined。
    match yarn_thetas(&thetas, &wavelengths, 8.0, 4096.0, 1.0, 32.0) {
        Err(ExtrapError::Undetermined(reason)) => assert!(reason.contains("beta_order"), "{reason}"),
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn honest_status_paths() {
    // d 奇 ⇒ undetermined。
    let decl = declaration(json!({
        "method": "ntk", "rope_theta": 10000.0, "rope_dim": 63,
        "l_train": 4096, "l_test": 32768
    }));
    match evaluate_rope_extrapolation(&decl) {
        Err(ExtrapError::Undetermined(reason)) => assert!(reason.contains("rope_dim_odd"), "{reason}"),
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // NTK d ≤ 2 ⇒ undetermined。
    let decl = declaration(json!({
        "method": "ntk", "rope_theta": 10000.0, "rope_dim": 2,
        "l_train": 4096, "l_test": 32768
    }));
    match evaluate_rope_extrapolation(&decl) {
        Err(ExtrapError::Undetermined(reason)) => {
            assert!(reason.contains("ntk_requires_d_gt_2"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // L_test < L_train ⇒ undetermined。
    let decl = declaration(json!({
        "method": "pi", "rope_theta": 10000.0, "rope_dim": 64,
        "l_train": 8192, "l_test": 4096
    }));
    match evaluate_rope_extrapolation(&decl) {
        Err(ExtrapError::Undetermined(reason)) => {
            assert!(reason.contains("not_extrapolation"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // 缺 rope_theta ⇒ missing。
    let decl = declaration(json!({"method": "pi", "rope_dim": 64, "l_train": 4096, "l_test": 8192}));
    match evaluate_rope_extrapolation(&decl) {
        Err(ExtrapError::Missing(reason)) => assert!(reason.contains("rope_theta"), "{reason}"),
        other => panic!("必须产出 Missing，得到 {other:?}"),
    }
    // 长度位移：零模型参照与饱和判定。
    let shift = evaluate_length_shift(&alibi_declaration()).unwrap();
    assert!((shift.null_reference.h_train - 4096.0f64.ln()).abs() < 1e-12);
    assert!((shift.null_reference.tv - 1.918080).abs() < 1e-12);
    assert!(shift.saturation_verdict.iter().all(|v| v.saturated));
    // 缺 ε ⇒ missing（不默认 1e-3）。
    let mut no_eps = alibi_declaration();
    no_eps.eps_sat = None;
    match evaluate_length_shift(&no_eps) {
        Err(ExtrapError::Missing(reason)) => assert!(reason.contains("eps_sat"), "{reason}"),
        other => panic!("必须产出 Missing，得到 {other:?}"),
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
    // 零模型三行。
    let h = scalar("length_null_entropy", &[Value::Scalar(4096.0)]);
    assert!((h - 4096.0f64.ln()).abs() < 1e-15);
    let m = scalar(
        "length_null_mass",
        &[Value::Scalar(16.0), Value::Scalar(4096.0)],
    );
    assert!((m - 17.0 / 4096.0).abs() < 1e-15);
    let tv = scalar(
        "length_tv_null",
        &[Value::Scalar(4096.0), Value::Scalar(100_000.0)],
    );
    assert!((tv - 1.918080).abs() < 1e-12);
    // 渐近半质量距离。
    let half = scalar("length_half_mass_asymptotic", &[Value::Scalar(0.5)]);
    assert!((half - (2.0f64.ln() / 0.5 - 1.0)).abs() < 1e-15);
    // PI / NTK 几何平均拉伸。
    let pi = scalar("length_geo_mean_stretch_pi", &[Value::Scalar(8.0)]);
    assert!((pi - 8.0).abs() < 1e-15);
    let ntk = scalar("length_geo_mean_stretch_ntk", &[Value::Scalar(8.0)]);
    assert!((ntk - 8.0f64.sqrt()).abs() < 1e-15);
    // 闭式与数值路径互证（定理 4：NTK 的几何平均与 d 无关）。
    let ntk_32 = evaluate_rope_extrapolation(&declaration(json!({
        "method": "ntk", "rope_theta": 10000.0, "rope_dim": 32,
        "l_train": 4096, "l_test": 32768
    })))
    .unwrap();
    assert!((ntk_32.geo_mean_stretch - 8.0f64.sqrt()).abs() < 1e-12, "{}", ntk_32.geo_mean_stretch);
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
    let shift = evaluate_length_shift(&alibi_declaration()).unwrap();
    assert_eq!(shift.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let bindings = &shift.provenance["formula_bindings"];
    assert_eq!(bindings["tv_null"].as_str(), Some("length_tv_null"));
    assert_eq!(
        bindings["null_reference.h_train"].as_str(),
        Some("length_null_entropy")
    );
    assert_eq!(
        bindings["null_reference.m_train"].as_str(),
        Some("length_null_mass")
    );
    for name in ["length_tv_null", "length_null_entropy", "length_null_mass"] {
        assert!(lib.get(name).is_some(), "绑定的公式必须可解析：{name}");
    }
    // 生产值必须逐位来自求值器。
    assert_eq!(
        shift.null_reference.h_train,
        scalar("length_null_entropy", &[Value::Scalar(4096.0)])
    );
    assert_eq!(
        shift.null_reference.h_test,
        scalar("length_null_entropy", &[Value::Scalar(100_000.0)])
    );
    assert_eq!(
        shift.null_reference.m_train,
        scalar(
            "length_null_mass",
            &[Value::Scalar(16.0), Value::Scalar(4096.0)]
        )
    );
    assert_eq!(
        shift.tv_null,
        scalar(
            "length_tv_null",
            &[Value::Scalar(4096.0), Value::Scalar(100_000.0)]
        )
    );
    // PI / NTK 的闭式几何平均按方法绑定到各自的公式。
    for (method, formula) in [("pi", "length_geo_mean_stretch_pi"), ("ntk", "length_geo_mean_stretch_ntk")] {
        let reading = evaluate_rope_extrapolation(&declaration(json!({
            "method": method, "rope_theta": 10000.0, "rope_dim": 64,
            "l_train": 4096, "l_test": 32768
        })))
        .unwrap();
        assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
        assert_eq!(
            reading.provenance["formula_bindings"]["geo_mean_closed_form"].as_str(),
            Some(formula)
        );
        assert!(lib.get(formula).is_some(), "{formula} 必须可解析");
        assert_eq!(
            reading.geo_mean_closed_form,
            Some(scalar(formula, &[Value::Scalar(8.0)]))
        );
    }
    // YaRN 无闭式 ⇒ 不绑定任何公式，也不冒充闭式值。
    let yarn = evaluate_rope_extrapolation(&declaration(json!({
        "method": "yarn", "rope_theta": 10000.0, "rope_dim": 64,
        "l_train": 4096, "l_test": 32768, "beta_fast": 32.0, "beta_slow": 1.0
    })))
    .unwrap();
    assert!(yarn.geo_mean_closed_form.is_none());
    assert!(yarn.provenance["formula_bindings"]
        .as_object()
        .unwrap()
        .is_empty());
}

#[test]
fn null_model_closed_forms_match_independent_oracles() {
    // 独立手算：ln L、(D+1)/L、2(1 − L_t/L_x)，不取自被测实现。
    for l in [1.0f64, 2.0, 4096.0, 100_000.0] {
        let got = null_entropy(l).unwrap();
        let oracle = l.ln();
        assert!((got - oracle).abs() < 1e-15, "L={l}: {got} vs {oracle}");
    }
    for (d, l) in [(0.0f64, 8.0f64), (16.0, 4096.0), (31.0, 32.0)] {
        let got = null_mass(d, l).unwrap();
        let oracle = (d + 1.0) / l;
        assert!((got - oracle).abs() < 1e-15, "D={d}, L={l}: {got} vs {oracle}");
    }
    for (l_train, l_test) in [(4096.0f64, 100_000.0f64), (8.0, 8.0), (1.0, 1024.0)] {
        let got = null_tv(l_train, l_test).unwrap();
        let oracle = 2.0 * (1.0 - l_train / l_test);
        assert!((got - oracle).abs() < 1e-15, "{l_train}/{l_test}: {got} vs {oracle}");
    }
    // 负结果量 d·σ⁴：手算，且与 K3 的未缩放 logit 方差是同一个闭式。
    for (d, sigma2) in [(64.0f64, 1.0f64), (64.0, 2.0), (32.0, 0.5)] {
        let got = zero_model_score_variance(d, sigma2).unwrap();
        let oracle = d * sigma2 * sigma2;
        assert!((got - oracle).abs() < 1e-15, "d={d}, σ²={sigma2}: {got} vs {oracle}");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    // 长度非正 / 质量窗为负 / 方差为负 ⇒ undetermined，不补 0、不默认。
    for bad in [0.0f64, -1.0] {
        assert!(matches!(
            null_entropy(bad),
            Err(ExtrapError::Undetermined(_))
        ));
        assert!(matches!(
            null_mass(16.0, bad),
            Err(ExtrapError::Undetermined(_))
        ));
        assert!(matches!(
            null_tv(bad, 4096.0),
            Err(ExtrapError::Undetermined(_))
        ));
    }
    assert!(matches!(
        null_mass(-1.0, 4096.0),
        Err(ExtrapError::Undetermined(_))
    ));
    assert!(matches!(
        zero_model_score_variance(-1.0, 1.0),
        Err(ExtrapError::Undetermined(_))
    ));
    assert!(matches!(
        zero_model_score_variance(64.0, -1.0),
        Err(ExtrapError::Undetermined(_))
    ));
    // 非有限输入：公式求值器拒绝 NaN/Inf，不冒充读数。
    assert!(matches!(
        null_entropy(f64::NAN),
        Err(ExtrapError::Undetermined(_))
    ));
    assert!(matches!(
        zero_model_score_variance(64.0, f64::INFINITY),
        Err(ExtrapError::Undetermined(_))
    ));
}
