//! crate 级集成测试：端口往返、三态语义与零 payload 纪律。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::normdyn::{evaluate_norm_dynamics, snr_post, snr_pre, NormDynamics};
use crate::{NormdynError, SCHEMA_RESIDUAL_RECURRENCE};

fn declaration() -> NormDynamics {
    NormDynamics {
        schema: crate::SCHEMA_NORM_DYNAMICS.into(),
        recentering: Some(true),
        rescale: Some(true),
        epsilon: 0.0,
        gamma: Some(1.0),
        n_layers: Some(4),
        residual_scale: Some(vec![0.5, 0.5, 0.5, 0.5]),
        increment_variance: Some(vec![1.0, 1.0, 1.0, 1.0]),
        v0: Some(1.0),
        assumptions: Some(json!({"A1": "true", "A2": "true", "A3": "true", "A4": "true"})),
        v_max: Some(10.0),
    }
}

#[test]
fn recurrence_json_round_trip() {
    let recurrence = evaluate_norm_dynamics(&declaration()).expect("ready");
    let text = serde_json::to_string(&recurrence).expect("serialize");
    let back: crate::normdyn::ResidualRecurrence =
        serde_json::from_str(&text).expect("deserialize");
    assert_eq!(back, recurrence);
    assert_eq!(back.schema, SCHEMA_RESIDUAL_RECURRENCE);
}

#[test]
fn missing_recentering_is_missing_not_inferred() {
    let recurrence = evaluate_norm_dynamics(&NormDynamics {
        recentering: None,
        ..declaration()
    });
    match recurrence {
        Err(NormdynError::Missing(reason)) => {
            assert!(reason.contains("recentering_absent"), "{reason}");
        }
        other => panic!("缺 recentering 必须产出 Missing（不按名字补全），得到 {other:?}"),
    }
}

#[test]
fn unknown_assumption_is_undetermined_not_defaulted() {
    let recurrence = evaluate_norm_dynamics(&NormDynamics {
        assumptions: Some(json!({"A1": "true", "A2": "unknown", "A3": "true", "A4": "true"})),
        ..declaration()
    })
    .expect("ready-ish");
    assert_eq!(recurrence.status, "undetermined");
    assert_eq!(recurrence.reasons, vec!["assumption_unknown: A2 未声明"]);
}

#[test]
fn absent_v_max_leaves_explosion_depth_unproduced() {
    let recurrence = evaluate_norm_dynamics(&NormDynamics {
        v_max: None,
        ..declaration()
    })
    .expect("ready-ish");
    assert_eq!(recurrence.explosion_depth, None);
    assert!(recurrence
        .reasons
        .iter()
        .any(|r| r.contains("v_max_absent")));
}

#[test]
fn length_mismatch_is_missing() {
    let error = crate::normdyn::pre_norm_variance(1.0, &[0.5, 0.5], &[1.0]);
    match error {
        Err(NormdynError::Missing(reason)) => {
            assert!(reason.contains("length_mismatch"), "{reason}");
        }
        other => panic!("长度不一致必须产出 Missing，得到 {other:?}"),
    }
}

#[test]
fn layer_vectors_must_match_n_layers() {
    let mut d = declaration();
    d.residual_scale = Some(vec![0.5, 0.5, 0.5]);
    match evaluate_norm_dynamics(&d) {
        Err(NormdynError::Undetermined(reason)) => {
            assert!(reason.contains("residual_scale_length_mismatch"), "{reason}");
        }
        other => panic!("c_l 长度不符必须 undetermined，得到 {other:?}"),
    }

    let mut d = declaration();
    d.increment_variance = Some(vec![1.0; 3]);
    match evaluate_norm_dynamics(&d) {
        Err(NormdynError::Undetermined(reason)) => {
            assert!(reason.contains("increment_variance_length_mismatch"), "{reason}");
        }
        other => panic!("f_l² 长度不符必须 undetermined，得到 {other:?}"),
    }

    let mut d = declaration();
    d.n_layers = Some(0);
    match evaluate_norm_dynamics(&d) {
        Err(NormdynError::Undetermined(reason)) => {
            assert!(reason.contains("n_layers_zero"), "{reason}");
        }
        other => panic!("L=0 必须 undetermined，得到 {other:?}"),
    }
}

#[test]
fn json_fixture_is_accepted() {
    let value = json!({
        "schema": "atlas.norm_dynamics/1",
        "recentering": true,
        "rescale": true,
        "epsilon": 0.0,
        "gamma": 1.0,
        "n_layers": 2,
        "residual_scale": [0.5, 0.5],
        "increment_variance": [1.0, 1.0],
        "v0": 1.0,
        "assumptions": {"A1": "true", "A2": "true", "A3": "true", "A4": "true"},
        "v_max": 5.0
    });
    let declaration: NormDynamics = serde_json::from_value(value).expect("deserialize");
    let recurrence = evaluate_norm_dynamics(&declaration).expect("ready");
    // v_L = 1 + 2·0.25 = 1.5
    assert!((recurrence.final_variance.unwrap() - 1.5).abs() < 1e-12);
    assert_eq!(recurrence.variance_trajectory, vec![1.0, 1.25, 1.5]);
}

fn formula_scalar(name: &str, args: &[Value]) -> f64 {
    let lib = library();
    assert!(lib.get(name).is_some(), "绑定的公式 {name} 必须可解析");
    match lib.eval(name, args).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let recurrence = evaluate_norm_dynamics(&declaration()).expect("ready");
    let bindings = &recurrence.provenance["formula_bindings"];
    assert_eq!(bindings["relative_increment"].as_str(), Some("norm_relative_increment"));
    assert_eq!(bindings["snr"].as_str(), Some("norm_final_snr"));
    assert_eq!(bindings["scale_invariance_bound"].as_str(), Some("norm_scale_deviation_bound"));
    assert_eq!(recurrence.provenance["evaluator"].as_str(), Some("atlas_formula"));
    // declaration()：v_L=2, v0=1, 末层 c²f²=0.25, γ=1, ε=0, s²=1。
    assert_eq!(
        recurrence.relative_increment,
        Some(formula_scalar("norm_relative_increment", &[Value::Scalar(2.0), Value::Scalar(1.0)]))
    );
    assert_eq!(
        recurrence.snr,
        Some(formula_scalar("norm_final_snr", &[Value::Scalar(2.0), Value::Scalar(0.25)]))
    );
    assert_eq!(
        recurrence.scale_invariance_bound,
        Some(formula_scalar(
            "norm_scale_deviation_bound",
            &[Value::Scalar(1.0), Value::Scalar(1.0), Value::Scalar(0.0)]
        ))
    );
}

#[test]
fn snr_closed_forms_match_independent_oracle() {
    // 独立手算：snr_pre = l + v0/c2f2，snr_post = 1/c2f2。
    for (l, v0, c2f2) in [(4.0, 1.0, 0.25), (0.0, 2.0, 0.5), (3.0, 0.5, 2.0)] {
        let oracle = l + v0 / c2f2;
        assert!((snr_pre(l, v0, c2f2).unwrap() - oracle).abs() < 1e-12, "l={l}");
    }
    for c2f2 in [0.25, 0.5, 2.0] {
        assert!((snr_post(c2f2).unwrap() - 1.0 / c2f2).abs() < 1e-12, "c²f²={c2f2}");
    }
}

#[test]
fn recurrence_quantities_match_independent_oracle() {
    // γ=2, ε=0, s²=1 ⇒ 尺度偏差界 |1 − sqrt(1/4)| = 0.5；v_L=2, v0=1, 末层 c²f²=0.25。
    let decl = NormDynamics { gamma: Some(2.0), ..declaration() };
    let r = evaluate_norm_dynamics(&decl).expect("ready");
    let v_final = 1.0 + 4.0 * (0.5 * 0.5 * 1.0); // 独立手算递推终值 = 2
    assert!((r.relative_increment.unwrap() - (v_final - 1.0) / 1.0).abs() < 1e-12);
    assert!((r.snr.unwrap() - v_final / (v_final - 0.25)).abs() < 1e-12);
    let scale_oracle = (1.0 - (1.0_f64 / (2.0 * 2.0)).sqrt()).abs();
    assert!((r.scale_invariance_bound.unwrap() - scale_oracle).abs() < 1e-12);
    assert!((r.scale_invariance_bound.unwrap() - 0.5).abs() < 1e-12);
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    // c²f² ≤ 0 ⇒ 信噪比无定义（missing）。
    assert!(matches!(snr_pre(4.0, 1.0, 0.0), Err(NormdynError::Missing(_))));
    assert!(matches!(snr_post(0.0), Err(NormdynError::Missing(_))));
    assert!(matches!(snr_post(-1.0), Err(NormdynError::Missing(_))));
    // γ ≤ 0 ⇒ 尺度偏差界无定义，读数不产出、status undetermined（保留递推）。
    let decl = NormDynamics { gamma: Some(0.0), ..declaration() };
    let r = evaluate_norm_dynamics(&decl).expect("ready-ish");
    assert_eq!(r.scale_invariance_bound, None);
    assert_eq!(r.status, "undetermined");
    assert!(r.reasons.iter().any(|x| x.contains("gamma_invalid")));
    assert!(r.final_variance.is_some());
}
