//! K30 接入测试：闭式参照全部手算（FMM 运算量、截断误差、Barnes–Hut 误差）。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::fmm::*;

#[test]
fn fmm_laws_match_hand_values() {
    assert_eq!(direct_flops_order(100).unwrap(), 10000.0);
    assert_eq!(fmm_flops_order(100).unwrap(), 100.0);
    // (1/2)^3 = 1/8。
    assert!((truncation_error(3, 0.5).unwrap() - 0.125).abs() < 1e-15);
    assert!((barnes_hut_error(0.5).unwrap() - 0.25).abs() < 1e-15);
    match truncation_error(3, 1.5) {
        Err(FmmError::Undetermined(reason)) => {
            assert!(reason.contains("scale_ratio_not_contractive"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn evaluate_paths_are_honest() {
    let reading = evaluate_fmm(
        &serde_json::from_value(
            json!({"n": 100, "expansion_order": 3, "scale_ratio": 0.5, "opening_angle": 0.5}),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert_eq!(reading.direct_flops_order, 10000.0);
    assert_eq!(reading.fmm_flops_order, 100.0);
    assert_eq!(reading.speedup_ratio, 0.01);
    // 公式经 exp(p·log(a/r)) 求值，与 powf 数学等价但浮点舍入略异 ⇒ 用容差。
    assert!(
        (reading.truncation_error.unwrap() - 0.125).abs() < 1e-12,
        "truncation_error {:?}",
        reading.truncation_error
    );
    assert_eq!(reading.barnes_hut_error, Some(0.25));
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_fmm(
        &serde_json::from_value(
            json!({"n": 100, "expansion_order": 3, "scale_ratio": 0.5, "opening_angle": 0.5}),
        )
        .unwrap(),
    )
    .unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["direct_flops_order"].as_str(), Some("fmm_direct_flops"));
    assert_eq!(bindings["fmm_flops_order"].as_str(), Some("fmm_flops"));
    assert_eq!(bindings["speedup_ratio"].as_str(), Some("fmm_speedup_ratio"));
    assert_eq!(bindings["truncation_error"].as_str(), Some("fmm_truncation_factor"));
    assert_eq!(bindings["barnes_hut_error"].as_str(), Some("fmm_barnes_hut_error"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    for id in ["fmm_direct_flops", "fmm_flops", "fmm_speedup_ratio", "fmm_truncation_factor", "fmm_barnes_hut_error"] {
        assert!(lib.get(id).is_some(), "绑定的公式 {id} 必须可解析");
    }
    let formula_direct = match lib.eval("fmm_direct_flops", &[Value::Scalar(100.0)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("fmm_direct_flops 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.direct_flops_order, formula_direct, "生产值必须来自公式求值器");
}

#[test]
fn truncation_matches_independent_oracle() {
    // 独立手算闭式真值 (a/r)^p，不取自被测实现。
    for (p, ratio, oracle) in [(3u32, 0.5f64, 0.125f64), (2, 0.25, 0.0625), (4, 0.5, 0.0625), (1, 0.9, 0.9)] {
        let got = truncation_error(p, ratio).unwrap();
        assert!((got - oracle).abs() < 1e-12, "p={p} ratio={ratio}: got {got}, oracle {oracle}");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    assert!(matches!(truncation_error(0, 0.5), Err(FmmError::Undetermined(_))), "p=0 应 undetermined");
    assert!(matches!(truncation_error(3, 0.0), Err(FmmError::Undetermined(_))), "a/r=0 应 undetermined");
    assert!(matches!(barnes_hut_error(0.0), Err(FmmError::Undetermined(_))), "θ=0 应 undetermined");
    assert!(matches!(truncation_error(3, f64::NAN), Err(FmmError::Undetermined(_))), "NaN 应 undetermined");
}
