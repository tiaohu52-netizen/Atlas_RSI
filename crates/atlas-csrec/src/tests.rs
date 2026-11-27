//! K32 接入测试：闭式参照全部手算（Elad–Bruckstein 界、Candès RIP 阈值），独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::csrec::*;

fn request(body: serde_json::Value) -> CsRecRequest {
    serde_json::from_value(body).expect("deserialize request")
}

#[test]
fn mutual_coherence_matches_hand_value() {
    // 两列 (1,0) 与 (0.6,0.8)（均已单位化）⇒ μ = |0.6| = 0.6。
    let mu = mutual_coherence(&[vec![1.0, 0.6], vec![0.0, 0.8]]).unwrap();
    assert!((mu - 0.6).abs() < 1e-15, "{mu}");
    // 正交列 ⇒ μ = 0。
    let mu = mutual_coherence(&[vec![1.0, 0.0], vec![0.0, 1.0]]).unwrap();
    assert!(mu.abs() < 1e-15, "{mu}");
    // 单列 ⇒ 互相干无定义。
    match mutual_coherence(&[vec![1.0]]) {
        Err(CsRecError::Undetermined(reason)) => {
            assert!(reason.contains("too_few_columns"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // 零列 ⇒ 无定义。
    match mutual_coherence(&[vec![0.0, 0.0], vec![1.0, 0.0]]) {
        Err(CsRecError::Undetermined(reason)) => {
            assert!(reason.contains("zero_column"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn uniqueness_bound_and_rip_threshold_match_hand_values() {
    // (1 + 1/0.6)/2 = 4/3。
    let bound = l0_uniqueness_bound(0.6).unwrap();
    assert!((bound - 4.0 / 3.0).abs() < 1e-15, "{bound}");
    // √2 − 1。
    assert!((rip_l1_threshold().unwrap() - 0.4142135623730951).abs() < 1e-15);
    // μ = 0 ⇒ 无界（不可表示）。
    match l0_uniqueness_bound(0.0) {
        Err(CsRecError::Undetermined(reason)) => {
            assert!(reason.contains("mutual_coherence_zero"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn evaluate_paths_are_honest() {
    // 全字段 ⇒ ready；k=1 < 4/3 ⇒ 唯一可恢复。
    let reading = evaluate_csrec(&request(json!({
        "matrix": [[1.0, 0.6], [0.0, 0.8]],
        "k": 1, "delta_2k": 0.3
    })))
    .unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert!((reading.mutual_coherence - 0.6).abs() < 1e-15);
    assert!((reading.l0_uniqueness_bound.unwrap() - 4.0 / 3.0).abs() < 1e-15);
    assert_eq!(reading.l0_recoverable, Some(true));
    assert_eq!(reading.rip_l1_sufficient, Some(true));
    assert_eq!(reading.rip_source, "declared");
    assert!((reading.rip_l1_threshold - 0.4142135623730951).abs() < 1e-15);

    // k=2 ≥ 4/3 ⇒ 不保证唯一。
    let reading = evaluate_csrec(&request(json!({
        "matrix": [[1.0, 0.6], [0.0, 0.8]], "k": 2
    })))
    .unwrap();
    assert_eq!(reading.l0_recoverable, Some(false), "{reading:#?}");
    assert!(reading.rip_l1_sufficient.is_none());

    // 正交列 ⇒ 唯一性界为 None（不可表示），状态仍 ready。
    let reading = evaluate_csrec(&request(json!({
        "matrix": [[1.0, 0.0], [0.0, 1.0]], "k": 1
    })))
    .unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert!(reading.l0_uniqueness_bound.is_none());
    assert!(reading.l0_recoverable.is_none());

    // 请求计算 RIP ⇒ undetermined。
    let reading = evaluate_csrec(&request(json!({
        "matrix": [[1.0, 0.6], [0.0, 0.8]], "compute_rip": true
    })))
    .unwrap();
    assert_eq!(reading.status, "undetermined", "{reading:#?}");
    assert!(reading.reason.unwrap().contains("rip_combinatorial"));
    assert_eq!(reading.rip_source, "undetermined_combinatorial");

    // 请求 Donoho–Tanner ⇒ undetermined（未登记）。
    let reading = evaluate_csrec(&request(json!({
        "matrix": [[1.0, 0.6], [0.0, 0.8]], "request_dt": true
    })))
    .unwrap();
    assert_eq!(reading.status, "undetermined", "{reading:#?}");
    assert!(reading
        .reason
        .unwrap()
        .contains("dt_phase_transition_not_registered"));

    // 负 δ_2k ⇒ undetermined。
    match evaluate_csrec(&request(json!({
        "matrix": [[1.0, 0.6], [0.0, 0.8]], "delta_2k": -0.1
    }))) {
        Err(CsRecError::Undetermined(reason)) => {
            assert!(reason.contains("delta_invalid"), "{reason}")
        }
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
    let bound = scalar("csrec_l0_uniqueness_bound", &[Value::Scalar(0.6)]);
    assert!((bound - 4.0 / 3.0).abs() < 1e-15, "{bound}");
    let threshold = scalar("csrec_rip_l1_threshold", &[]);
    assert!((threshold - 0.4142135623730951).abs() < 1e-15, "{threshold}");
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_csrec(&request(json!({
        "matrix": [[1.0, 0.6], [0.0, 0.8]], "k": 1, "delta_2k": 0.3
    })))
    .unwrap();
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(
        bindings["l0_uniqueness_bound"].as_str(),
        Some("csrec_l0_uniqueness_bound")
    );
    assert_eq!(
        bindings["rip_l1_threshold"].as_str(),
        Some("csrec_rip_l1_threshold")
    );
    let lib = library();
    for name in ["csrec_l0_uniqueness_bound", "csrec_rip_l1_threshold"] {
        assert!(lib.get(name).is_some(), "绑定的公式必须可解析：{name}");
    }
    // 生产值必须逐位来自求值器，而不是另一份手写算式。
    let formula_bound = match lib
        .eval("csrec_l0_uniqueness_bound", &[Value::Scalar(0.6)])
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("csrec_l0_uniqueness_bound 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.l0_uniqueness_bound, Some(formula_bound));
    let formula_threshold = match lib.eval("csrec_rip_l1_threshold", &[]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("csrec_rip_l1_threshold 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.rip_l1_threshold, formula_threshold);
}

#[test]
fn uniqueness_bound_matches_independent_oracle_across_coherences() {
    // 独立手算闭式真值 (1 + 1/μ)/2，不取自被测实现。
    for mu in [0.1f64, 0.25, 0.5, 0.6, 0.9, 1.0] {
        let bound = l0_uniqueness_bound(mu).unwrap();
        let oracle = (1.0 + 1.0 / mu) / 2.0;
        assert!((bound - oracle).abs() < 1e-15, "μ={mu}: {bound} vs {oracle}");
    }
    // 阈值是 Candès 常数 √2−1（手算）。
    let oracle = 2.0f64.sqrt() - 1.0;
    assert!((rip_l1_threshold().unwrap() - oracle).abs() < 1e-15);
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    for bad in [0.0f64, -0.1, f64::NAN, f64::INFINITY] {
        let err = l0_uniqueness_bound(bad).unwrap_err();
        assert!(
            matches!(err, CsRecError::Undetermined(_)),
            "μ={bad} 应 undetermined，得 {err:?}"
        );
    }
    // 缺事实（列数不足 / 零列）⇒ undetermined，不补 0。
    for bad_matrix in [
        json!({"matrix": [[1.0]]}),
        json!({"matrix": [[0.0, 0.0], [1.0, 0.0]]}),
        json!({"matrix": []}),
    ] {
        let err = evaluate_csrec(&request(bad_matrix.clone())).unwrap_err();
        assert!(
            matches!(err, CsRecError::Undetermined(_)),
            "{bad_matrix} 应 undetermined，得 {err:?}"
        );
    }
    // 正交列：唯一性界不可表示 ⇒ None，但状态仍 ready（登记过的诚实边界）。
    let reading = evaluate_csrec(&request(json!({
        "matrix": [[1.0, 0.0], [0.0, 1.0]], "k": 1
    })))
    .unwrap();
    assert_eq!(reading.status, "ready");
    assert!(reading.l0_uniqueness_bound.is_none());
    assert!(reading.l0_recoverable.is_none());
}
