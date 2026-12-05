//! K25 接入测试：闭式参照全部手算（von Neumann、CFL、Lax 等价），独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::pdestab::*;

fn approx(actual: f64, expected: f64, tol: f64) {
    let scale = expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= tol * scale,
        "expected {expected}, got {actual} (tol {tol}, scale {scale})"
    );
}

#[test]
fn cfl_matches_hand_value() {
    approx(cfl_number(1.0, 0.01, 0.1).unwrap(), 0.1, 1e-12);
    match cfl_number(1.0, 0.01, 0.0) {
        Err(PdeStabError::Undetermined(reason)) => {
            assert!(reason.contains("dx_invalid"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn evaluate_paths_are_honest() {
    let reading = evaluate_pdestab(
        &serde_json::from_value(
            json!({"amplification_max": 1.0, "wave_speed": 1.0, "dt": 0.01, "dx": 0.1,
                   "consistent": true}),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert_eq!(reading.von_neumann_stable, true);
    approx(reading.cfl_number.expect("cfl_number"), 0.1, 1e-12);
    assert_eq!(reading.cfl_satisfied, Some(true));
    assert_eq!(reading.convergent, Some(true));

    let reading = evaluate_pdestab(
        &serde_json::from_value(json!({"amplification_max": 1.5})).unwrap(),
    )
    .unwrap();
    assert_eq!(reading.status, "undetermined", "{reading:#?}");
    assert_eq!(reading.convergent, None);

    let reading = evaluate_pdestab(
        &serde_json::from_value(
            json!({"amplification_max": 1.0, "wave_speed": 1.0, "dt": 0.2, "dx": 0.1}),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(reading.cfl_satisfied, Some(false));
    assert_eq!(reading.status, "undetermined", "{reading:#?}");
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_pdestab(
        &serde_json::from_value(
            json!({"amplification_max": 1.0, "wave_speed": 2.0, "dt": 0.5, "dx": 4.0}),
        )
        .unwrap(),
    )
    .unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["cfl_number"].as_str(), Some("pde_cfl"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("pde_cfl").is_some(), "绑定的公式必须可解析");
    let formula_cfl = match lib
        .eval(
            "pde_cfl",
            &[Value::Scalar(2.0), Value::Scalar(0.5), Value::Scalar(4.0)],
        )
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("pde_cfl 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.cfl_number, Some(formula_cfl), "生产值必须来自公式求值器");
    // amplification_max 是输入回显，不是算出来的量。
    assert_eq!(reading.amplification_max, 1.0);
}

#[test]
fn cfl_matches_independent_oracle_across_parameters() {
    // 手算 c·Δt/Δx，不取自被测实现。
    for (c, dt, dx, expect) in [
        (1.0f64, 0.01f64, 0.1f64, 0.1f64),
        (2.0, 0.5, 4.0, 0.25),
        (0.0, 0.1, 1.0, 0.0),
        (3.0, 0.25, 0.5, 1.5),
        (10.0, 0.02, 0.4, 0.5),
    ] {
        approx(cfl_number(c, dt, dx).unwrap(), expect, 1e-12);
        let reading = evaluate_pdestab(
            &serde_json::from_value(
                json!({"amplification_max": 0.5, "wave_speed": c, "dt": dt, "dx": dx}),
            )
            .unwrap(),
        )
        .unwrap();
        approx(reading.cfl_number.unwrap(), expect, 1e-12);
        assert_eq!(reading.cfl_satisfied, Some(expect <= 1.0));
        assert_eq!(reading.von_neumann_stable, true);
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    // Δx = 0 / Δt = 0 / 负波速：定义域外。
    for (c, dt, dx, tag) in [
        (1.0f64, 0.01f64, 0.0f64, "dx_invalid"),
        (1.0, 0.0, 0.1, "dt_invalid"),
        (-1.0, 0.01, 0.1, "wave_speed_invalid"),
    ] {
        let err = cfl_number(c, dt, dx).unwrap_err();
        assert!(matches!(err, PdeStabError::Undetermined(_)), "{err:?}");
        assert!(err.reason().contains(tag), "{err:?}");
    }
    // 非有限输入不得被兜底成数。
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            cfl_number(bad, 0.01, 0.1),
            Err(PdeStabError::Undetermined(_))
        ));
        assert!(matches!(
            cfl_number(1.0, bad, 0.1),
            Err(PdeStabError::Undetermined(_))
        ));
        assert!(matches!(
            cfl_number(1.0, 0.01, bad),
            Err(PdeStabError::Undetermined(_))
        ));
    }
    // 负放大因子 ⇒ 顶层 Undetermined；缺 CFL 参数 ⇒ 不猜 cfl_number。
    let err = evaluate_pdestab(
        &serde_json::from_value(json!({"amplification_max": -0.5})).unwrap(),
    )
    .unwrap_err();
    assert!(matches!(err, PdeStabError::Undetermined(_)), "{err:?}");
    let reading = evaluate_pdestab(
        &serde_json::from_value(json!({"amplification_max": 0.5})).unwrap(),
    )
    .unwrap();
    assert_eq!(reading.cfl_number, None);
    assert_eq!(reading.cfl_satisfied, None);
}

/// 放大因子是**显式不迁**的输入回显：provenance 标 independent_reference，且库内行本身是恒等。
#[test]
fn amplification_max_is_declared_input_echo_not_formula_evaluated() {
    let reading = evaluate_pdestab(
        &serde_json::from_value(
            json!({"amplification_max": 0.75, "wave_speed": 1.0, "dt": 0.1, "dx": 1.0}),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(reading.amplification_max, 0.75, "回显输入，不重算");
    assert_eq!(reading.provenance["source"].as_str(), Some("declared_inputs"));
    let label = &reading.provenance["declared_not_formula"]["amplification_max"];
    assert_eq!(label["kind"].as_str(), Some("independent_reference"), "{label:?}");
    assert_eq!(label["subkind"].as_str(), Some("input_echo"), "{label:?}");
    assert!(
        reading.provenance["formula_bindings"]
            .get("amplification_max")
            .is_none(),
        "输入回显不得冒充公式绑定"
    );

    // 对照：库内登记行本身就是恒等（输入 → 自身），没有独立算术可迁。
    let lib = library();
    for value in [0.0f64, 0.5, 1.0, 2.5] {
        let formula = match lib
            .eval("pde_amplification_bound", &[Value::Scalar(value)])
            .unwrap()
            .unwrap()
        {
            Value::Scalar(v) => v,
            other => panic!("pde_amplification_bound 应返回标量，得到 {other:?}"),
        };
        assert_eq!(formula, value, "库内登记行是恒等：{value}");
        let reading = evaluate_pdestab(
            &serde_json::from_value(json!({"amplification_max": value})).unwrap(),
        )
        .unwrap();
        assert_eq!(reading.amplification_max, value);
        assert_eq!(reading.von_neumann_stable, value <= 1.0);
    }
}
