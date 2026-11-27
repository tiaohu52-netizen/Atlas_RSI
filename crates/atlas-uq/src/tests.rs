//! K28 接入测试：闭式参照取自 K28 demo 的实测对照表（`run_output_closed_form.txt`），
//! 独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::uq::*;

fn uniform_inputs(names: &[&str]) -> Vec<InputDecl> {
    names
        .iter()
        .map(|name| InputDecl {
            name: (*name).into(),
            family: "uniform".into(),
            lo: -1.0,
            hi: 1.0,
        })
        .collect()
}

/// `f = x1² + x2³`（K28 demo 的闭式对照函数）。
fn poly_x2_x3() -> Polynomial {
    Polynomial {
        terms: vec![(vec![2, 0], 1.0), (vec![0, 3], 1.0)],
    }
}

#[test]
fn pce_matches_closed_form_for_polynomial_reference() {
    let request = PceRequest {
        function: poly_x2_x3(),
        inputs: uniform_inputs(&["x1", "x2"]),
        degree: 3,
        quadrature_nodes: 8,
        zero_tol: 1e-12,
    };
    let pce = evaluate_pce(&request).unwrap();
    assert_eq!(pce.status, "ready", "{pce:#?}");
    // V = 73/315（demo 实测逐位一致）。
    assert!((pce.variance - 73.0 / 315.0).abs() < 1e-12, "{}", pce.variance);
    // c_0 = E[f] = E[x1²] + E[x2³] = 1/3 + 0。
    let c0 = pce
        .coefficients
        .iter()
        .find(|c| c.multi_index == vec![0, 0])
        .unwrap()
        .value;
    assert!((c0 - 1.0 / 3.0).abs() < 1e-12, "{c0}");
}

#[test]
fn pce_truncation_matches_closed_form() {
    // p=2：捕获 x1² 与 x2³ 的线性投影；残差 4/175，占比 36/365 = 0.09863。
    let request = PceRequest {
        function: poly_x2_x3(),
        inputs: uniform_inputs(&["x1", "x2"]),
        degree: 2,
        quadrature_nodes: 8,
        zero_tol: 1e-12,
    };
    let pce = evaluate_pce(&request).unwrap();
    // 已捕获方差 = V − 4/175。
    let captured = 73.0 / 315.0 - 4.0 / 175.0;
    let captured_actual: f64 = pce
        .coefficients
        .iter()
        .filter(|c| c.multi_index.iter().any(|&v| v > 0))
        .map(|c| c.value * c.value)
        .sum();
    assert!((captured_actual - captured).abs() < 1e-12, "{captured_actual} vs {captured}");
}

#[test]
fn sobol_matches_closed_form_for_polynomial_reference() {
    let request = SobolRequest {
        pce: None,
        function: Some(poly_x2_x3()),
        inputs: uniform_inputs(&["x1", "x2"]),
        degree: Some(3),
        quadrature_nodes: Some(8),
        zero_tol: 1e-12,
    };
    let sobol = evaluate_sobol(&request).unwrap();
    assert_eq!(sobol.status, "ready", "{sobol:#?}");
    assert!((sobol.variance - 73.0 / 315.0).abs() < 1e-12);
    // S1 = 28/73，S2 = 45/73（加性函数 ⇒ 总效应 = 主效应）。
    assert!((sobol.s_main[0].value - 28.0 / 73.0).abs() < 1e-12, "{}", sobol.s_main[0].value);
    assert!((sobol.s_main[1].value - 45.0 / 73.0).abs() < 1e-12, "{}", sobol.s_main[1].value);
    assert!((sobol.s_total[0].value - 28.0 / 73.0).abs() < 1e-12);
    assert!((sobol.s_total[1].value - 45.0 / 73.0).abs() < 1e-12);
    // 无交互项（加性函数）：数值残留 < 1e-12。
    assert!(
        sobol.s_interaction.iter().all(|s| s.value.abs() < 1e-12),
        "{:?}",
        sobol.s_interaction
    );
    // 恒等式自检：Σ_u S_u = 1。
    assert!((sobol.sum_check - 1.0).abs() < 1e-12, "{}", sobol.sum_check);
}

#[test]
fn sobol_detects_interaction() {
    // f = x1·x2（纯交互）：S1 = S2 = 0，S12 = 1。
    let request = SobolRequest {
        pce: None,
        function: Some(Polynomial {
            terms: vec![(vec![1, 1], 1.0)],
        }),
        inputs: uniform_inputs(&["x1", "x2"]),
        degree: Some(2),
        quadrature_nodes: Some(8),
        zero_tol: 1e-12,
    };
    let sobol = evaluate_sobol(&request).unwrap();
    assert!(sobol.s_main.iter().all(|s| s.value.abs() < 1e-12), "{:?}", sobol.s_main);
    assert_eq!(sobol.s_interaction.len(), 1);
    assert!((sobol.s_interaction[0].value - 1.0).abs() < 1e-12);
    assert!((sobol.s_total[0].value - 1.0).abs() < 1e-12);
}

#[test]
fn morris_matches_closed_form_references() {
    // f = x1 + x2 ⇒ EE = 1 恒成立 ⇒ μ* = 1, σ = 0。
    let request = MorrisRequest {
        function: Polynomial {
            terms: vec![(vec![1, 0], 1.0), (vec![0, 1], 1.0)],
        },
        inputs: uniform_inputs(&["x1", "x2"]),
        delta: 0.5,
        n_base_points: 16,
        seed: 20261107,
    };
    let morris = evaluate_morris(&request).unwrap();
    assert_eq!(morris.status, "ready", "{morris:#?}");
    for entry in &morris.mu_star {
        assert!((entry.value - 1.0).abs() < 1e-12, "{entry:?}");
    }
    for entry in &morris.sigma {
        assert!(entry.value.abs() < 1e-12, "{entry:?}");
    }

    // f = x1·x2 ⇒ EE = x2 ~ U[-1,1] ⇒ μ* = 1/2, σ = 1/√3。
    let request = MorrisRequest {
        function: Polynomial {
            terms: vec![(vec![1, 1], 1.0)],
        },
        inputs: uniform_inputs(&["x1", "x2"]),
        delta: 0.5,
        n_base_points: 16384,
        seed: 20261107,
    };
    let morris = evaluate_morris(&request).unwrap();
    for entry in &morris.mu_star {
        assert!((entry.value - 0.5).abs() < 5e-3, "{entry:?}");
    }
    for entry in &morris.sigma {
        assert!((entry.value - 1.0 / 3.0f64.sqrt()).abs() < 5e-3, "{entry:?}");
    }

    // f = x1² + x2² ⇒ EE = 2x1 + Δ ⇒ μ* = 17/16, σ = 2/√3。
    let request = MorrisRequest {
        function: Polynomial {
            terms: vec![(vec![2, 0], 1.0), (vec![0, 2], 1.0)],
        },
        inputs: uniform_inputs(&["x1", "x2"]),
        delta: 0.5,
        n_base_points: 16384,
        seed: 20261107,
    };
    let morris = evaluate_morris(&request).unwrap();
    // |2x+0.5| 的分布方差大 ⇒ 抽样噪声比 μ*=0.5 的情形更宽。
    for entry in &morris.mu_star {
        assert!((entry.value - 17.0 / 16.0).abs() < 1.5e-2, "{entry:?}");
    }
    for entry in &morris.sigma {
        assert!((entry.value - 2.0 / 3.0f64.sqrt()).abs() < 1.5e-2, "{entry:?}");
    }
}

#[test]
fn honest_boundaries() {
    // 非均匀分布族 ⇒ undetermined（不硬编码）。
    let request = PceRequest {
        function: poly_x2_x3(),
        inputs: vec![InputDecl {
            name: "x1".into(),
            family: "gaussian".into(),
            lo: -1.0,
            hi: 1.0,
        }],
        degree: 2,
        quadrature_nodes: 8,
        zero_tol: 1e-12,
    };
    match evaluate_pce(&request) {
        Err(UqError::Undetermined(reason)) => {
            assert!(reason.contains("distribution_family_unsupported"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // 零方差 ⇒ undetermined。
    let request = PceRequest {
        function: Polynomial {
            terms: vec![(vec![0, 0], 1.0)],
        },
        inputs: uniform_inputs(&["x1", "x2"]),
        degree: 2,
        quadrature_nodes: 8,
        zero_tol: 1e-12,
    };
    match evaluate_pce(&request) {
        Err(UqError::Undetermined(reason)) => assert!(reason.contains("vanishing_variance"), "{reason}"),
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // 缺 PCE 与多项式 ⇒ missing。
    let request = SobolRequest {
        pce: None,
        function: None,
        inputs: uniform_inputs(&["x1"]),
        degree: None,
        quadrature_nodes: None,
        zero_tol: 1e-12,
    };
    match evaluate_sobol(&request) {
        Err(UqError::Missing(reason)) => assert!(reason.contains("pce/function"), "{reason}"),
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
    // pce_variance = Σ_α c_α² − c_0²（coeffs 含 c_0；Parseval）。
    let coeffs = vec![
        1.0 / 3.0f64,          // c_0 = E[x1^2]
        2.0 * 5.0f64.sqrt() / 15.0, // c_{(2,0)}
        3.0f64.sqrt() / 5.0,   // c_{(0,1)}
        2.0 * 7.0f64.sqrt() / 35.0, // c_{(0,3)}
    ];
    let variance = scalar(
        "pce_variance",
        &[
            Value::Vector(coeffs.clone()),
            Value::Scalar(1.0 / 3.0),
        ],
    );
    assert!((variance - 73.0 / 315.0).abs() < 1e-12, "{variance}");
    // sobol_share。
    let share = scalar(
        "sobol_share",
        &[Value::Scalar(28.0), Value::Scalar(73.0)],
    );
    assert!((share - 28.0 / 73.0).abs() < 1e-15, "{share}");
    // morris_mu_star / morris_sigma（总体标准差）。
    let mu = scalar("morris_mu_star", &[Value::Vector(vec![1.0, -1.0, 1.0])]);
    assert!((mu - 1.0).abs() < 1e-15, "{mu}");
    // [1,−1,1] 的总体标准差 = sqrt(1 − (1/3)²) = sqrt(8/9)。
    let sigma = scalar("morris_sigma", &[Value::Vector(vec![1.0, -1.0, 1.0])]);
    assert!((sigma - (8.0f64 / 9.0).sqrt()).abs() < 1e-15, "{sigma}");
    // pce_truncation_residual。
    let residual = scalar(
        "pce_truncation_residual",
        &[Value::Scalar(73.0 / 315.0 - 4.0 / 175.0), Value::Scalar(73.0 / 315.0)],
    );
    assert!((residual - 4.0 / 175.0).abs() < 1e-15, "{residual}");
}

#[test]
fn grades_are_data() {
    assert_eq!(
        grade("pce_coefficients").unwrap().0,
        "computable_from_KA0_KA1"
    );
    let model = grade("model_observable_uq").unwrap();
    assert_eq!(model.0, "needs_backend");
    assert_eq!(model.1, Some("L2"));
    assert!(grade("not_a_term").is_none());
}
