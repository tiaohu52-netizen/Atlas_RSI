//! K28 接入测试：闭式参照取自 K28 demo 的实测对照表（`run_output_closed_form.txt`），
//! 独立于被测实现。

use atlas_formula::{library, Value};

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

#[test]
fn truncation_residual_is_the_dropped_variance_not_a_constant() {
    // p=2：保留集 |α| ≤ 2 丢掉 (0,3) 项 ⇒ 残差 = c_{(0,3)}² = 4/175，占比 36/365。
    let request = PceRequest {
        function: poly_x2_x3(),
        inputs: uniform_inputs(&["x1", "x2"]),
        degree: 2,
        quadrature_nodes: 8,
        zero_tol: 1e-12,
    };
    let pce = evaluate_pce(&request).unwrap();
    assert!(
        (pce.truncation.residual - 4.0 / 175.0).abs() < 1e-12,
        "p=2 的截断残差应是丢掉的 (0,3) 项方差 4/175，得到 {}",
        pce.truncation.residual
    );
    assert!(
        (pce.truncation.residual_share - 36.0 / 365.0).abs() < 1e-12,
        "残差占比应是 (4/175)/(73/315) = 36/365，得到 {}",
        pce.truncation.residual_share
    );
}

#[test]
fn truncation_residual_tracks_the_truncation_degree() {
    // p=1：丢掉 (2,0) 与 (0,3) ⇒ 残差 = 4/45 + 4/175 = 176/1575，占比 176/365。
    let request = PceRequest {
        function: poly_x2_x3(),
        inputs: uniform_inputs(&["x1", "x2"]),
        degree: 1,
        quadrature_nodes: 8,
        zero_tol: 1e-12,
    };
    let pce = evaluate_pce(&request).unwrap();
    assert!(
        (pce.truncation.residual - 176.0 / 1575.0).abs() < 1e-12,
        "p=1 的截断残差应是 176/1575，得到 {}",
        pce.truncation.residual
    );
    assert!(
        (pce.truncation.residual_share - 176.0 / 365.0).abs() < 1e-12,
        "残差占比应是 176/365，得到 {}",
        pce.truncation.residual_share
    );
}

#[test]
fn a_complete_expansion_has_exactly_zero_truncation_residual() {
    // p=3 ≥ deg(f)=3：保留集 = 完整展开 ⇒ 没有被丢掉的正交补项 ⇒ 残差恰为 0。
    let request = PceRequest {
        function: poly_x2_x3(),
        inputs: uniform_inputs(&["x1", "x2"]),
        degree: 3,
        quadrature_nodes: 8,
        zero_tol: 1e-12,
    };
    let pce = evaluate_pce(&request).unwrap();
    assert_eq!(pce.truncation.residual, 0.0);
    assert_eq!(pce.truncation.residual_share, 0.0);
    assert_eq!(pce.truncation.captured, pce.variance);
}

#[test]
fn truncation_residual_agrees_with_the_closed_form_formula() {
    // 公式行 pce_truncation_residual(captured, total) = total − captured。
    let request = PceRequest {
        function: poly_x2_x3(),
        inputs: uniform_inputs(&["x1", "x2"]),
        degree: 2,
        quadrature_nodes: 8,
        zero_tol: 1e-12,
    };
    let pce = evaluate_pce(&request).unwrap();
    let lib = library();
    let residual = match lib
        .eval(
            "pce_truncation_residual",
            &[
                Value::Scalar(pce.truncation.captured),
                Value::Scalar(73.0 / 315.0),
            ],
        )
        .unwrap()
        .unwrap()
    {
        Value::Scalar(value) => value,
        other => panic!("pce_truncation_residual 应返回标量，得到 {other:?}"),
    };
    assert!(
        (residual - pce.truncation.residual).abs() < 1e-12,
        "公式行 {} 与求值器 {} 不一致",
        residual,
        pce.truncation.residual
    );
}

// ===== W92：公式库委派契约 =====
//
// 这几条测试要回答的问题不是「数值对不对」（那由上面的闭式参照测试管），而是
// 「这个字到底从哪来」：每条读数的**位型**必须等于同一实参经 `atlas_compute::eval_scalar`
// 取回的值，且 `provenance.formula_eval` 必须留下点名该登记行的回执。把生产路径改回
// 手写算术（或短路 eval 入口）时这些断言会红。

/// 用公共执行切片取公式值：契约测试的独立参照（不经过被测实现）。
fn formula(name: &str, args: &[Value]) -> f64 {
    atlas_compute::eval_scalar(name, args).unwrap_or_else(|error| panic!("{name}: {error}"))
}

fn same_bits(left: f64, right: f64, context: &str) {
    assert_eq!(
        left.to_bits(),
        right.to_bits(),
        "{context}: 读数 {left:?} 与公式行 {right:?} 位型不同"
    );
}

/// 读数的来源回执：路径必须点名公共执行切片。
fn receipts_of(provenance: &serde_json::Value) -> &serde_json::Value {
    let receipts = &provenance["formula_eval"];
    assert_eq!(
        receipts["path"],
        "atlas_compute::eval_scalar",
        "formula_eval 必须点名公共执行切片，得到 {receipts}"
    );
    receipts
}

fn readings_of(receipts: &serde_json::Value) -> Vec<(String, String, String)> {
    receipts["calls"]
        .as_array()
        .unwrap_or_else(|| panic!("回执缺 calls: {receipts}"))
        .iter()
        .map(|call| {
            (
                call["reading"].as_str().unwrap_or_default().to_string(),
                call["formula"].as_str().unwrap_or_default().to_string(),
                call["value_bits"].as_str().unwrap_or_default().to_string(),
            )
        })
        .collect()
}

#[test]
fn pce_readings_come_from_the_formula_library() {
    let request = PceRequest {
        function: poly_x2_x3(),
        inputs: uniform_inputs(&["x1", "x2"]),
        degree: 2,
        quadrature_nodes: 8,
        zero_tol: 1e-12,
    };
    let pce = evaluate_pce(&request).unwrap();
    let kept: Vec<f64> = pce.coefficients.iter().map(|c| c.value).collect();
    let c0 = pce
        .coefficients
        .iter()
        .find(|c| c.multi_index == vec![0, 0])
        .unwrap()
        .value;
    let variance = formula("pce_variance", &[Value::Vector(kept), Value::Scalar(c0)]);
    same_bits(pce.variance, variance, "方差必须来自 pce_variance");
    same_bits(
        pce.truncation.captured,
        pce.variance,
        "captured 与 variance 是同一次取值",
    );
    // 手写同式（只把 alpha != 0 的 c^2 求和）与读数**位型不同**：读数不是本地求和。
    // 这一条是「能区分真委派与手写同式」的负向断言。
    let hand: f64 = pce
        .coefficients
        .iter()
        .filter(|c| c.multi_index.iter().any(|&v| v > 0))
        .map(|c| c.value * c.value)
        .sum();
    assert_ne!(
        pce.variance.to_bits(),
        hand.to_bits(),
        "读数与手写同式位型相同 ⇒ 无法证明走了公式库"
    );
    let total = pce.reference["total_variance"].as_f64().unwrap();
    same_bits(
        pce.truncation.residual,
        formula(
            "pce_truncation_residual",
            &[
                Value::Scalar(pce.truncation.captured),
                Value::Scalar(total),
            ],
        ),
        "残差必须来自 pce_truncation_residual",
    );
    same_bits(
        pce.truncation.residual_share,
        formula(
            "sobol_share",
            &[
                Value::Scalar(pce.truncation.residual),
                Value::Scalar(total),
            ],
        ),
        "残差占比必须来自 sobol_share",
    );
    let receipts = receipts_of(&pce.provenance);
    let readings = readings_of(receipts);
    for expected in [
        "variance",
        "total_variance",
        "truncation_residual",
        "truncation_residual_share",
    ] {
        assert!(
            readings.iter().any(|(reading, _, _)| reading == expected),
            "缺回执 {expected}: {readings:?}"
        );
    }
    assert_eq!(
        readings
            .iter()
            .find(|(reading, _, _)| reading == "truncation_residual")
            .unwrap()
            .1,
        "pce_truncation_residual"
    );
    assert_eq!(
        pce.provenance["formula_bindings"]["truncation_residual"],
        "pce_truncation_residual"
    );
    // 回执里的位型必须就是读数自己的位型（本地算出再补一条假回执也会被抓到）。
    for (reading, _, bits) in &readings {
        let value = match reading.as_str() {
            "variance" => pce.variance,
            "total_variance" => total,
            "truncation_residual" => pce.truncation.residual,
            "truncation_residual_share" => pce.truncation.residual_share,
            other => panic!("未预期的读数 {other}"),
        };
        assert_eq!(format!("{:016x}", value.to_bits()), *bits, "{reading} 的回执位型不符");
    }
}

#[test]
fn morris_readings_come_from_the_formula_library() {
    let request = MorrisRequest {
        function: Polynomial {
            terms: vec![(vec![1, 1], 1.0)],
        },
        inputs: uniform_inputs(&["x1", "x2"]),
        delta: 0.5,
        n_base_points: 4096,
        seed: 20261107,
    };
    let screening = evaluate_morris(&request).unwrap();
    let effects = morris_elementary_effects(
        &request.function,
        &request.inputs,
        request.delta,
        request.n_base_points,
        request.seed,
    )
    .unwrap();
    let receipts = receipts_of(&screening.provenance);
    let readings = readings_of(receipts);
    for j in 0..2 {
        let ee = &effects[j];
        let n = ee.len() as f64;
        // mu* = mean|EE|：实参就是原始 EE。
        same_bits(
            screening.mu_star[j].value,
            formula("morris_mu_star", &[Value::Vector(ee.clone())]),
            "mu* 必须来自 morris_mu_star",
        );
        // sigma 的生产口径是 two-pass：先中心化再交给登记行（见 uq::center 的说明）。
        let mean = ee.iter().sum::<f64>() / n;
        let centered: Vec<f64> = ee.iter().map(|value| value - mean).collect();
        same_bits(
            screening.sigma[j].value,
            formula("morris_sigma", &[Value::Vector(centered)]),
            "sigma 必须来自 morris_sigma（中心化实参）",
        );
        let name = &screening.mu_star[j].name;
        assert!(
            readings
                .iter()
                .any(|(reading, id, _)| reading == &format!("mu_star.{name}") && id == "morris_mu_star"),
            "缺 mu_star 回执: {readings:?}"
        );
        assert!(
            readings
                .iter()
                .any(|(reading, id, _)| reading == &format!("sigma.{name}") && id == "morris_sigma"),
            "缺 sigma 回执: {readings:?}"
        );
    }
    assert_eq!(
        screening.provenance["formula_bindings"]["mu_star"],
        "morris_mu_star"
    );
    assert_eq!(
        screening.provenance["formula_bindings"]["sigma"],
        "morris_sigma"
    );
}

/// 按支持集把 PCE 系数的平方和起来（与生产的 by_support 分组同一条口径）。
fn support_variance(pce: &PceExpansion, wanted: &[bool]) -> f64 {
    pce.coefficients
        .iter()
        .filter(|c| c.multi_index.iter().any(|&v| v > 0))
        .filter(|c| c.multi_index.iter().map(|&v| v > 0).eq(wanted.iter().copied()))
        .map(|c| c.value * c.value)
        .sum()
}

#[test]
fn sobol_readings_come_from_the_formula_library() {
    // f = x1*x2（纯交互）：s_main ≈ 0，s_total = S12 ≈ 1。
    let function = Polynomial {
        terms: vec![(vec![1, 1], 1.0)],
    };
    let request = SobolRequest {
        pce: None,
        function: Some(function.clone()),
        inputs: uniform_inputs(&["x1", "x2"]),
        degree: Some(2),
        quadrature_nodes: Some(8),
        zero_tol: 1e-12,
    };
    let sobol = evaluate_sobol(&request).unwrap();
    let pce = evaluate_pce(&PceRequest {
        function,
        inputs: uniform_inputs(&["x1", "x2"]),
        degree: 2,
        quadrature_nodes: 8,
        zero_tol: 1e-12,
    })
    .unwrap();
    let variance = pce.variance;
    // 单维支持集的求和**不是**精确 0（求积会留 ~1e-34 的残差），
    // 所以期望值不写死 0，而是按同一套支持集分组重建——这正是生产的分子。
    for i in 0..2 {
        let mut single = vec![false; 2];
        single[i] = true;
        same_bits(
            sobol.s_main[i].value,
            formula(
                "sobol_share",
                &[
                    Value::Scalar(support_variance(&pce, &single)),
                    Value::Scalar(variance),
                ],
            ),
            "s_main 必须来自 sobol_share",
        );
        // S_Ti 的分子 = V − V_(~i)：本函数上没有任何支持集缺少 i ⇒ 分子就是 V。
        same_bits(
            sobol.s_total[i].value,
            formula(
                "sobol_share",
                &[Value::Scalar(variance), Value::Scalar(variance)],
            ),
            "s_total 必须来自 sobol_share",
        );
    }
    assert_eq!(sobol.s_interaction.len(), 1);
    same_bits(
        sobol.s_interaction[0].value,
        formula(
            "sobol_share",
            &[
                Value::Scalar(support_variance(&pce, &[true, true])),
                Value::Scalar(variance),
            ],
        ),
        "s_interaction 必须来自 sobol_share",
    );
    let receipts = receipts_of(&sobol.provenance);
    let readings = readings_of(receipts);
    assert!(
        readings.iter().all(|(_, id, _)| id == "sobol_share"),
        "Sobol 回执必须全部点名 sobol_share: {readings:?}"
    );
    assert!(readings
        .iter()
        .any(|(reading, _, _)| reading == "s_main.x1"));
    assert!(readings
        .iter()
        .any(|(reading, _, _)| reading == "s_total.x2"));
    assert_eq!(
        sobol.provenance["formula_bindings"]["s_interaction"],
        "sobol_share"
    );
}

#[test]
fn non_finite_moments_are_named_not_reported() {
    // f = 1.7e308*x1，Δ=0.5：位移后 x1 > 0.557 的基点求值溢出成 Inf ⇒ EE 含 Inf。
    // 登记的 morris_mu_star / morris_sigma 由公式库拒收非有限载荷（`undetermined`）；
    // 手写算术会交出 `ready` + Inf / NaN —— 这是本条测试要区分的两种实现。
    let request = MorrisRequest {
        function: Polynomial {
            terms: vec![(vec![1, 0], 1.7e308)],
        },
        inputs: uniform_inputs(&["x1"]),
        delta: 0.5,
        n_base_points: 64,
        seed: 20261107,
    };
    match evaluate_morris(&request) {
        Err(UqError::Undetermined(reason)) => {
            assert!(
                reason.contains("morris_mu_star"),
                "原因必须点名被拒收的公式行，得到 {reason}"
            );
            assert!(
                reason.contains("NaN") || reason.contains("Inf") || reason.contains("非有限"),
                "原因必须点名非有限读数，得到 {reason}"
            );
        }
        other => panic!("非有限读数必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn zero_variance_sobol_shares_are_undetermined_not_nan() {
    // 手工声明的 PCE 展开把 variance 报成 0：份额是 v_u/V，分母为 0 ⇒ undetermined。
    // 迁移前的直除法会交出 `ready` + NaN（0/0）。
    let pce = PceExpansion {
        schema: crate::SCHEMA_PCE_EXPANSION.into(),
        coefficients: vec![PceCoefficient {
            multi_index: vec![1, 0],
            value: 0.0,
        }],
        variance: 0.0,
        truncation: Truncation {
            degree: 1,
            captured: 0.0,
            residual: 0.0,
            residual_share: 0.0,
        },
        reference: serde_json::json!({}),
        status: "ready".into(),
        reason: None,
        provenance: serde_json::json!({}),
    };
    let request = SobolRequest {
        pce: Some(pce),
        function: None,
        inputs: uniform_inputs(&["x1", "x2"]),
        degree: None,
        quadrature_nodes: None,
        zero_tol: 1e-12,
    };
    match evaluate_sobol(&request) {
        Err(UqError::Undetermined(reason)) => {
            assert!(reason.contains("vanishing_variance"), "{reason}")
        }
        other => panic!("零方差份额必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn formula_bindings_are_registered_and_carried() {
    let bindings = crate::formula_bindings();
    let table = bindings["formula_bindings"]
        .as_object()
        .unwrap_or_else(|| panic!("缺 formula_bindings: {bindings}"));
    let mut ids = std::collections::BTreeSet::new();
    for (reading, id) in table {
        let id = id.as_str().unwrap_or_else(|| panic!("{reading} 的 id 不是字符串"));
        assert!(
            atlas_formula::library()
                .eval(id, &[Value::Scalar(0.0)])
                .is_some(),
            "{reading} -> {id} 未在公式库登记"
        );
        ids.insert(id.to_string());
    }
    for id in [
        "morris_mu_star",
        "morris_sigma",
        "pce_variance",
        "pce_truncation_residual",
        "sobol_share",
    ] {
        assert!(ids.contains(id), "绑定表缺少 {id}");
    }
    // 没有登记行的端口必须如实列出，不冒充已绑定。
    assert!(
        bindings["unregistered"]
            .as_array()
            .map(|list| !list.is_empty())
            .unwrap_or(false)
    );
}
