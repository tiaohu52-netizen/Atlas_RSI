//! K11 接入测试：闭式参照全部手算，独立于被测实现（无自证回归）。

use atlas_formula::{library, Value};

use crate::eig::*;

fn request(body: serde_json::Value) -> EigenConditionRequest {
    serde_json::from_value(body).expect("deserialize request")
}

#[test]
fn condition_number_of_symmetric_matrix_is_one() {
    // 对称矩阵的特征向量正交 ⇒ κ_i = 1（Wilkinson 条件数）。
    let right = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
    let left = right.clone();
    let kappa = eigenvalue_condition_numbers(&right, &left).unwrap();
    for value in kappa {
        assert!((value - 1.0).abs() < 1e-15, "{value}");
    }
}

#[test]
fn nonnormal_matrix_has_large_condition_number() {
    // 非正交特征向量基 ⇒ κ ≫ 1。取 A = [[1,1],[0,1]] 的特征向量方向：
    // x1=(1,0)、x2=(1,ε)；对偶左特征向量 y1=(1,−1/ε)、y2=(0,1)，全部单位化。
    let eps = 1e-3f64;
    let norm_x2 = (1.0f64 + eps * eps).sqrt();
    let norm_y1 = (1.0f64 + 1.0 / (eps * eps)).sqrt();
    let right = vec![
        vec![1.0, 0.0],
        vec![1.0 / norm_x2, eps / norm_x2],
    ];
    let left = vec![
        vec![1.0 / norm_y1, -(1.0 / eps) / norm_y1],
        vec![0.0, 1.0],
    ];
    let kappa = eigenvalue_condition_numbers(&right, &left).unwrap();
    assert!(kappa.iter().all(|&k| k > 100.0), "{:?}", kappa);
    assert!((kappa[0] - 1.0 / eps).abs() < 1e-3, "{:?}", kappa);
}

#[test]
fn bauers_fike_bound_is_the_theorem() {
    // κ(X)·‖E‖。
    let bound = bauers_fike_bound(10.0, 0.01).unwrap();
    assert!((bound - 0.1).abs() < 1e-15, "{bound}");
}

#[test]
fn departure_from_normality_is_zero_for_normal_matrices() {
    // 对角阵（正规）⇒ D_F = 0。
    let value = departure_from_normality(2.0, 2.0).unwrap();
    assert!(value.abs() < 1e-15, "{value}");
    // 非正规：‖A‖_F² = 2、Σ|λ|² = 2 但 A 非正规（[[1,1],[0,1]] 的 λ 全为 1）。
    let value = departure_from_normality(3.0, 2.0).unwrap();
    assert!((value - 1.0).abs() < 1e-15, "{value}");
}

#[test]
fn resolvent_and_pseudospectrum_match_hand_values() {
    // A = 2I：A − zI = (2−z)I ⇒ ‖(A−zI)⁻¹‖_F = sqrt(2)/|2−z|。
    let a = Matrix {
        n: 2,
        data: vec![2.0, 0.0, 0.0, 2.0],
    };
    let norm = resolvent_norm_frobenius(&a, 0.0).unwrap();
    assert!((norm - 2.0f64.sqrt() / 2.0).abs() < 1e-15, "{norm}");
    // ε = 0.1 ⇒ 1/ε = 10；‖·‖ = 0.707 < 10 ⇒ z=0 不在伪谱内。
    assert!(!pseudospectrum_contains(&a, 0.0, 0.1, false).unwrap());
    // z → 2 ⇒ 范数发散 ⇒ 在任意 ε 的伪谱内。
    assert!(pseudospectrum_contains(&a, 1.999, 0.1, false).unwrap());
    // z = 2 是奇点 ⇒ undetermined。
    match resolvent_norm_frobenius(&a, 2.0) {
        Err(EigError::Undetermined(reason)) => {
            assert!(reason.contains("resolvent_singular"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn spectral_norm_matches_hand_values() {
    // 对角阵的谱范数 = 最大 |对角元|。
    let a = Matrix {
        n: 2,
        data: vec![3.0, 0.0, 0.0, 1.0],
    };
    assert!((spectral_norm(&a).unwrap() - 3.0).abs() < 1e-15);
    // 对称阵 [[1,1],[1,1]] 的奇异值是 2, 0。
    let a = Matrix {
        n: 2,
        data: vec![1.0, 1.0, 1.0, 1.0],
    };
    assert!((spectral_norm(&a).unwrap() - 2.0).abs() < 1e-12);
}

#[test]
fn power_boundedness_is_computed() {
    // A = 0.5I ⇒ ‖A^k‖_F = sqrt(2)·0.5^k，单调下降到 0。
    let a = Matrix {
        n: 2,
        data: vec![0.5, 0.0, 0.0, 0.5],
    };
    let growth = power_boundedness(&a, 4).unwrap();
    assert_eq!(growth.len(), 5);
    assert!((growth[0] - 2.0f64.sqrt()).abs() < 1e-15);
    for k in 1..growth.len() {
        assert!(growth[k] < growth[k - 1], "{growth:?}");
    }
}

#[test]
fn evaluate_paths_are_honest() {
    // 全字段 ⇒ ready。
    let reading = evaluate_eigen_condition(&request(serde_json::json!({
        "a": [[2.0, 0.0], [0.0, 3.0]],
        "right": [[1.0, 0.0], [0.0, 1.0]],
        "left": [[1.0, 0.0], [0.0, 1.0]],
        "eigenvalues": [[2.0, 0.0], [3.0, 0.0]],
        "e_norm": 0.01,
        "z": 0.0, "eps": 0.1, "spectral_norm": false, "n_max": 3
    })))
    .unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert_eq!(reading.norm, "F");
    let bound = reading.bauers_fike_bound.unwrap();
    assert!((bound - 0.01).abs() < 1e-15, "{bound}");
    assert!(reading.departure_from_normality.unwrap().abs() < 1e-15);
    assert_eq!(reading.power_growth.as_ref().unwrap().len(), 4);

    // 缺特征向量 ⇒ missing（其他读数保留）。
    let reading = evaluate_eigen_condition(&request(serde_json::json!({
        "a": [[2.0, 0.0], [0.0, 3.0]],
        "eigenvalues": [[2.0, 0.0], [3.0, 0.0]]
    })))
    .unwrap();
    assert_eq!(reading.status, "missing", "{reading:#?}");
    assert!(reading.condition_numbers.is_none());
    assert!(reading.reason.as_ref().unwrap().contains("right/left"));

    // 奇点 ⇒ undetermined。
    let reading = evaluate_eigen_condition(&request(serde_json::json!({
        "a": [[2.0, 0.0], [0.0, 3.0]],
        "z": 2.0, "eps": 0.1
    })))
    .unwrap();
    assert_eq!(reading.status, "undetermined", "{reading:#?}");
    assert!(reading.reason.as_ref().unwrap().contains("resolvent_singular"));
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
    // κ = 1/|yᵀx|。
    let kappa = scalar("eig_condition_number", &[Value::Scalar(0.1)]);
    assert!((kappa - 10.0).abs() < 1e-15, "{kappa}");
    // Bauer–Fike。
    let bound = scalar(
        "eig_bauers_fike_bound",
        &[Value::Scalar(10.0), Value::Scalar(0.01)],
    );
    assert!((bound - 0.1).abs() < 1e-15, "{bound}");
    // 离开正规性的距离。
    let departure = scalar(
        "eig_departure_from_normality",
        &[Value::Scalar(3.0), Value::Scalar(2.0)],
    );
    assert!((departure - 1.0).abs() < 1e-15, "{departure}");
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_eigen_condition(&request(serde_json::json!({
        "a": [[2.0, 1.0], [0.0, 3.0]],
        "right": [[1.0, 0.0], [0.0, 1.0]],
        "left": [[1.0, 0.0], [0.0, 1.0]],
        "eigenvalues": [[2.0, 0.0], [3.0, 0.0]],
        "e_norm": 0.01
    })))
    .unwrap();
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(
        bindings["condition_numbers"].as_str(),
        Some("eig_condition_number")
    );
    assert_eq!(
        bindings["bauers_fike_bound"].as_str(),
        Some("eig_bauers_fike_bound")
    );
    assert_eq!(
        bindings["departure_from_normality"].as_str(),
        Some("eig_departure_from_normality")
    );
    let lib = library();
    for name in [
        "eig_condition_number",
        "eig_bauers_fike_bound",
        "eig_departure_from_normality",
    ] {
        assert!(lib.get(name).is_some(), "绑定的公式必须可解析：{name}");
    }
    let scalar = |name: &str, args: &[Value]| -> f64 {
        match lib.eval(name, args).unwrap().unwrap() {
            Value::Scalar(v) => v,
            other => panic!("{name} 应返回标量，得到 {other:?}"),
        }
    };
    // ‖A‖_F² = 4+1+0+9 = 14，Σ|λ|² = 4+9 = 13 ⇒ D_F = 1（手算）。
    let departure = scalar(
        "eig_departure_from_normality",
        &[Value::Scalar(14.0), Value::Scalar(13.0)],
    );
    assert_eq!(reading.departure_from_normality, Some(departure));
    let bound = scalar(
        "eig_bauers_fike_bound",
        &[Value::Scalar(1.0), Value::Scalar(0.01)],
    );
    assert_eq!(reading.bauers_fike_bound, Some(bound));
    let kappa = scalar("eig_condition_number", &[Value::Scalar(1.0)]);
    assert_eq!(reading.condition_numbers, Some(vec![kappa, kappa]));
}

#[test]
fn closed_forms_match_independent_oracles_across_inputs() {
    // Bauer–Fike：κ(X)·‖E‖，手算乘法。
    for (kappa, e_norm) in [(1.0f64, 0.0f64), (2.5, 0.2), (10.0, 0.01), (1e6, 1e-6)] {
        let got = bauers_fike_bound(kappa, e_norm).unwrap();
        let oracle = kappa * e_norm;
        assert!((got - oracle).abs() < 1e-15, "κ={kappa}, ‖E‖={e_norm}: {got} vs {oracle}");
    }
    // Henrici：sqrt(‖A‖_F² − Σ|λ|²)，手算开方。
    for (frobenius_sq, sq_sum) in [(2.0f64, 2.0f64), (3.0, 2.0), (14.0, 13.0), (10.0, 1.0)] {
        let got = departure_from_normality(frobenius_sq, sq_sum).unwrap();
        let oracle = (frobenius_sq - sq_sum).sqrt();
        assert!((got - oracle).abs() < 1e-15, "{frobenius_sq}/{sq_sum}: {got} vs {oracle}");
    }
    // Wilkinson：1/|yᵀx|，内积手算（向量归约留在 Rust，标量闭式来自公式）。
    let right = vec![vec![1.0, 0.0], vec![0.6, 0.8]];
    let left = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
    let got = eigenvalue_condition_numbers(&right, &left).unwrap();
    let oracles = [1.0 / 1.0f64, 1.0 / 0.8f64];
    for (value, oracle) in got.iter().zip(oracles.iter()) {
        assert!((value - oracle).abs() < 1e-15, "{value} vs {oracle}");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    // κ(X) ≤ 0 / 非有限、‖E‖ < 0 ⇒ undetermined，不补 0。
    for (kappa, e_norm) in [(0.0f64, 0.1f64), (-1.0, 0.1), (f64::NAN, 0.1), (1.0, -0.1)] {
        let err = bauers_fike_bound(kappa, e_norm).unwrap_err();
        assert!(matches!(err, EigError::Undetermined(_)), "({kappa},{e_norm}) ⇒ {err:?}");
    }
    // ‖A‖_F² − Σ|λ|² 显著为负 ⇒ undetermined（特征值列表不完整）。
    let err = departure_from_normality(1.0, 2.0).unwrap_err();
    assert!(matches!(err, EigError::Undetermined(_)), "{err:?}");
    assert!(err.reason().contains("departure_negative"), "{}", err.reason());
    // 只在浮点舍入容差内的负内值 ⇒ 真值 0（仍由公式 sqrt(0) 给出）。
    let value = departure_from_normality(2.0, 2.0 + 1e-12).unwrap();
    assert_eq!(value, 0.0);
    // 非有限输入 ⇒ undetermined（公式求值器拒绝 NaN/Inf，不冒充读数）。
    let err = departure_from_normality(f64::NAN, 1.0).unwrap_err();
    assert!(matches!(err, EigError::Undetermined(_)), "{err:?}");
    // 正交右/左特征向量 ⇒ 条件数无定义。
    let err = eigenvalue_condition_numbers(&[vec![1.0, 0.0]], &[vec![0.0, 1.0]]).unwrap_err();
    assert!(matches!(err, EigError::Undetermined(_)), "{err:?}");
    assert!(
        err.reason().contains("singular_eigenvector_basis"),
        "{}",
        err.reason()
    );
    // 右/左特征向量个数不一致 ⇒ undetermined。
    let err =
        eigenvalue_condition_numbers(&[vec![1.0], vec![0.0]], &[vec![1.0]]).unwrap_err();
    assert!(matches!(err, EigError::Undetermined(_)), "{err:?}");
}
