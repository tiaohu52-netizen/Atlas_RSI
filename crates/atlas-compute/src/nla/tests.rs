//! K1 接入测试：闭式参照全部手算或取自文献定理，独立于被测实现（无自证回归）。

use atlas_formula::{library, Value};

use super::*;

/// `2^-53`（f64 单位舍入，IEEE 754 定义值）。
const U_F64: f64 = 1.110_223_024_625_156_5e-16;

fn request(method_id: &str) -> CertificateRequest {
    CertificateRequest {
        problem_class: "linear_system".into(),
        method_id: method_id.into(),
        structure_decl: StructureDeclaration {
            symmetric: Some(true),
            spd: Some(true),
            diag_dominant: Some(true),
            bandwidth: None,
        },
        n: 8,
        m: Some(8),
        dtype: "f64".into(),
        kappa: Some(10.0),
        rho: Some(1.0),
        eta_measured: None,
        target: None,
    }
}

#[test]
fn gamma_is_hand_computed() {
    // u = 0.1, k = 3：γ = 0.3/0.7 = 3/7。
    let g = gamma(3, 0.1).unwrap();
    assert!((g - 3.0 / 7.0).abs() < 1e-15, "{g}");
}

#[test]
fn gamma_undefined_is_undetermined_not_clamped() {
    match gamma(10, 0.1) {
        Err(NlaError::Undetermined(reason)) => assert!(reason.contains("k*u"), "{reason}"),
        other => panic!("ku=1 必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn unit_roundoff_is_the_ieee_definition() {
    assert_eq!(unit_roundoff("f64").unwrap(), 2.0f64.powi(-53));
    assert_eq!(unit_roundoff("f32").unwrap(), 2.0f64.powi(-24));
    assert_eq!(unit_roundoff("f16").unwrap(), 2.0f64.powi(-11));
    assert_eq!(unit_roundoff("bf16").unwrap(), 2.0f64.powi(-8));
    match unit_roundoff("int8") {
        Err(NlaError::Missing(reason)) => assert!(reason.contains("dtype_unknown"), "{reason}"),
        other => panic!("未登记 dtype 必须产出 Missing，得到 {other:?}"),
    }
}

#[test]
fn wilkinson_growth_closed_form_hand_values() {
    assert_eq!(wilkinson_growth_closed_form(1), 1.0);
    assert_eq!(wilkinson_growth_closed_form(5), 16.0);
    assert_eq!(wilkinson_growth_closed_form(12), 2048.0);
}

#[test]
fn gepp_meets_wilkinson_closed_form() {
    // n ≤ 12 时 W_n 的元全是可精确表示的整数 ⇒ ρ 必须逐位等于 2^{n−1}。
    for n in 2..=12usize {
        let rho = gepp_growth(&wilkinson_matrix(n)).unwrap();
        assert_eq!(rho, wilkinson_growth_closed_form(n as u32), "n={n}");
    }
}

#[test]
fn laplacian_kappa_closed_form_hand_values() {
    // T_1 = [2]：κ=1；T_2 特征值 1,3 ⇒ κ=3。
    assert!((laplacian_kappa_closed_form(1) - 1.0).abs() < 1e-14);
    assert!((laplacian_kappa_closed_form(2) - 3.0).abs() < 1e-14);
}

#[test]
fn condition_number_2_matches_laplacian_closed_form() {
    for n in [4u32, 8, 16, 32] {
        let kappa = condition_number_2(&laplacian_1d(n as usize)).unwrap();
        let expected = laplacian_kappa_closed_form(n);
        assert!((kappa - expected).abs() / expected < 1e-10, "n={n}: {kappa} vs {expected}");
    }
}

#[test]
fn hilbert_h13_is_beyond_the_f64_forward_regime() {
    let kappa = condition_number_2(&hilbert_matrix(13)).unwrap();
    // κ·u ≥ 1 ⇒ 前向界空洞（H₁₃ 的 κ₂ ~ 10¹⁸）。
    assert!(kappa * U_F64 >= 1.0, "κ={kappa}");
    assert!(matches!(
        forward_bound(kappa, 1e-16),
        Err(NlaError::Undetermined(_))
    ));
}

#[test]
fn lu_row_bound_is_independently_recomputed() {
    // η = γ_{3n}·n²·ρ；此处独立于 eval_monomial 重算。
    let n = 4u32;
    let rho = 1.0;
    let row = method_table().into_iter().find(|r| r.id == "lu_gepp").unwrap();
    let eta = eval_monomial(&row.backward, n, Some(n), U_F64, Some(rho), Some(10.0)).unwrap();
    let ku = 12.0 * U_F64;
    let expected = (ku / (1.0 - ku)) * 16.0 * rho;
    assert!((eta - expected).abs() < 1e-18, "{eta} vs {expected}");
}

#[test]
fn missing_kappa_preserves_partial_results() {
    let mut req = request("lu_gepp");
    req.kappa = None;
    let cert = evaluate_certificate_request(&req).unwrap();
    assert_eq!(cert.status, "missing", "{cert:#?}");
    assert!(cert.reason.unwrap().contains("kappa"));
    assert!(cert.eta_bound.is_some(), "η 不依赖 κ，必须保留");
    let flops = cert.flops_estimate.unwrap();
    assert!((flops - 2.0 / 3.0 * 512.0).abs() < 1e-12, "{flops}");
    assert!(cert.forward_bound.is_none());
}

#[test]
fn missing_rho_is_not_substituted_by_one() {
    let mut req = request("lu_gepp");
    req.rho = None;
    let cert = evaluate_certificate_request(&req).unwrap();
    assert_eq!(cert.status, "missing", "{cert:#?}");
    assert!(cert.eta_bound.is_none(), "ρ 缺失时不得用 1 顶替");
    assert!(cert.flops_estimate.is_some());
}

#[test]
fn vacuous_forward_bound_is_undetermined() {
    match forward_bound(1e18, 1e-16) {
        Err(NlaError::Undetermined(reason)) => assert!(reason.contains("vacuous"), "{reason}"),
        other => panic!("κη≥1 必须产出 Undetermined，得到 {other:?}"),
    }
    // κη = 0.5 ⇒ 0.5/0.5 = 1（手算值）。
    assert!((forward_bound(0.5, 1.0).unwrap() - 1.0).abs() < 1e-15);
}

#[test]
fn cholesky_closed_form_two_by_two() {
    // A = [[2,1],[1,2]]：R = [[√2, 1/√2],[0, √(3/2)]]。
    let a = Matrix { n: 2, data: vec![2.0, 1.0, 1.0, 2.0] };
    let r = cholesky_upper(&a).unwrap();
    assert!((r.at(0, 0) - 2.0f64.sqrt()).abs() < 1e-15);
    assert!((r.at(0, 1) - 1.0 / 2.0f64.sqrt()).abs() < 1e-15);
    assert!((r.at(1, 1) - 1.5f64.sqrt()).abs() < 1e-15);
}

#[test]
fn cholesky_breakdown_is_reported_not_repaired() {
    // [[1,2],[2,1]] 不定（特征值 3,−1）：第 1 步主元 = −3。
    let a = Matrix { n: 2, data: vec![1.0, 2.0, 2.0, 1.0] };
    match cholesky_upper(&a) {
        Err(NlaError::Undetermined(reason)) => assert!(reason.contains("step 1") || reason.contains("第 1 步"), "{reason}"),
        other => panic!("必须报告 breakdown，得到 {other:?}"),
    }
}

#[test]
fn structure_predicate_missing_and_false() {
    let mut req = request("cholesky");
    req.problem_class = "spd_factorization".into();
    req.structure_decl.spd = None;
    let cert = evaluate_certificate_request(&req).unwrap();
    assert_eq!(cert.status, "missing", "{cert:#?}");
    assert!(cert.reason.unwrap().contains("structure_spd"));

    req.structure_decl.spd = Some(false);
    let cert = evaluate_certificate_request(&req).unwrap();
    assert_eq!(cert.status, "undetermined", "{cert:#?}");
    assert!(cert.reason.unwrap().contains("structure_false"));
}

#[test]
fn diag_dominance_measured_on_explicit_matrix() {
    assert!(is_row_diag_dominant(&laplacian_1d(8))); // |2| ≥ |−1|+|−1|，等号允许
    assert!(!is_row_diag_dominant(&wilkinson_matrix(4))); // 末列破坏占优
}

#[test]
fn singular_matrix_growth_is_undetermined() {
    let a = Matrix { n: 2, data: vec![1.0, 1.0, 1.0, 1.0] };
    match gepp_growth(&a) {
        Err(NlaError::Undetermined(reason)) => assert!(reason.contains("singular"), "{reason}"),
        other => panic!("奇异必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn every_row_shares_one_generic_path() {
    let req = CertificateRequest {
        problem_class: String::new(),
        n: 16,
        m: Some(16),
        ..request("lu_gepp")
    };
    for row in method_table() {
        let eta = eval_monomial(&row.backward, req.n, req.m, U_F64, Some(1.0), Some(10.0))
            .unwrap_or_else(|e| panic!("行 {} 实例化失败：{e:?}", row.id));
        assert!(eta > 0.0, "行 {} 的 η 非正", row.id);
        let flops = eval_poly(&row.flops, req.n, req.m)
            .unwrap_or_else(|e| panic!("行 {} 的 flops 失败：{e:?}", row.id));
        assert!(flops > 0.0, "行 {} 的 flops 非正", row.id);
    }
}

#[test]
fn certificate_status_paths_are_honest() {
    // ready：ρ 在位、κ 在位、结构为真。
    let cert = evaluate_certificate_request(&request("lu_gepp")).unwrap();
    assert_eq!(cert.status, "ready", "{cert:#?}");
    assert!(cert.eta_bound.is_some() && cert.forward_bound.is_some());

    // undetermined：κη ≥ 1。
    let mut req = request("lu_gepp");
    req.kappa = Some(1e18);
    let cert = evaluate_certificate_request(&req).unwrap();
    assert_eq!(cert.status, "undetermined", "{cert:#?}");
    assert!(cert.reason.unwrap().contains("forward_bound_vacuous"));

    // needs_backend：**显式声明** real_weights 且 ρ 未测（不按来源猜）。
    let mut req = request("lu_gepp");
    req.rho = None;
    req.target = Some("real_weights".into());
    let cert = evaluate_certificate_request(&req).unwrap();
    assert_eq!(cert.status, "needs_backend", "{cert:#?}");
    assert!(cert.reason.unwrap().contains("rho_unmeasured"));

    // 同一请求但目标未声明 ⇒ 只能是 missing，不得自动升级。
    let mut req = request("lu_gepp");
    req.rho = None;
    let cert = evaluate_certificate_request(&req).unwrap();
    assert_eq!(cert.status, "missing", "{cert:#?}");

    // 未知方法行 ⇒ Missing。
    match evaluate_certificate_request(&request("qr_algorithm")) {
        Err(NlaError::Missing(reason)) => assert!(reason.contains("method_id_unknown"), "{reason}"),
        other => panic!("未知方法行必须产出 Missing，得到 {other:?}"),
    }
}

#[test]
fn formula_rows_agree_with_the_rust_evaluator() {
    let lib = library();
    let n = 8.0f64;
    let m = 6.0f64;
    let u = U_F64;
    let rho = 1.5f64;
    let kappa = 10.0f64;

    let scalar = |name: &str, args: &[Value]| -> f64 {
        match lib.eval(name, args).unwrap().unwrap() {
            Value::Scalar(v) => v,
            other => panic!("{name} 应返回标量，得到 {other:?}"),
        }
    };

    // γ 行与 Rust γ 一致。
    assert!((scalar("nla_gamma", &[Value::Scalar(12.0), Value::Scalar(u)]) - gamma(12, u).unwrap()).abs() < 1e-18);
    // 前向界行与 Rust 一致。
    assert!((scalar(
        "nla_forward_bound",
        &[Value::Scalar(kappa), Value::Scalar(1e-12)]
    ) - forward_bound(kappa, 1e-12).unwrap()).abs() < 1e-18);

    // 每个表行的 bound / flops 公式与 Rust 求值一致。
    // 公式签名是每行的**数据**（单项式的指数与 γ 索引不同 ⇒ 参数表不同），
    // 求值器本身仍是一条通用路径。
    for row in method_table() {
        let bound_formula = format!("nla_bound_{}", row.id);
        let flops_formula = format!("nla_flops_{}", flops_suffix(&row.id));
        let bound_args = bound_args(&row.id, n, m, u, rho, kappa);
        let flops_args = flops_args(&row.id, n, m);
        let eta =
            eval_monomial(&row.backward, n as u32, Some(m as u32), u, Some(rho), Some(kappa))
                .unwrap();
        let got = scalar(&bound_formula, &bound_args);
        assert!(
            (got - eta).abs() <= 1e-12 * eta.abs().max(1.0),
            "行 {}：{got} vs {eta}",
            row.id
        );
        let flops = eval_poly(&row.flops, n as u32, Some(m as u32)).unwrap();
        let got_flops = scalar(&flops_formula, &flops_args);
        assert!(
            (got_flops - flops).abs() <= 1e-12 * flops.abs().max(1.0),
            "行 {} flops：{got_flops} vs {flops}",
            row.id
        );
    }
}

/// 每行 bound 公式的参数表（数据，不是分支逻辑）。
fn bound_args(row_id: &str, n: f64, m: f64, u: f64, rho: f64, kappa: f64) -> Vec<Value> {
    match row_id {
        "lu_gepp" => vec![Value::Scalar(n), Value::Scalar(u), Value::Scalar(rho)],
        "lu_gepp_row_diag_dominant" => vec![Value::Scalar(n), Value::Scalar(u)],
        "cholesky" => vec![Value::Scalar(n), Value::Scalar(u)],
        "householder_qr_ls" => vec![Value::Scalar(n), Value::Scalar(m), Value::Scalar(u)],
        "normal_equations_ls" => vec![Value::Scalar(n), Value::Scalar(u), Value::Scalar(kappa)],
        _ => panic!("未知行 {row_id}"),
    }
}

/// 每行 flops 公式的参数表（数据）。
fn flops_args(row_id: &str, n: f64, m: f64) -> Vec<Value> {
    match row_id {
        "lu_gepp" | "lu_gepp_row_diag_dominant" | "cholesky" => vec![Value::Scalar(n)],
        "householder_qr_ls" | "normal_equations_ls" => vec![Value::Scalar(m), Value::Scalar(n)],
        _ => panic!("未知行 {row_id}"),
    }
}

fn flops_suffix(row_id: &str) -> &'static str {
    match row_id {
        "lu_gepp" | "lu_gepp_row_diag_dominant" => "lu",
        "cholesky" => "cholesky",
        "householder_qr_ls" => "qr",
        "normal_equations_ls" => "normal_equations",
        _ => panic!("未知行 {row_id}"),
    }
}
