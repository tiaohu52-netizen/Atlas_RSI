//! K1 接入：数值线性代数公式（`formulas/nla.atlas`）是数据，由通用求值器执行。
//!
//! 期望值全部手算闭式（γ_k、γ 索引、前向扰动界、各方法行的后向界单项式与 flops
//! 多项式），不复用被测内核。
//! 不在公式语言里的部分（ρ / κ 的矩阵实测、Wilkinson `2^{n−1}`、Laplacian 谱、
//! 域外分支）由 `atlas-compute::nla` 承担，此处不冒充已登记。

use atlas_formula::{library, Value};

const U_F64: f64 = 1.110_223_024_625_156_5e-16;

fn scalar(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

fn gamma(k: f64, u: f64) -> f64 {
    (k * u) / (1.0 - k * u)
}

#[test]
fn gamma_reuses_the_k0_registration() {
    // u = 0.1, k = 3：γ = 0.3/0.7 = 3/7。
    let g = scalar("nla_gamma", &[Value::Scalar(3.0), Value::Scalar(0.1)]);
    assert!((g - 3.0 / 7.0).abs() < 1e-15, "{g}");
    let g2 = scalar("nla_gamma", &[Value::Scalar(24.0), Value::Scalar(U_F64)]);
    assert!((g2 - gamma(24.0, U_F64)).abs() < 1e-18, "{g2}");
}

#[test]
fn gamma_index_is_the_affine_table_lookup() {
    // k = 3n + 2m + 1；n=8, m=6 ⇒ 24+12+1 = 37。
    let k = scalar(
        "nla_gamma_index",
        &[
            Value::Scalar(8.0),
            Value::Scalar(6.0),
            Value::Scalar(3.0),
            Value::Scalar(2.0),
            Value::Scalar(1.0),
        ],
    );
    assert!((k - 37.0).abs() < 1e-15, "{k}");
}

#[test]
fn forward_bound_is_the_classical_perturbation_theorem() {
    // κη = 0.5 ⇒ 0.5/0.5 = 1。
    let one = scalar(
        "nla_forward_bound",
        &[Value::Scalar(0.5), Value::Scalar(1.0)],
    );
    assert!((one - 1.0).abs() < 1e-15, "{one}");
    // κ=10, η=1e-12 ⇒ 1e-11/(1−1e-11)。
    let ke = 10.0 * 1e-12;
    let bound = scalar(
        "nla_forward_bound",
        &[Value::Scalar(10.0), Value::Scalar(1e-12)],
    );
    assert!((bound - ke / (1.0 - ke)).abs() < 1e-18, "{bound}");
    // κη = 1 ⇒ 分母为 0，求值器直接拒绝（不返回 inf）。
    assert!(library()
        .eval(
            "nla_forward_bound",
            &[Value::Scalar(1.0), Value::Scalar(1.0)]
        )
        .unwrap()
        .is_err());
}

#[test]
fn flops_polynomials_match_hand_arithmetic() {
    // LU 2n³/3：n=8 ⇒ 1024/3。
    let lu = scalar("nla_flops_lu", &[Value::Scalar(8.0)]);
    assert!((lu - 1024.0 / 3.0).abs() < 1e-12, "{lu}");
    // Cholesky n³/3：n=8 ⇒ 512/3。
    let cholesky = scalar("nla_flops_cholesky", &[Value::Scalar(8.0)]);
    assert!((cholesky - 512.0 / 3.0).abs() < 1e-12, "{cholesky}");
    // QR 2mn² − 2n³/3：m=6, n=8 ⇒ 768 − 1024/3。
    let qr = scalar(
        "nla_flops_qr",
        &[Value::Scalar(6.0), Value::Scalar(8.0)],
    );
    assert!((qr - (768.0 - 1024.0 / 3.0)).abs() < 1e-12, "{qr}");
    // 法方程 mn² + 2n³/3：m=6, n=8 ⇒ 384 + 1024/3。
    let ne = scalar(
        "nla_flops_normal_equations",
        &[Value::Scalar(6.0), Value::Scalar(8.0)],
    );
    assert!((ne - (384.0 + 1024.0 / 3.0)).abs() < 1e-12, "{ne}");
}

#[test]
fn method_row_bounds_match_the_theorem_monomials() {
    let n = 8.0f64;
    let m = 6.0f64;
    let rho = 1.5f64;
    let kappa = 10.0f64;
    let u = U_F64;

    // lu_gepp：n²·γ_{3n}·ρ。
    let lu = scalar(
        "nla_bound_lu_gepp",
        &[Value::Scalar(n), Value::Scalar(u), Value::Scalar(rho)],
    );
    assert!((lu - n * n * gamma(3.0 * n, u) * rho).abs() < 1e-15, "{lu}");

    // lu_gepp_row_diag_dominant：2n²·γ_{3n}（ρ≤2 折进系数）。
    let dominant = scalar(
        "nla_bound_lu_gepp_row_diag_dominant",
        &[Value::Scalar(n), Value::Scalar(u)],
    );
    assert!((dominant - 2.0 * n * n * gamma(3.0 * n, u)).abs() < 1e-15, "{dominant}");

    // cholesky：n·γ_{n+1}。
    let cholesky = scalar(
        "nla_bound_cholesky",
        &[Value::Scalar(n), Value::Scalar(u)],
    );
    assert!((cholesky - n * gamma(n + 1.0, u)).abs() < 1e-15, "{cholesky}");

    // householder_qr_ls：n·γ_{2m}。
    let qr = scalar(
        "nla_bound_householder_qr_ls",
        &[Value::Scalar(n), Value::Scalar(m), Value::Scalar(u)],
    );
    assert!((qr - n * gamma(2.0 * m, u)).abs() < 1e-15, "{qr}");

    // normal_equations_ls：n²·γ_{3n}·κ。
    let ne = scalar(
        "nla_bound_normal_equations_ls",
        &[Value::Scalar(n), Value::Scalar(u), Value::Scalar(kappa)],
    );
    assert!((ne - n * n * gamma(3.0 * n, u) * kappa).abs() < 1e-12, "{ne}");
}
