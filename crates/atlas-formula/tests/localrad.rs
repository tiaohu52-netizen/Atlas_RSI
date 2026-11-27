//! K83 接入：局部 Rademacher 与快速率公式（`formulas/localrad.atlas`）是数据，由通用求值器执行。
//!
//! 期望值取自 K83 §7 的实测对照表与手算值，不复用被测内核。
//! 不在公式语言里的部分（精确枚举、上不完全 Γ 级数、Bernstein 谓词与快速率的变量指数、
//! 域外分支）由 `atlas-localrad` 承担，此处不冒充已登记。

use atlas_formula::{library, Value};

fn scalar(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

#[test]
fn local_massart_is_the_two_sided_form() {
    // K83 §7：c=1, N_r=2, n=2 ⇒ sqrt(2·ln 4/2) = sqrt(ln 4) = 1.177410022515。
    let bound = scalar(
        "learn_local_massart_bound",
        &[Value::Scalar(1.0), Value::Scalar(2.0), Value::Scalar(2.0)],
    );
    assert!((bound - (4.0f64.ln()).sqrt()).abs() < 1e-15, "{bound}");
    // 回归对照：N_r=1, n=2 的精确值 1.0 必须被盖住（两尾形式给 0.8326 的 K8 形式则违反）。
    let small = scalar(
        "learn_local_massart_bound",
        &[Value::Scalar(1.0), Value::Scalar(2.0), Value::Scalar(1.0)],
    );
    assert!((small - (2.0f64.ln()).sqrt()).abs() < 1e-15, "{small}");
    assert!(small < 1.0, "N_r=1 的局部界 {small} 低于全局精确值 1.0（局部化更紧）");
}

#[test]
fn khintchine_matches_hand_arithmetic() {
    // B=X_max=1, n=8 ⇒ 1/√8 = 0.353553390593。
    let bound = scalar(
        "learn_khintchine_bound",
        &[Value::Scalar(1.0), Value::Scalar(1.0), Value::Scalar(8.0)],
    );
    assert!((bound - 1.0 / 8.0f64.sqrt()).abs() < 1e-15, "{bound}");
    // n=100 ⇒ 0.1。
    let bound = scalar(
        "learn_khintchine_bound",
        &[Value::Scalar(1.0), Value::Scalar(1.0), Value::Scalar(100.0)],
    );
    assert!((bound - 0.1).abs() < 1e-15, "{bound}");
}

#[test]
fn concentration_bounds_match_hand_values() {
    // McDiarmid：n=8, c=1, t=0.5 ⇒ 2·exp(−0.25/16) = 1.968993（空泛 >1）。
    let mc = scalar(
        "learn_mcdiarmid_bound",
        &[Value::Scalar(8.0), Value::Scalar(1.0), Value::Scalar(0.5)],
    );
    assert!((mc - 2.0 * (-0.25f64 / 16.0).exp()).abs() < 1e-15, "{mc}");
    assert!(mc > 1.0, "小 t 下 McDiarmid 空泛");
    // Talagrand 型：t=0.5, v=8, c_T=2 ⇒ exp(−0.25/18) = 0.986207。
    let tal = scalar(
        "learn_talagrand_bound",
        &[Value::Scalar(0.5), Value::Scalar(8.0), Value::Scalar(2.0)],
    );
    assert!((tal - (-0.25f64 / 18.0).exp()).abs() < 1e-15, "{tal}");
}

#[test]
fn local_global_gap_and_subroot_match_hand_values() {
    // gap：c=1, n=1000, N=100, N_r=1 ⇒ 0.06570698。
    let gap = scalar(
        "learn_local_global_gap",
        &[Value::Scalar(1.0), Value::Scalar(1000.0), Value::Scalar(100.0), Value::Scalar(1.0)],
    );
    assert!((gap - 0.06570698).abs() < 1e-8, "{gap}");
    // N_r = N ⇒ 0。
    let zero = scalar(
        "learn_local_global_gap",
        &[Value::Scalar(1.0), Value::Scalar(100.0), Value::Scalar(100.0), Value::Scalar(100.0)],
    );
    assert!(zero.abs() < 1e-15, "{zero}");
    // sub-root（β=1 端点）：c=1, K=1, n=1000, δ=0.05 ⇒ ln(20)/1000。
    let subroot = scalar(
        "learn_subroot_fixed_point",
        &[Value::Scalar(1.0), Value::Scalar(1.0), Value::Scalar(1000.0), Value::Scalar(0.05)],
    );
    assert!((subroot - 20.0f64.ln() / 1000.0).abs() < 1e-15, "{subroot}");
}

#[test]
fn dudley_l2_ball_closed_form() {
    // Γ(3/2, ln 3) 常数行。
    let gamma = scalar("learn_gamma_3_2_log3", &[]);
    assert!((gamma - 0.471911628053264).abs() < 1e-15, "{gamma}");
    // C_D=12, B=X_max=1, d=10, n=100 ⇒ 5.372336156279。
    let dudley = scalar(
        "learn_dudley_entropy_integral_l2_ball",
        &[
            Value::Scalar(12.0),
            Value::Scalar(1.0),
            Value::Scalar(1.0),
            Value::Scalar(10.0),
            Value::Scalar(100.0),
        ],
    );
    assert!((dudley - 5.372336156279).abs() < 1e-9, "{dudley}");
}

#[test]
fn fast_rate_is_not_registered_because_of_variable_exponents() {
    // 变量指数 `1/(2−β)` 无法在公式语言里表达（`pow` 只收数字字面量）。
    assert!(library().eval("learn_fast_rate_bound", &[]).is_none());
    // Bernstein 谓词同理（`Pf^{2−β}`）。
    assert!(library().eval("learn_bernstein_condition", &[]).is_none());
}
