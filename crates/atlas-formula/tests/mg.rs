//! K19 接入：多重网格公式（`formulas/mg.atlas`）是数据。
//!
//! 期望值全部手算闭式，不复用被测内核。
//! 不在公式语言里的部分（算子对偶、W-cycle 因子随问题类变化、域外分支）由 `atlas-mg`
//! 承担，此处不冒充已登记。

use atlas_formula::{library, Value};

fn scalar(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

#[test]
fn two_grid_and_cycle_orders_are_the_standard_laws() {
    assert!(
        (scalar("mg_two_grid_factor", &[Value::Scalar(2.0), Value::Scalar(10.0)]) - 0.95).abs()
            < 1e-15
    );
    assert!((scalar("mg_v_cycle_order", &[Value::Scalar(8.0)]) - 8.0).abs() < 1e-15);
    let w = scalar("mg_w_cycle_order", &[Value::Scalar(8.0)]);
    assert!((w - 8.0 * 8.0f64.ln()).abs() < 1e-15);
}

#[test]
fn operator_duality_is_not_registered() {
    assert!(library().eval("mg_interpolation_duality", &[]).is_none());
}
