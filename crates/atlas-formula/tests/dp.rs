//! K88 接入：公式（`formulas/dp.atlas`）是数据。

use atlas_formula::{library, Value};

#[test]
fn formula_rows_are_registered() {
    let lib = library();
    let scalar = |name: &str, args: &[Value]| -> f64 {
        match lib.eval(name, args).unwrap().unwrap() {
            Value::Scalar(value) => value,
            other => panic!("{name} 应返回标量，得到 {other:?}"),
        }
    };
    assert_eq!(scalar("dp_basic_composition", &[Value::Scalar(10.0), Value::Scalar(0.1)]), 1.0);
    assert!((scalar("dp_advanced_composition", &[Value::Scalar(100.0), Value::Scalar(0.1), Value::Scalar(0.05)]) - (100.0*20.0f64.ln()).sqrt()*0.1).abs() < 1e-12);}
