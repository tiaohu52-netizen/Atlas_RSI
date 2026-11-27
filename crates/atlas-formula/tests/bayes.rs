//! K86 接入：公式（`formulas/bayes.atlas`）是数据。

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
    assert!((scalar("bayes_contraction", &[Value::Scalar(100.0), Value::Scalar(1.0)]) - 100.0f64.powf(-1.0/3.0)).abs() < 1e-12);}
