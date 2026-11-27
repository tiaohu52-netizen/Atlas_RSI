//! K96 接入：公式（`formulas/labelnoise.atlas`）是数据。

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
    assert_eq!(scalar("labelnoise_risk", &[Value::Scalar(0.1), Value::Scalar(0.2)]), 0.9*0.2 + 0.1*0.8);}
