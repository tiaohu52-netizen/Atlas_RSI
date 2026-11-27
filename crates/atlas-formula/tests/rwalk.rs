//! K50 接入：公式（`formulas/rwalk.atlas`）是数据。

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
    assert_eq!(scalar("rwalk_spectral_gap", &[Value::Scalar(0.5)]), 0.5);
    assert_eq!(scalar("rwalk_relaxation_time", &[Value::Scalar(0.5)]), 2.0);}
