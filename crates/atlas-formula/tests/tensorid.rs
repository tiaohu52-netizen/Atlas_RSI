//! K93 接入：公式（`formulas/tensorid.atlas`）是数据。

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
    assert_eq!(scalar("tensorid_cp_bound", &[Value::Scalar(2.0), Value::Scalar(3.0), Value::Scalar(4.0)]), 6.0);}
