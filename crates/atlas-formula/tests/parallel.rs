//! K44 接入：公式（`formulas/parallel.atlas`）是数据。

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
    assert_eq!(scalar("parallel_work_span", &[Value::Scalar(100.0), Value::Scalar(10.0), Value::Scalar(4.0)]), 35.0);
    assert_eq!(scalar("parallel_amdahl", &[Value::Scalar(0.1), Value::Scalar(4.0)]), 1.0/0.325);
    assert_eq!(scalar("parallel_communication", &[Value::Scalar(3.0), Value::Scalar(8.0)]), 24.0);}
