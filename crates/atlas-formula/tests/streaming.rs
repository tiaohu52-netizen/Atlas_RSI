//! K43 接入：公式（`formulas/streaming.atlas`）是数据。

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
    assert_eq!(scalar("streaming_heavy_hitter_space", &[Value::Scalar(0.1)]), 10.0);
    assert_eq!(scalar("streaming_competitive_ratio", &[Value::Scalar(3.0), Value::Scalar(2.0)]), 1.5);}
