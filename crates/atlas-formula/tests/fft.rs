//! K35 接入：FFT/谱方法公式（`formulas/fft.atlas`）是数据。
//!
//! 期望值全部手算闭式，不复用被测内核。
//! 不在公式语言里的部分（aliasing 误差、模式相互作用、域外分支）由 `atlas-fft` 承担，
//! 此处不冒充已登记。

use atlas_formula::{library, Value};

fn scalar(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

#[test]
fn fft_laws_are_the_standard_results() {
    assert_eq!(scalar("fft_flops", &[Value::Scalar(8.0)]), 12.0);
    assert!(
        (scalar("fft_spectral_error", &[Value::Scalar(4.0), Value::Scalar(0.5)]) - (-2.0f64).exp())
            .abs() < 1e-15
    );
}

#[test]
fn aliasing_error_is_not_registered() {
    assert!(library().eval("fft_aliasing_error", &[]).is_none());
}
