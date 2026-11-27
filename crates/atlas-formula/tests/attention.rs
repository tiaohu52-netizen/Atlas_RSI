//! K3 接入：注意力与位置编码闭式机理公式（`formulas/attention.atlas`）是数据，
//! 由通用求值器执行，Rust 侧没有逐算子分支。
//!
//! 期望值全部手算闭式，不复用被测内核。
//! 不在公式语言里的部分（RoPE 单频角频率的变量指数、精确混叠集）由 `atlas-attention` 承担。

use atlas_core::Unit;
use atlas_formula::{library, ArgType, Value};

fn arg(unit: &str, array: bool) -> ArgType {
    ArgType {
        unit: Unit::from_name(unit),
        array,
    }
}

fn scalar(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

#[test]
fn logit_variances() {
    assert!((scalar("arch_logit_variance_scaled", &[Value::Scalar(2.0)]) - 4.0).abs() < 1e-12);
    assert!((scalar(
        "arch_logit_variance_unscaled",
        &[Value::Scalar(2.0), Value::Scalar(8.0)]
    ) - 32.0)
        .abs() < 1e-12);
}

#[test]
fn saturation_and_entropy_bounds() {
    // n=100, δ=0.05 ⇒ ln(99·0.95/0.05)
    let r = scalar(
        "arch_saturation_threshold",
        &[Value::Scalar(100.0), Value::Scalar(0.05)],
    );
    assert!((r - (99.0f64 * 0.95 / 0.05).ln()).abs() < 1e-12);
    // n=100, R=0 ⇒ ln(100)
    let h = scalar(
        "arch_entropy_lower_bound",
        &[Value::Scalar(100.0), Value::Scalar(0.0)],
    );
    assert!((h - 100.0f64.ln()).abs() < 1e-12);
}

#[test]
fn linear_attention_bounds() {
    assert!((scalar(
        "arch_linear_attention_rank_bound",
        &[Value::Scalar(64.0), Value::Scalar(32.0)]
    ) - 32.0)
        .abs() < 1e-12);
    let duality = scalar(
        "arch_linear_attention_duality_sqrt",
        &[Value::Scalar(64.0), Value::Scalar(32.0)],
    );
    assert!((duality - (64.0f64 * 32.0).sqrt()).abs() < 1e-12);
}

#[test]
fn gqa_cache_and_compression() {
    let kv = scalar(
        "arch_gqa_kv_cache_bytes",
        &[
            Value::Scalar(8.0),
            Value::Scalar(128.0),
            Value::Scalar(2.0),
        ],
    );
    assert!((kv - 4096.0).abs() < 1e-12);
    let mha = scalar(
        "arch_gqa_mha_cache_bytes",
        &[
            Value::Scalar(32.0),
            Value::Scalar(128.0),
            Value::Scalar(2.0),
        ],
    );
    assert!((mha - 16384.0).abs() < 1e-12);
    let ratio = scalar(
        "arch_gqa_compression_ratio",
        &[Value::Scalar(32.0), Value::Scalar(8.0)],
    );
    assert!((ratio - 4.0).abs() < 1e-12);
    assert_eq!(
        library()
            .return_unit(
                "arch_gqa_compression_ratio",
                &[arg("scalar", false), arg("scalar", false)],
            )
            .unwrap()
            .unwrap(),
        Unit::from_name("ratio")
    );
}
