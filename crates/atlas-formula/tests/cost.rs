//! K5 接入：算子代价与 I/O 下界公式（`formulas/cost.atlas`）是数据，由通用求值器执行。
//!
//! 期望值全部手算闭式（FLOPs / 字节 / AI / roofline / Hong–Kung / checkpoint），
//! 不复用被测内核。
//! 不在公式语言里的部分（逐算子记账、roofline 分类、融合图谓词、域外分支）
//! 由 `atlas-cost` crate 承担，此处不冒充已登记。

use atlas_formula::{library, Value};

fn scalar(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

#[test]
fn matmul_flops_and_bytes() {
    assert!((scalar(
        "cost_matmul_flops",
        &[Value::Scalar(2.0), Value::Scalar(3.0), Value::Scalar(4.0)]
    ) - 48.0)
        .abs() < 1e-12);
    assert!((scalar(
        "cost_matmul_bytes",
        &[
            Value::Scalar(2.0),
            Value::Scalar(3.0),
            Value::Scalar(4.0),
            Value::Scalar(4.0),
        ]
    ) - 104.0)
        .abs() < 1e-12);
}

#[test]
fn arithmetic_intensity_and_machine_balance() {
    let ai = scalar(
        "cost_arithmetic_intensity",
        &[Value::Scalar(48.0), Value::Scalar(104.0)],
    );
    assert!((ai - 48.0 / 104.0).abs() < 1e-12);
    let beta = scalar(
        "cost_machine_balance",
        &[Value::Scalar(1.0e12), Value::Scalar(1.0e11)],
    );
    assert!((beta - 10.0).abs() < 1e-9);
    let attainable = scalar(
        "cost_attainable_flops",
        &[Value::Scalar(ai), Value::Scalar(1.0e12), Value::Scalar(1.0e11)],
    );
    assert!((attainable - ai * 1.0e11).abs() < 1e-3);
}

#[test]
fn io_bounds() {
    // Q_min = 8³/√16 = 128
    assert!((scalar("io_hk_bound", &[Value::Scalar(8.0), Value::Scalar(16.0)]) - 128.0).abs() < 1e-12);
    // 分块 b=2：2·64 + 2·512/2 = 640
    assert!((scalar(
        "io_blocked_matmul_q",
        &[Value::Scalar(8.0), Value::Scalar(2.0)]
    ) - 640.0)
        .abs() < 1e-12);
    // 朴素：512 + 128 = 640
    assert!((scalar("io_naive_matmul_q", &[Value::Scalar(8.0)]) - 640.0).abs() < 1e-12);
}

#[test]
fn checkpoint_closed_forms() {
    let k = scalar(
        "ckpt_k_star",
        &[Value::Scalar(12.0), Value::Scalar(100.0), Value::Scalar(1.0)],
    );
    assert!((k - 1200.0f64.sqrt()).abs() < 1e-12);
    let m = scalar(
        "ckpt_memory",
        &[
            Value::Scalar(12.0),
            Value::Scalar(100.0),
            Value::Scalar(1.0),
            Value::Scalar(k),
        ],
    );
    assert!((m - (1200.0 / k + k)).abs() < 1e-9);
}
