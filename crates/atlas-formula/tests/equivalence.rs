//! K6 接入：实现等价性公式（`formulas/equivalence.atlas`）是数据，由通用求值器执行。
//!
//! 期望值全部手算闭式（对称相对分歧 `2‖xp−xq‖/(‖xp‖+‖xq‖)`、前向误差、覆盖比），
//! 不复用被测内核。
//! 不在公式语言里的部分（后向误差残差、归因规则、bootstrap CI、精确符号检验、
//! 域外分支）由 `atlas-equivalence` crate 承担，此处不冒充已登记。

use atlas_formula::{library, Value};

fn ratio(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

#[test]
fn forward_divergence_is_the_symmetric_relative_difference() {
    // ‖(1,0)−(1,1)‖ = 1；2·1/(1+√2) = 2(√2−1)
    let fd = ratio(
        "equiv_forward_divergence",
        &[
            Value::Vector(vec![1.0, 0.0]),
            Value::Vector(vec![1.0, 1.0]),
        ],
    );
    assert!((fd - 2.0 * (2.0f64.sqrt() - 1.0)).abs() < 1e-12, "{fd}");
    // 完全一致 ⇒ 0
    let zero = ratio(
        "equiv_forward_divergence",
        &[
            Value::Vector(vec![1.0, 2.0, 3.0]),
            Value::Vector(vec![1.0, 2.0, 3.0]),
        ],
    );
    assert!(zero.abs() < 1e-15, "{zero}");
    // 符号对称：交换两侧结果不变
    let swapped = ratio(
        "equiv_forward_divergence",
        &[
            Value::Vector(vec![1.0, 1.0]),
            Value::Vector(vec![1.0, 0.0]),
        ],
    );
    assert!((fd - swapped).abs() < 1e-12, "{fd} vs {swapped}");
}

#[test]
fn forward_error_is_relative_to_reference() {
    let exact = ratio(
        "equiv_forward_error",
        &[
            Value::Vector(vec![1.0, 0.0]),
            Value::Vector(vec![1.0, 0.0]),
        ],
    );
    assert!(exact.abs() < 1e-15, "{exact}");
    // ‖(1,1)−(1,0)‖/‖(1,0)‖ = 1
    let one = ratio(
        "equiv_forward_error",
        &[
            Value::Vector(vec![1.0, 1.0]),
            Value::Vector(vec![1.0, 0.0]),
        ],
    );
    assert!((one - 1.0).abs() < 1e-12, "{one}");
    // ‖(3,4)−(0,0)‖/‖(0,0)‖ 不在定义域（零参照），不在此断言。
}

#[test]
fn coverage_excludes_missing_from_the_denominator() {
    let half = ratio(
        "equiv_coverage",
        &[
            Value::Scalar(2.0),
            Value::Scalar(4.0),
            Value::Scalar(0.0),
        ],
    );
    assert!((half - 0.5).abs() < 1e-12, "{half}");
    // missing 从分母里剔除：2/(4−1) = 2/3
    let two_thirds = ratio(
        "equiv_coverage",
        &[
            Value::Scalar(2.0),
            Value::Scalar(4.0),
            Value::Scalar(1.0),
        ],
    );
    assert!((two_thirds - 2.0 / 3.0).abs() < 1e-12, "{two_thirds}");
    // 分母为 0（total − missing = 0）⇒ 公式求值器直接拒绝，不返回 0：
    // 域外分支由 crate 产出 undetermined，公式只表达定义域内的数学。
    assert!(library()
        .eval(
            "equiv_coverage",
            &[
                Value::Scalar(0.0),
                Value::Scalar(4.0),
                Value::Scalar(4.0),
            ]
        )
        .unwrap()
        .is_err());
}
