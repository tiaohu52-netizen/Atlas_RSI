//! K2 接入：低秩界公式（`formulas/lowrank.atlas`）是数据，由通用求值器执行。
//!
//! 期望值全部手算闭式（Eckart–Young / Weyl / Davis–Kahan），不复用被测内核。
//! 不在公式语言里的部分（Frobenius/核范数尾部、r_min 扫描、结构约束最优）
//! 由 `atlas-lowrank` crate 承担，此处不冒充已登记。

use atlas_core::Unit;
use atlas_formula::{library, ArgType, Rank, ShapedArg, Value};

fn shaped(unit: &str, rank: Rank) -> ShapedArg {
    ShapedArg {
        unit: Unit::from_name(unit),
        rank,
    }
}

#[test]
fn spectral_tail_is_the_rth_sorted_value() {
    let lib = library();
    // σ = [2, 1, 0.5, 0.25]（降序）
    let sigma = Value::Vector(vec![2.0, 1.0, 0.5, 0.25]);
    let value = lib
        .eval("lowrank_tail_spectral", &[sigma, Value::Scalar(2.0)])
        .unwrap()
        .unwrap();
    assert_eq!(value, Value::Scalar(0.5));
    assert_eq!(
        lib.return_unit_ranked(
            "lowrank_tail_spectral",
            &[shaped("variance", Rank::Vector), shaped("index", Rank::Scalar)],
        )
        .unwrap()
        .unwrap(),
        Unit::from_name("variance")
    );
}

#[test]
fn rank_interval_counts_weyl_bounds() {
    let lib = library();
    let sigma = Value::Vector(vec![5.0, 4.0, 3.0, 2.0, 1.0]);
    let hi = lib
        .eval(
            "lowrank_rank_interval_hi",
            &[sigma.clone(), Value::Scalar(2.5), Value::Scalar(0.6)],
        )
        .unwrap()
        .unwrap();
    assert_eq!(hi, Value::Scalar(2.0));
    let lo = lib
        .eval(
            "lowrank_rank_interval_lo",
            &[sigma, Value::Scalar(2.5), Value::Scalar(0.6)],
        )
        .unwrap()
        .unwrap();
    assert_eq!(lo, Value::Scalar(4.0));
    assert_eq!(
        lib.return_unit(
            "lowrank_rank_interval_hi",
            &[
                ArgType { unit: Unit::from_name("variance"), array: true },
                ArgType { unit: Unit::from_name("variance"), array: false },
                ArgType { unit: Unit::from_name("variance"), array: false },
            ],
        )
        .unwrap()
        .unwrap(),
        Unit::Count
    );
}

#[test]
fn subspace_bound_is_eta_over_gap_minus_eta() {
    let lib = library();
    let value = lib
        .eval(
            "lowrank_subspace_bound",
            &[Value::Scalar(0.5), Value::Scalar(0.2)],
        )
        .unwrap()
        .unwrap();
    // 0.2 / (0.5 − 0.2) = 2/3
    match value {
        Value::Scalar(v) => assert!((v - 2.0 / 3.0).abs() < 1e-12),
        other => panic!("应返回标量，得到 {other:?}"),
    }
    assert_eq!(
        lib.return_unit(
            "lowrank_subspace_bound",
            &[ArgType { unit: Unit::from_name("ratio"), array: false }, ArgType { unit: Unit::from_name("ratio"), array: false }],
        )
        .unwrap()
        .unwrap(),
        Unit::from_name("ratio")
    );
}
