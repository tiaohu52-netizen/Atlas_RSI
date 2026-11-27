//! K69 接入：MoE 路由负载与容量公式（`formulas/moe.atlas`）是数据，由通用求值器执行。
//!
//! 期望值全部取自 K69 `kernel.md` §8 的手算对照表，不复用被测内核。
//! 不在公式语言里的部分（top-k 组合、二项有限和、`E[dead]` 的变量指数幂、
//! token 级丢弃率、域外分支）由 `atlas-moe` 承担，此处不冒充已登记。

use atlas_formula::{library, Value};

fn scalar(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

fn vector(name: &str, args: &[Value]) -> Vec<f64> {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Vector(values) => values,
        other => panic!("{name} 应返回向量，得到 {other:?}"),
    }
}

/// kernel.md §8 的对照场景：`T=8, E=4, k=2`，负载 `(6,4,4,2)`。
fn shares() -> Vec<f64> {
    vec![6.0 / 16.0, 4.0 / 16.0, 4.0 / 16.0, 2.0 / 16.0]
}

#[test]
fn load_share_is_the_normalized_histogram() {
    let got = vector(
        "moe_load_share",
        &[
            Value::Vector(vec![6.0, 4.0, 4.0, 2.0]),
            Value::Scalar(16.0),
        ],
    );
    for (a, b) in got.iter().zip(shares().iter()) {
        assert!((a - b).abs() < 1e-15, "{a} vs {b}");
    }
}

#[test]
fn entropy_and_effective_experts_match_hand_arithmetic() {
    let s = shares();
    // H = −Σ q ln q。
    let expected: f64 = s.iter().map(|q| -q * q.ln()).sum();
    let got = scalar(
        "moe_entropy_nats",
        &[Value::Vector(s.clone()), Value::Scalar(1e-300)],
    );
    assert!((got - expected).abs() < 1e-15, "{got} vs {expected}");
    // H_norm = H / ln 4。
    let norm = scalar(
        "moe_entropy_norm",
        &[
            Value::Vector(s.clone()),
            Value::Scalar(4.0),
            Value::Scalar(1e-300),
        ],
    );
    assert!((norm - expected / 4.0f64.ln()).abs() < 1e-15, "{norm}");
    // N_eff = exp(H)。
    let effective = scalar(
        "moe_effective_experts",
        &[Value::Vector(s.clone()), Value::Scalar(1e-300)],
    );
    assert!((effective - expected.exp()).abs() < 1e-12, "{effective}");
}

#[test]
fn load_cv_matches_routestat_formula() {
    // CV = sqrt(4·Σq² − 1)（与 routestat `load_cv` 逐字一致）。
    let s = shares();
    let sum_sq: f64 = s.iter().map(|q| q * q).sum();
    let expected = (4.0 * sum_sq - 1.0).max(0.0).sqrt();
    let got = scalar(
        "moe_load_cv",
        &[Value::Vector(s.clone()), Value::Scalar(4.0)],
    );
    assert!((got - expected).abs() < 1e-15, "{got} vs {expected}");
    // 完全均衡 ⇒ 0。
    let uniform = scalar(
        "moe_load_cv",
        &[Value::Vector(vec![0.25, 0.25, 0.25, 0.25]), Value::Scalar(4.0)],
    );
    assert!(uniform.abs() < 1e-15, "{uniform}");
    // kernel.md §8：T=4,E=2,k=1，L=(3,1) ⇒ q=(0.75,0.25) ⇒ CV = 0.5。
    let two = scalar(
        "moe_load_cv",
        &[Value::Vector(vec![0.75, 0.25]), Value::Scalar(2.0)],
    );
    assert!((two - 0.5).abs() < 1e-15, "{two}");
}

#[test]
fn dead_share_and_share_extremes() {
    let dead = scalar("moe_dead_experts", &[Value::Vector(vec![3.0, 0.0, 1.0, 0.0])]);
    assert!((dead - 2.0).abs() < 1e-15, "{dead}");
    let fraction = scalar(
        "moe_dead_fraction",
        &[Value::Vector(vec![3.0, 0.0, 1.0, 0.0])],
    );
    assert!((fraction - 0.5).abs() < 1e-15, "{fraction}");
    let max_share = scalar("moe_max_share", &[Value::Vector(vec![6.0, 4.0, 4.0, 2.0])]);
    assert!((max_share - 0.375).abs() < 1e-15, "{max_share}");
    let min_share = scalar("moe_min_share", &[Value::Vector(vec![6.0, 4.0, 4.0, 2.0])]);
    assert!((min_share - 0.125).abs() < 1e-15, "{min_share}");
}

#[test]
fn capacity_and_min_zero_drop_match_hand_values() {
    // C(c=1) = 1·8·2/4 = 4。
    let capacity = scalar(
        "moe_capacity_per_expert",
        &[
            Value::Scalar(1.0),
            Value::Scalar(8.0),
            Value::Scalar(2.0),
            Value::Scalar(4.0),
        ],
    );
    assert!((capacity - 4.0).abs() < 1e-15, "{capacity}");
    // c* = max L / (T·k/E) = 6/4 = 1.5。
    let balanced = scalar(
        "moe_capacity_per_expert",
        &[
            Value::Scalar(1.0),
            Value::Scalar(8.0),
            Value::Scalar(2.0),
            Value::Scalar(4.0),
        ],
    );
    let c_star = scalar(
        "moe_min_zero_drop_capacity",
        &[Value::Vector(vec![6.0, 4.0, 4.0, 2.0]), Value::Scalar(balanced)],
    );
    assert!((c_star - 1.5).abs() < 1e-15, "{c_star}");
    // δ(c=1) = (6−4)/16 = 0.125。
    let delta = scalar(
        "moe_drop_rate",
        &[
            Value::Vector(vec![6.0, 4.0, 4.0, 2.0]),
            Value::Vector(vec![4.0, 4.0, 4.0, 4.0]),
        ],
    );
    assert!((delta - 0.125).abs() < 1e-15, "{delta}");
    // c=0.75 ⇒ C=3 ⇒ δ = 5/16 = 0.3125。
    let delta = scalar(
        "moe_drop_rate",
        &[
            Value::Vector(vec![6.0, 4.0, 4.0, 2.0]),
            Value::Vector(vec![3.0, 3.0, 3.0, 3.0]),
        ],
    );
    assert!((delta - 0.3125).abs() < 1e-15, "{delta}");
}

#[test]
fn null_cv_and_aux_reference() {
    // CV_null = sqrt((4−2)/(8·2)) = sqrt(0.125)。
    let null_cv = scalar(
        "moe_null_cv",
        &[Value::Scalar(4.0), Value::Scalar(2.0), Value::Scalar(8.0)],
    );
    assert!((null_cv - 0.125f64.sqrt()).abs() < 1e-15, "{null_cv}");
    // 均匀路由参照 α·k（**不是下界**）。
    let reference = scalar(
        "moe_aux_uniform_reference",
        &[Value::Scalar(6.0), Value::Scalar(0.1)],
    );
    assert!((reference - 0.6).abs() < 1e-15, "{reference}");
}
