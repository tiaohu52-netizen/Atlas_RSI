//! K32 接入：稀疏恢复公式（`formulas/csrec.atlas`）是数据。
//!
//! 期望值全部手算闭式，不复用被测内核。
//! 不在公式语言里的部分（互相干、RIP 计算、Donoho–Tanner 相变、域外分支）由
//! `atlas-csrec` 承担，此处不冒充已登记。

use atlas_formula::{library, Value};

fn scalar(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

#[test]
fn uniqueness_bound_is_elad_bruckstein() {
    let bound = scalar("csrec_l0_uniqueness_bound", &[Value::Scalar(0.6)]);
    assert!((bound - 4.0 / 3.0).abs() < 1e-15, "{bound}");
}

#[test]
fn rip_threshold_is_candes() {
    let threshold = scalar("csrec_rip_l1_threshold", &[]);
    assert!((threshold - 0.4142135623730951).abs() < 1e-15, "{threshold}");
}

#[test]
fn coherence_and_dt_are_not_registered() {
    for name in ["csrec_mutual_coherence", "csrec_dt_phase_transition"] {
        assert!(library().eval(name, &[]).is_none(), "{name} 不应被登记");
    }
}
