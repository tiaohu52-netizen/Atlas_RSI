//! 与手算值逐条核对：负载和、CV、iid-null 参照、容量—丢弃曲线、熵与死专家。
//!
//! 每个断言都给出手算期望值与容差，不改判据、不放宽断言。

use atlas_formula::Value;
use serde_json::json;

use super::helpers::{eval_scalar_independent, request};
use crate::moe::*;
#[test]
pub(super) fn loads_sum_to_t_k() {
    // 恒等式 1.3：Σ_e L_e = T·k。
    let logits = vec![
        vec![3.0, 1.0, 0.0],
        vec![0.5, 2.0, 1.0],
        vec![1.0, 1.0, 4.0],
    ];
    let loads = top_k_loads(&logits, 2).unwrap();
    assert_eq!(loads.iter().sum::<f64>(), 3.0 * 2.0);
    // 逐行 top-2：{0,1}、{1,2}、{0,2} ⇒ L = (2,2,2)。
    assert_eq!(loads, vec![2.0, 2.0, 2.0]);
}

#[test]
pub(super) fn cv_matches_hand_values() {
    // kernel.md §8：T=4,E=2,k=1，L=(2,2) ⇒ CV = 0。
    let stats = load_stats(&[2.0, 2.0], 2, 4.0).unwrap();
    assert!(stats.load_cv.abs() < 1e-15, "{}", stats.load_cv);
    // L=(3,1) ⇒ CV = sqrt(2·(0.5625+0.0625)−1) = 0.5。
    let stats = load_stats(&[3.0, 1.0], 2, 4.0).unwrap();
    assert!((stats.load_cv - 0.5).abs() < 1e-15, "{}", stats.load_cv);
    // 占比与死专家。
    assert_eq!(stats.dead_experts, 0);
    assert!((stats.max_share - 0.75).abs() < 1e-15);
    assert!((stats.min_share - 0.25).abs() < 1e-15);
}

#[test]
pub(super) fn null_cv_and_dead_match_hand_values() {
    // kernel.md §8：T=8,E=4,k=2 ⇒ E[load_cv²] = (4−2)/(8·2) = 0.125 ⇒ CV_null = 0.353553…
    let cv = null_cv(4.0, 2.0, 8.0).unwrap();
    assert!((cv - 0.125f64.sqrt()).abs() < 1e-15, "{cv}");
    // T=16,E=16,k=1 ⇒ E[dead] = 16·(15/16)^16 = 5.699…
    let dead = null_dead_expectation(16.0, 1.0, 16.0).unwrap();
    let expected = 16.0 * (15.0f64 / 16.0).powi(16);
    assert!((dead - expected).abs() < 1e-12, "{dead} vs {expected}");
    // k = E ⇒ P(dead) = 0（精确）。
    assert_eq!(null_dead_expectation(8.0, 8.0, 3.0).unwrap(), 0.0);
}

#[test]
pub(super) fn null_drop_expectation_matches_hand_values() {
    // kernel.md §8：T=4,E=2,k=1,c=1 ⇒ C=2；E[max(0,L−2)] = 4/16+2/16 = 0.375；
    // E[δ] = 2·0.375/4 = 0.1875。
    let delta = null_drop_expectation(2.0, 1.0, 4, 1.0, CapacityConvention::PerExpertReal).unwrap();
    assert!((delta - 0.1875).abs() < 1e-15, "{delta}");
    // T=8,E=4,k=2,c=1 ⇒ C=4；E[max(0,L−4)] = 140/256 = 0.546875；E[δ] = 4·0.546875/16。
    let delta = null_drop_expectation(4.0, 2.0, 8, 1.0, CapacityConvention::PerExpertReal).unwrap();
    assert!((delta - 0.13671875).abs() < 1e-15, "{delta}");
}

#[test]
pub(super) fn capacity_and_drop_curve_match_hand_values() {
    let loads = [6.0, 4.0, 4.0, 2.0];
    // c* = 4·6/16 = 1.5。
    assert!((min_zero_drop_capacity(&loads, 8.0, 2.0, 4.0).unwrap() - 1.5).abs() < 1e-15);
    // c=1（C=4）⇒ δ = (6−4)/16 = 0.125。
    let delta = drop_rate(
        &loads,
        1.0,
        CapacityConvention::PerExpertReal,
        8.0,
        2.0,
        4.0,
    )
    .unwrap();
    assert!((delta - 0.125).abs() < 1e-15, "{delta}");
    // c=1.25（C=5）⇒ δ = (6−5)/16 = 0.0625。
    let delta = drop_rate(
        &loads,
        1.25,
        CapacityConvention::PerExpertReal,
        8.0,
        2.0,
        4.0,
    )
    .unwrap();
    assert!((delta - 0.0625).abs() < 1e-15, "{delta}");
    // c=0.75（C=3）⇒ δ = ((6−3)+(4−3)+(4−3))/16 = 5/16 = 0.3125。
    let delta = drop_rate(
        &loads,
        0.75,
        CapacityConvention::PerExpertReal,
        8.0,
        2.0,
        4.0,
    )
    .unwrap();
    assert!((delta - 0.3125).abs() < 1e-15, "{delta}");
    // c ≥ c* ⇒ δ = 0。
    assert!(
        drop_rate(
            &loads,
            1.5,
            CapacityConvention::PerExpertReal,
            8.0,
            2.0,
            4.0
        )
        .unwrap()
        .abs()
            < 1e-15
    );
}

#[test]
pub(super) fn entropy_and_effective_experts_match_hand_values() {
    // (6,4,4,2)/16 ⇒ q=(0.375,0.25,0.25,0.125)；独立手算（Python math，左 fold 一致）：
    // H = 1.3208883431493221，H/ln4 = 0.9528195311147832，exp(H) = 3.7467482975009925。
    let stats = load_stats(&[6.0, 4.0, 4.0, 2.0], 4, 16.0).unwrap();
    assert_eq!(stats.shares, vec![0.375, 0.25, 0.25, 0.125]);
    assert!(
        (stats.entropy_nats - 1.3208883431493221).abs() < 1e-12,
        "{}",
        stats.entropy_nats
    );
    assert!(
        (stats.entropy_norm - 0.9528195311147832).abs() < 1e-12,
        "{}",
        stats.entropy_norm
    );
    assert!(
        (stats.effective_experts - 3.7467482975009925).abs() < 1e-12,
        "{}",
        stats.effective_experts
    );
}

#[test]
pub(super) fn dead_experts_and_fraction_match_hand_values() {
    // (3,0,1,0)/4：2 个死专家 ⇒ dead_fraction = 0.5；H = −(0.75 ln 0.75 + 0.25 ln 0.25)。
    let stats = load_stats(&[3.0, 0.0, 1.0, 0.0], 4, 4.0).unwrap();
    assert_eq!(stats.dead_experts, 2);
    assert!((stats.dead_fraction - 0.5).abs() < 1e-15);
    assert!((stats.max_share - 0.75).abs() < 1e-15);
    assert!(stats.min_share.abs() < 1e-15);
    assert!(
        (stats.entropy_nats - 0.5623351446188083).abs() < 1e-12,
        "{}",
        stats.entropy_nats
    );
    assert!((stats.effective_experts - 1.7547653506033232).abs() < 1e-12);
}

#[test]
pub(super) fn dropped_assignments_match_hand_values() {
    let loads = [6.0, 4.0, 4.0, 2.0];
    // C=4 ⇒ 2；C=3 ⇒ 3+1+1 = 5；C=6 ⇒ 0。
    assert!((dropped_assignments(&loads, 4.0).unwrap() - 2.0).abs() < 1e-15);
    assert!((dropped_assignments(&loads, 3.0).unwrap() - 5.0).abs() < 1e-15);
    assert!(dropped_assignments(&loads, 6.0).unwrap().abs() < 1e-15);
}

#[test]
pub(super) fn single_expert_entropy_norm_uses_domain_convention() {
    // E=1：ln E = 0，crate 约定 ln_e := 1 ⇒ H_norm = H = 0；其余读数手算。
    let stats = load_stats(&[4.0], 1, 4.0).unwrap();
    assert_eq!(stats.entropy_nats, 0.0);
    assert_eq!(stats.entropy_norm, 0.0);
    assert_eq!(stats.effective_experts, 1.0);
    assert_eq!(stats.dead_experts, 0);
    assert_eq!(stats.load_cv, 0.0);
    assert_eq!(stats.max_share, 1.0);
    assert_eq!(stats.min_share, 1.0);
    // E=1 的归一化熵是域约定，不冒充公式绑定。
    let load = evaluate_moe_load(&request(json!({
        "loads": [4.0], "n_experts": 1, "n_tokens": 4, "top_k": 1,
        "capacity_factor": 1.0, "capacity_convention": "per_expert_real", "load_weighting": "count"
    })))
    .unwrap();
    assert_eq!(load.status, "ready", "{load:#?}");
    assert!(load.provenance["formula_bindings"]
        .get("entropy_norm")
        .is_none());
}

#[test]
pub(super) fn null_dead_expectation_matches_independent_power() {
    // T=8,E=4,k=2：E[dead] = 4·(1/2)^8 = 0.015625（独立幂运算，不经 exp∘log）。
    let dead = null_dead_expectation(4.0, 2.0, 8.0).unwrap();
    assert!((dead - 4.0 * (0.5f64).powi(8)).abs() < 1e-15, "{dead}");
}

#[test]
pub(super) fn null_drop_outer_scaling_matches_hand_binomial() {
    // T=8,E=4,k=2,c=1 ⇒ C=4，p=1/2。独立二项系数（不递推）：
    // C(8,5)=56, C(8,6)=28, C(8,7)=8, C(8,8)=1 ⇒ excess = (56+56+24+4)/256 = 0.546875。
    let excess: f64 = (1.0 * 56.0 + 2.0 * 28.0 + 3.0 * 8.0 + 4.0 * 1.0) / 256.0;
    assert!((excess - 0.546875).abs() < 1e-15);
    let delta = null_drop_expectation(4.0, 2.0, 8, 1.0, CapacityConvention::PerExpertReal).unwrap();
    assert!((delta - 4.0 * excess / 16.0).abs() < 1e-15, "{delta}");
    // 外层换算公式独立取值对账：4·0.546875/16 = 0.13671875。
    let scaled = eval_scalar_independent(
        "moe_null_drop_expectation",
        &[
            Value::Scalar(4.0),
            Value::Scalar(16.0),
            Value::Scalar(excess),
        ],
    );
    assert!((scaled - 0.13671875).abs() < 1e-15, "{scaled}");
}
