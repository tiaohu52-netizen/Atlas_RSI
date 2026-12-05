//! 调度器：预算停止、GPU 预算、seed 决定性与铺开阶段。

use crate::{
    Budget, Factor, FactorRole, FactorValue, HypothesisSpace, Scheduler, SchedulerConfig, StopReason,
};

use super::fixtures::{base_request, outcome, sample_space, text};

// -----------------------------------------------------------------------
// 负例 5：超预算停止（EXPLORE §3 验收 3）
// -----------------------------------------------------------------------

#[test]
fn budget_stops_the_scheduler() {
    let mut scheduler = Scheduler::new(
        sample_space(),
        42,
        Budget::new(1),
        SchedulerConfig::default(),
        base_request(),
    );
    let first = scheduler
        .next_experiment()
        .expect("规划应成功")
        .expect("应有一个计划");
    scheduler.record(outcome(1.0)).expect("记录应成功");
    let second = scheduler.next_experiment().expect("规划不应报错");
    assert!(second.is_none(), "超过预算后必须停");
    assert_eq!(
        scheduler.stop_reason(),
        Some(StopReason::BudgetExhausted),
        "停止原因应是预算用尽"
    );
    assert!(
        scheduler.stop_why().contains("已达预算"),
        "停止原因要写进记录：{}",
        scheduler.stop_why()
    );
    assert_eq!(scheduler.experiments().len(), 1);
    assert_eq!(first.id, "exp-0001");
}

#[test]
fn gpu_budget_stops_the_scheduler() {
    let mut scheduler = Scheduler::new(
        sample_space(),
        42,
        Budget::with_gpu(100, 3),
        SchedulerConfig::default(),
        base_request(),
    );
    scheduler.next_experiment().expect("规划应成功");
    scheduler.record(outcome(1.0)).expect("记录应成功");
    scheduler.next_experiment().expect("规划应成功");
    scheduler.record(outcome(1.0)).expect("记录应成功");
    scheduler.next_experiment().expect("规划应成功");
    scheduler.record(outcome(1.0)).expect("记录应成功");
    assert!(scheduler.next_experiment().expect("规划不应报错").is_none());
    assert_eq!(scheduler.stop_reason(), Some(StopReason::BudgetExhausted));
}

// -----------------------------------------------------------------------
// 负例 6：seed 决定性（EXPLORE §3 验收 2）
// -----------------------------------------------------------------------

/// 三因子的空间：局部搜索阶段会出现「两个因子方差并列」的平局。
fn tie_space() -> HypothesisSpace {
    HypothesisSpace::new(vec![
        Factor {
            name: "alpha".to_string(),
            values: vec![text("none"), text("a1")],
            role: FactorRole::Adapter,
        },
        Factor {
            name: "beta".to_string(),
            values: vec![text("none"), text("b1")],
            role: FactorRole::Adapter,
        },
        Factor {
            name: "gamma".to_string(),
            values: vec![text("none"), text("g1")],
            role: FactorRole::Adapter,
        },
    ])
    .expect("空间合法")
}

/// 两个因子的空间：局部搜索阶段不会有平局（alpha 的方差明显更大，
/// 而唯一还有未测邻居的因子是 beta）。
fn no_tie_space() -> HypothesisSpace {
    HypothesisSpace::new(vec![
        Factor {
            name: "alpha".to_string(),
            values: vec![text("none"), text("a1")],
            role: FactorRole::Adapter,
        },
        Factor {
            name: "beta".to_string(),
            values: vec![text("none"), text("b1")],
            role: FactorRole::Adapter,
        },
    ])
    .expect("空间合法")
}

/// 跑一遍，返回每一步的 (实验 id, 假设点键, 为什么)。
fn run_space(space: HypothesisSpace, seed: u64) -> Vec<(String, String, String)> {
    let mut scheduler = Scheduler::new(
        space,
        seed,
        Budget::new(64),
        SchedulerConfig::default(),
        base_request(),
    );
    let mut trace = Vec::new();
    loop {
        let next = match scheduler.next_experiment() {
            Ok(Some(next)) => next,
            Ok(None) => break,
            Err(error) => panic!("规划不应报错：{error}"),
        };
        let score = match next.point.get("alpha") {
            Some(value) if *value == text("a1") => 5.0,
            _ => 1.0,
        };
        trace.push((next.id.clone(), next.point.key(), next.why.clone()));
        scheduler.record(outcome(score)).expect("记录应成功");
    }
    trace
}

#[test]
fn same_seed_gives_same_sequence() {
    let first = run_space(tie_space(), 42);
    let second = run_space(tie_space(), 42);
    assert_eq!(first, second, "同 seed ⇒ 同实验序列（可回放）");
}

#[test]
fn different_seeds_agree_when_no_tie() {
    let first = run_space(no_tie_space(), 42);
    let second = run_space(no_tie_space(), 7);
    assert_eq!(
        first, second,
        "没有并列时 seed 不应影响序列（seed 只用来打破并列）"
    );
}

#[test]
fn tie_break_is_recorded_with_the_seed() {
    let trace = run_space(tie_space(), 42);
    let tie_why = trace
        .iter()
        .find(|(_, _, why)| why.contains("局部搜索"))
        .map(|(_, _, why)| why.clone())
        .expect("应有一次局部搜索");
    assert!(tie_why.contains("并列最大"), "并列必须写进 why：{tie_why}");
    assert!(
        tie_why.contains("seed 42"),
        "并列时必须记下用了哪个 seed：{tie_why}"
    );
}

#[test]
fn spread_phase_covers_every_factor_value() {
    let space = sample_space();
    let steps = space.one_factor_at_a_time();
    // adapter 有 2 个取值、base_bits 有 2 个取值，基线各取 1 个
    // ⇒ 铺开步数 = (2-1) + (2-1) = 2。
    assert_eq!(steps.len(), 2);
    assert_eq!(steps[0].factor, "adapter");
    assert_eq!(steps[1].factor, "base_bits");
    // 基线是每个因子的第一个取值。
    assert_eq!(steps[0].baseline_value, text("none"));
    assert_eq!(steps[1].baseline_value, FactorValue::Int(8));
}

