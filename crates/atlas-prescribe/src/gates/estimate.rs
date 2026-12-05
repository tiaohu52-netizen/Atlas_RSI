//! 剖面与停机护栏的组装。
//!
//! 剖面记录的是**任务需求**，不是方法预测的改变量；M1 的 `basis`
//! 固定为 `task_need_prior`，训练后实测 Δ 属于审计阶段。
//! 停机规则在处方里只声明、不执行，状态明确写 `declared_not_measured`。

use crate::plan::{Objective, ProfileEstimate, StopRules};

use super::needs::RungNeeds;
use super::UNMEASURED_RUNGS;

pub(crate) fn build_profile(
    needs: &RungNeeds,
    objective: &Objective,
    basis: &str,
) -> ProfileEstimate {
    let target = objective.target_rungs.clone();
    let mut measured = Vec::new();
    let mut measured_need: Vec<f64> = Vec::new();
    let mut unmeasured = Vec::new();
    for r in &target {
        if let Some(value) = needs.get(r) {
            measured.push(r.clone());
            measured_need.push(value);
        } else {
            unmeasured.push(r.clone());
        }
    }
    // R3/R4 即使不在目标里，也作为 M1 的已知缺口列出。
    for r in UNMEASURED_RUNGS {
        if !unmeasured.iter().any(|x| x == r) {
            unmeasured.push(r.to_string());
        }
    }
    let alignment = if measured_need.is_empty() {
        None
    } else {
        let need = &measured_need;
        let sq: f64 = need.iter().map(|v| v * v).sum();
        if sq > 0.0 {
            Some(need.iter().sum::<f64>() / (measured.len() as f64 * sq).sqrt())
        } else {
            None
        }
    };
    ProfileEstimate {
        rungs: needs.measured_map(),
        measured,
        unmeasured,
        target,
        alignment,
        basis: basis.to_string(),
    }
}

pub(crate) fn stop_rules(objective: &Objective) -> StopRules {
    StopRules {
        kappa_flip: true,
        rung_guard: objective.must_not_degrade.clone(),
        reachability_floor: objective.reachability_floor,
        status: "declared_not_measured".to_string(),
    }
}
