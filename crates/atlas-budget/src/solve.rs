//! 求解核心：分类 → 比值排序 → LP 上界 / 贪心下界 → （可行时）精确 DP。
//!
//! 关键不等式（对任意实例成立）：
//! `LB_greedy ≤ OPT ≤ UB_lp`，因此 `gap = UB_lp - LB_greedy ≥ 0`。
//! 只有 DP 状态空间 `n × (B/gcd(c_i) + 1) ≤ max_exact_states` 时才求精确解；
//! 否则明确标 `heuristic`，不把「没证明最优」说成最优。

use std::collections::BTreeSet;

use crate::schema::{
    BudgetBound, BudgetItem, BudgetProblem, BudgetSolution, ExcludeReason, ExcludedItem,
    SelectedItem, SolveMethod, SolveStatus, SCHEMA_PROBLEM, SCHEMA_SOLUTION,
};
use crate::{BudgetError, DEFAULT_MAX_EXACT_STATES};

fn ratio(item: &BudgetItem) -> f64 {
    item.benefit / item.cost_bytes as f64
}

fn gcd(a: u64, b: u64) -> u64 {
    let (mut a, mut b) = (a, b);
    while b != 0 {
        let tmp = a % b;
        a = b;
        b = tmp;
    }
    a
}

fn selected_of(item: &BudgetItem, with_ratio: bool) -> SelectedItem {
    SelectedItem {
        id: item.id.clone(),
        cost_bytes: item.cost_bytes,
        benefit: item.benefit,
        ratio: if with_ratio && item.cost_bytes > 0 {
            Some(ratio(item))
        } else {
            None
        },
    }
}

/// 求解预算分配。
pub fn solve(problem: &BudgetProblem) -> Result<BudgetSolution, BudgetError> {
    if problem.schema != SCHEMA_PROBLEM {
        return Err(BudgetError::UnknownSchema {
            expected: SCHEMA_PROBLEM,
            got: problem.schema.clone(),
        });
    }
    let max_states = problem.max_exact_states.unwrap_or(DEFAULT_MAX_EXACT_STATES);
    if max_states == 0 {
        return Err(BudgetError::InvalidMaxStates(0));
    }

    let mut seen = BTreeSet::new();
    for item in &problem.items {
        if !seen.insert(item.id.as_str()) {
            return Err(BudgetError::DuplicateId(item.id.clone()));
        }
        if !item.benefit.is_finite() {
            return Err(BudgetError::NonFiniteBenefit {
                id: item.id.clone(),
                value: item.benefit,
            });
        }
    }

    let budget = problem.budget_bytes;
    let mut auto: Vec<&BudgetItem> = Vec::new();
    let mut excluded: Vec<ExcludedItem> = Vec::new();
    let mut candidates: Vec<&BudgetItem> = Vec::new();

    for item in &problem.items {
        if item.benefit <= 0.0 {
            excluded.push(ExcludedItem {
                id: item.id.clone(),
                reason: ExcludeReason::NonPositiveBenefit,
            });
        } else if item.cost_bytes == 0 {
            auto.push(item);
        } else if item.cost_bytes > budget {
            excluded.push(ExcludedItem {
                id: item.id.clone(),
                reason: ExcludeReason::OverBudget,
            });
        } else {
            candidates.push(item);
        }
    }

    candidates.sort_by(|a, b| {
        ratio(b)
            .total_cmp(&ratio(a))
            .then_with(|| a.cost_bytes.cmp(&b.cost_bytes))
            .then_with(|| a.id.cmp(&b.id))
    });

    let base_benefit: f64 = auto.iter().map(|item| item.benefit).sum();

    // LP 松弛：按比值填满预算，允许最后一件取分数。
    let mut remaining = budget as f64;
    let mut lp_extra = 0.0;
    for item in &candidates {
        let cost = item.cost_bytes as f64;
        if cost <= remaining {
            lp_extra += item.benefit;
            remaining -= cost;
        } else {
            if remaining > 0.0 {
                lp_extra += remaining * item.benefit / cost;
            }
            break;
        }
    }
    let lp_upper = base_benefit + lp_extra;

    // 贪心可行解：同一排序取整件。
    let mut remaining_int = budget;
    let mut greedy: Vec<usize> = Vec::new();
    for (index, item) in candidates.iter().enumerate() {
        if item.cost_bytes <= remaining_int {
            remaining_int -= item.cost_bytes;
            greedy.push(index);
        }
    }

    // 精确 DP 的可行性检查：用成本的最大公约数压缩容量刻度。
    let unit = candidates
        .iter()
        .fold(0u64, |acc, item| gcd(acc, item.cost_bytes));
    let capacity = if unit == 0 { 0 } else { budget / unit };
    let states = (candidates.len() as u128) * (capacity as u128 + 1);
    let dp_runs = !candidates.is_empty()
        && unit > 0
        && capacity <= usize::MAX as u64
        && states <= max_states as u128;

    let (chosen, method, status, total_benefit, scaled_unit, scaled_capacity) = if dp_runs {
        let cap = capacity as usize;
        let mut dp = vec![f64::NEG_INFINITY; cap + 1];
        dp[0] = 0.0;
        let mut take = vec![vec![false; cap + 1]; candidates.len()];
        for (index, item) in candidates.iter().enumerate() {
            let cost = (item.cost_bytes / unit) as usize;
            for capacity_index in (cost..=cap).rev() {
                let previous = dp[capacity_index - cost];
                if previous > f64::NEG_INFINITY / 2.0 {
                    let candidate = previous + item.benefit;
                    if candidate > dp[capacity_index] {
                        dp[capacity_index] = candidate;
                        take[index][capacity_index] = true;
                    }
                }
            }
        }
        let mut best = 0usize;
        for capacity_index in 1..=cap {
            if dp[capacity_index] > dp[best] {
                best = capacity_index;
            }
        }
        let mut picked: Vec<usize> = Vec::new();
        let mut cursor = best;
        for index in (0..candidates.len()).rev() {
            if take[index][cursor] {
                picked.push(index);
                cursor -= (candidates[index].cost_bytes / unit) as usize;
            }
        }
        picked.reverse();
        (
            picked,
            SolveMethod::DpExact,
            SolveStatus::Optimal,
            base_benefit + dp[best],
            Some(unit),
            Some(capacity),
        )
    } else if candidates.is_empty() {
        (
            Vec::new(),
            SolveMethod::Trivial,
            if auto.is_empty() {
                SolveStatus::Empty
            } else {
                SolveStatus::Optimal
            },
            base_benefit,
            None,
            None,
        )
    } else {
        let benefit = base_benefit + greedy.iter().map(|index| candidates[*index].benefit).sum::<f64>();
        (
            greedy,
            SolveMethod::GreedyPlusLp,
            SolveStatus::Heuristic,
            benefit,
            None,
            None,
        )
    };

    let chosen_set: BTreeSet<usize> = chosen.iter().copied().collect();
    let mut selected: Vec<SelectedItem> = auto.iter().map(|item| selected_of(item, false)).collect();
    selected.extend(chosen.iter().map(|index| selected_of(candidates[*index], true)));
    let mut excluded_all = excluded;
    for (index, item) in candidates.iter().enumerate() {
        if !chosen_set.contains(&index) {
            excluded_all.push(ExcludedItem {
                id: item.id.clone(),
                reason: ExcludeReason::NotSelected,
            });
        }
    }

    let total_cost: u128 = selected
        .iter()
        .map(|item| item.cost_bytes as u128)
        .sum();
    let gap = (lp_upper - total_benefit).max(0.0);

    Ok(BudgetSolution {
        schema: SCHEMA_SOLUTION.to_string(),
        subject: problem.subject.clone(),
        budget_bytes: budget,
        total_cost_bytes: total_cost.min(u64::MAX as u128) as u64,
        total_benefit,
        status,
        method,
        selected,
        excluded: excluded_all,
        bound: BudgetBound {
            lower: total_benefit,
            lp_upper,
            gap: Some(gap),
            gap_ratio: if lp_upper > 0.0 {
                Some(gap / lp_upper)
            } else {
                None
            },
        },
        scaled_unit_bytes: scaled_unit,
        scaled_capacity,
    })
}

#[cfg(test)]
mod tests;
