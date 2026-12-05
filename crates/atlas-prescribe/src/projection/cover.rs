//! 候选结构读数与预算约束下的精确集合覆盖。
//!
//! 覆盖单位是目标角色能量；支撑算子不进入这个分母。候选数由问题契约限制，
//! 因此直接枚举全部非空子集，不做贪心近似。

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use crate::profile::CorpusProfile;
use crate::verdict::{
    field_role, module_energy, FieldArtifact, OperatorKind, OperatorRegistry, ReachStats,
};

use super::types::*;

/// 代数角色 → 投影场桶。
pub(super) fn bucket_of(role: &str) -> &str {
    field_role(role)
}

/// 逐桶目标能量；排除 head / norm。
pub(super) fn role_energies(field: &FieldArtifact) -> BTreeMap<String, f64> {
    let mut energy: BTreeMap<String, f64> = BTreeMap::new();
    for module in &field.modules {
        if module.role == "head" || module.role == "norm" {
            continue;
        }
        *energy.entry(module.role.clone()).or_insert(0.0) += module_energy(module);
    }
    energy
}

/// 目标角色 → 投影场已测能量；该角色在投影场里没有能量读数时不返回数值。
pub(super) fn role_energy_of(
    role_energy: &BTreeMap<String, f64>,
    role: &str,
) -> Result<f64, String> {
    let bucket = bucket_of(role);
    role_energy.get(bucket).copied().ok_or_else(|| {
        format!("目标角色 {role:?}（桶 {bucket:?}）在投影场里没有能量读数")
    })
}

/// 一个候选算子的结构读数。
pub(super) fn candidate_of(
    request: &OperatorRequest,
    field: &FieldArtifact,
    profile: Option<&CorpusProfile>,
    target_roles: &[String],
    registry: &OperatorRegistry,
    role_energy: &BTreeMap<String, f64>,
    target_energy: f64,
) -> Result<CandidateCoverage, String> {
    let spec = registry
        .get(&request.id)
        .ok_or_else(|| format!("算子 {:?} 未注册", request.id))?;
    let mut missing = Vec::new();
    let mut covered_roles = Vec::new();
    let uncovered_roles: BTreeMap<String, f64>;
    let mut coverage = None;
    let mut capacity = None;
    let mut capacity_null = None;
    let mut path_conflict = None;
    let mut support_reach = None;

    match spec.kind {
        OperatorKind::Support => {
            support_reach = profile.and_then(|value| value.ngram.coverage.get("1").copied());
            if support_reach.is_none() {
                missing.push(format!("reach_supp:{}", request.id));
            }
            missing.push(format!("matched_null:{}", request.id));
            uncovered_roles = target_roles
                .iter()
                .map(|role| {
                    Ok((
                        role.clone(),
                        role_energy_of(role_energy, role)? / target_energy,
                    ))
                })
                .collect::<Result<BTreeMap<String, f64>, String>>()?;
        }
        OperatorKind::Tangent | OperatorKind::FunctionClass => {
            // 容量是在注册表实测秩上测的；问题要求别的秩时不能把旧读数搬过来。
            let requested_rank = request
                .budget
                .get("rank")
                .copied()
                .map(|value| value as usize);
            // 请求秩就是容量口径的秩；与测量秩不一致时 compute 内部报缺测。
            let stats = ReachStats::compute(field, spec.kind, &spec.target_roles, requested_rank);
            let spec_buckets: BTreeSet<&str> = spec
                .target_roles
                .iter()
                .map(|role| field_role(role))
                .collect();
            covered_roles = target_roles
                .iter()
                .filter(|role| spec_buckets.contains(bucket_of(role)))
                .cloned()
                .collect();
            covered_roles.sort();
            covered_roles.dedup();
            let mut covered_energy = 0.0f64;
            for role in &covered_roles {
                covered_energy += role_energy_of(role_energy, role)?;
            }
            coverage = Some(covered_energy / target_energy);
            uncovered_roles = target_roles
                .iter()
                .filter(|role| !covered_roles.contains(*role))
                .map(|role| {
                    Ok((
                        role.clone(),
                        role_energy_of(role_energy, role)? / target_energy,
                    ))
                })
                .collect::<Result<BTreeMap<String, f64>, String>>()?;
            capacity = stats.capacity.as_ref().map(|item| item.value);
            capacity_null = stats.capacity.as_ref().map(|item| item.null_mean);
            path_conflict = stats.path_conflict;
            if capacity.is_none() {
                let suffix = requested_rank
                    .map(|rank| format!("@rank{rank}"))
                    .unwrap_or_default();
                missing.push(format!("capacity:{}{suffix}", request.id));
            }
            if path_conflict.is_none() {
                missing.push(format!("path_field:{}", request.id));
            }
            missing.push(format!("reach_func:{}", request.id));
            missing.push(format!("reach_supp:{}", request.id));
            missing.push(format!("matched_null:{}", request.id));
        }
    }
    missing.sort();
    missing.dedup();
    Ok(CandidateCoverage {
        operator: request.id.clone(),
        kind: spec.kind,
        budget: request.budget.clone(),
        cost: request.cost,
        coverage,
        covered_roles,
        uncovered_roles,
        capacity,
        capacity_null,
        path_conflict,
        support_reach,
        selectable: coverage.is_some_and(|value| value > 0.0),
        missing_measurements: missing,
    })
}

/// 候选集合覆盖；注册表规模很小，直接精确枚举所有子集。
pub(super) fn select_cover(
    problem: &ProjectionProblem,
    candidates: &[&CandidateCoverage],
    target_roles: &[String],
    role_energy: &BTreeMap<String, f64>,
    target_energy: f64,
) -> Result<(CoverSelection, Vec<CoverOption>), String> {
    if candidates.is_empty() {
        let empty = CoverSelection {
            operators: Vec::new(),
            coverage: 0.0,
            covered_roles: Vec::new(),
            uncovered_roles: target_roles
                .iter()
                .map(|role| {
                    Ok((
                        role.clone(),
                        role_energy_of(role_energy, role)? / target_energy,
                    ))
                })
                .collect::<Result<BTreeMap<String, f64>, String>>()?,
            cost: 0.0,
            fully_covered: false,
            interaction: None,
        };
        return Ok((empty, Vec::new()));
    }
    let mut ranked = enumerate(
        problem,
        candidates,
        target_roles,
        role_energy,
        target_energy,
    )?;
    ranked.sort_by(compare_option);
    let Some(best) = ranked.first().cloned() else {
        // 预算连一个算子都容不下：返回空集，让诊断说明预算问题，不把问题本身判失败。
        return Ok((
            empty_selection(target_roles, role_energy, target_energy)?,
            Vec::new(),
        ));
    };
    let frontier = pareto_front(ranked);
    let pareto = if frontier.len() > 1 {
        frontier
    } else {
        Vec::new()
    };
    let selection = CoverSelection {
        operators: best.operators,
        coverage: best.coverage,
        covered_roles: best.covered_roles,
        uncovered_roles: best.uncovered_roles,
        cost: best.cost,
        fully_covered: best.fully_covered,
        interaction: None,
    };
    Ok((selection, pareto))
}

/// 空选择；未覆盖角色按目标能量占比列出。
fn empty_selection(
    target_roles: &[String],
    role_energy: &BTreeMap<String, f64>,
    target_energy: f64,
) -> Result<CoverSelection, String> {
    Ok(CoverSelection {
        operators: Vec::new(),
        coverage: 0.0,
        covered_roles: Vec::new(),
        uncovered_roles: target_roles
            .iter()
            .map(|role| {
                Ok((
                    role.clone(),
                    role_energy_of(role_energy, role)? / target_energy,
                ))
            })
            .collect::<Result<BTreeMap<String, f64>, String>>()?,
        cost: 0.0,
        fully_covered: false,
        interaction: None,
    })
}

/// 精确枚举所有非空子集。
fn enumerate(
    problem: &ProjectionProblem,
    candidates: &[&CandidateCoverage],
    target_roles: &[String],
    role_energy: &BTreeMap<String, f64>,
    target_energy: f64,
) -> Result<Vec<CoverOption>, String> {
    let n = candidates.len();
    let mut feasible = Vec::new();
    for mask in 1usize..(1usize << n) {
        let mut cost = 0.0;
        let mut selected = Vec::new();
        for (idx, candidate) in candidates.iter().enumerate() {
            if mask & (1usize << idx) == 0 {
                continue;
            }
            cost += candidate.cost;
            selected.push(*candidate);
        }
        if !within_budget(&problem.constraint, cost, selected.len()) {
            continue;
        }
        feasible.push(option_of(
            &selected,
            target_roles,
            role_energy,
            target_energy,
        )?);
    }
    Ok(feasible)
}

/// 预算检查。
fn within_budget(constraint: &CoverageConstraint, cost: f64, count: usize) -> bool {
    if let Some(max_cost) = constraint.max_cost {
        if cost > max_cost + 1e-12 {
            return false;
        }
    }
    if let Some(max_ops) = constraint.max_operators {
        if count > max_ops {
            return false;
        }
    }
    true
}

/// 子集 → 覆盖读数。
fn option_of(
    selected: &[&CandidateCoverage],
    target_roles: &[String],
    role_energy: &BTreeMap<String, f64>,
    target_energy: f64,
) -> Result<CoverOption, String> {
    let mut covered_roles: BTreeSet<&str> = BTreeSet::new();
    for candidate in selected {
        covered_roles.extend(candidate.covered_roles.iter().map(String::as_str));
    }
    let mut covered_energy = 0.0f64;
    for role in &covered_roles {
        covered_energy += role_energy_of(role_energy, role)?;
    }
    let mut operators: Vec<String> = selected.iter().map(|item| item.operator.clone()).collect();
    operators.sort();
    let uncovered_roles: BTreeMap<String, f64> = target_roles
        .iter()
        .filter(|role| !covered_roles.contains(role.as_str()))
        .map(|role| {
            Ok((
                role.clone(),
                role_energy_of(role_energy, role)? / target_energy,
            ))
        })
        .collect::<Result<BTreeMap<String, f64>, String>>()?;
    Ok(CoverOption {
        operators,
        coverage: covered_energy / target_energy,
        covered_roles: covered_roles.into_iter().map(str::to_string).collect(),
        uncovered_roles,
        cost: selected.iter().map(|item| item.cost).sum(),
        fully_covered: covered_energy + 1e-9 >= target_energy,
    })
}

fn compare_option(left: &CoverOption, right: &CoverOption) -> Ordering {
    right
        .coverage
        .partial_cmp(&left.coverage)
        .unwrap_or(Ordering::Equal)
        .then_with(|| {
            left.cost
                .partial_cmp(&right.cost)
                .unwrap_or(Ordering::Equal)
        })
        .then_with(|| left.operators.len().cmp(&right.operators.len()))
        .then_with(|| left.operators.cmp(&right.operators))
}

/// 非支配前沿：覆盖更大、成本更低。同一覆盖率只保留最低成本。
fn pareto_front(mut options: Vec<CoverOption>) -> Vec<CoverOption> {
    options.sort_by(compare_option);
    let mut best_cost = f64::INFINITY;
    let mut front = Vec::new();
    for option in options {
        if option.cost + 1e-12 < best_cost {
            best_cost = option.cost;
            front.push(option);
        }
    }
    front.reverse();
    front
}
