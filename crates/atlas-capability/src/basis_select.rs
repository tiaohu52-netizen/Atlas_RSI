//! 按调用方的成本目标与预算选择能覆盖指定结果的原始测量。
//!
//! [`crate::basis`] 回答「最少测哪些 L1 tap 能覆盖 wants」（基数最小化）；
//! [`crate::basis_cost`] 在其上标注调用方声明的成本维。本模块把两者合起来回答
//! **带预算的选择**：在调用方声明的成本数据下，选一组 tap 覆盖全部 wants，
//! 使**调用方声明的那一个成本维**最小，并满足**调用方声明的逐维预算上限**。
//!
//! 纪律（与 order/budget 的 non_authorities 一致）：
//! - **不发明权重、不聚合成总分**：目标轴是调用方声明的单个成本维名；其余成本维
//!   只作为数据随选择携带（`cost_totals`），不参与排序。
//! - **缺成本不补 0**：目标轴或任一预算轴上缺数值成本的候选进 `unpriced` 并被排除，
//!   点名留痕；只能靠这些候选覆盖的 want 记 `cost_missing`，不冒充可覆盖。
//! - **超预算不静默丢**：没有可行全覆盖时，给出可行子集里的** Pareto 前沿**
//!   （覆盖数 ↑、声明目标成本 ↓；其余维只携带不排序），`complete=false` 并逐 want 给原因。
//! - **不冒充最优**：候选数 ≤ `exact_limit` 且 ≤ 12 时穷举（`method=exact`，ratio 1）；
//!   否则按「成本 / 新增覆盖」贪心（`method=greedy`，携带 `H(max_cover)` 近似因子），
//!   贪心不产前沿（没枚举过就不声称前沿）。
//!
//! 核不读盘、不执行模型、不查目录：操作面与成本全是输入数据，产物内嵌请求供规则独立复算。

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::basis::{
    closure, covered_count, harmonic, Approximation, BasisGap, MeasurementBasisRequest,
    SCHEMA_MEASUREMENT_BASIS_REQUEST,
};

/// 成本感知选择产物契约 id。
pub const SCHEMA_BASIS_COST_SELECTION: &str = "atlas.basis_cost_selection/1";
/// 成本感知选择请求契约 id。
pub const SCHEMA_BASIS_COST_SELECT_REQUEST: &str = "atlas.basis_cost_select_request/1";
/// 穷举的硬上限（与既有 measurement_basis 同口径，防止 2^n 失控）。
pub const EXACT_HARD_LIMIT: usize = 12;

/// 选择错误。
#[derive(Debug, Clone, PartialEq)]
pub enum BasisSelectError {
    /// 输入非法。
    Invalid(String),
}

impl BasisSelectError {
    /// 人话原因。
    pub fn reason(&self) -> &str {
        match self {
            Self::Invalid(message) => message,
        }
    }
}

/// 成本感知选择请求：测量基请求 + 声明成本 + 声明目标轴 + 声明逐维预算。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BasisCostSelectRequest {
    /// 格式版本。
    pub schema: String,
    /// 既有测量基请求（candidates/targets/operations/exact_limit 原样复用，不另立形状）。
    pub basis: MeasurementBasisRequest,
    /// 调用方声明的逐 tap 成本（开放维名；数值维才可定价/计预算）。
    #[serde(default)]
    pub costs: BTreeMap<String, Value>,
    /// 调用方声明要最小化的成本维名（单轴，不聚合）。
    pub objective: String,
    /// 调用方声明的逐维预算上限（硬约束；空 = 不设预算）。
    #[serde(default)]
    pub budgets: BTreeMap<String, f64>,
    /// 出处。
    pub provenance: String,
}

/// 一条预算轴读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BudgetLine {
    /// 成本维名。
    pub dimension: String,
    /// 调用方声明的上限。
    pub limit: f64,
    /// 选中 tap 在该维的合计。
    pub used: f64,
    /// 是否在上限内（必须等于复算）。
    pub within: bool,
}

/// 前沿上的一条可行选择（覆盖数 ↑、声明目标成本 ↓ 的非支配解）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FrontierEntry {
    /// 选中的 L1 tap（排序）。
    pub selected: Vec<String>,
    /// 覆盖的 want 数。
    pub covered: usize,
    /// 该选择的逐维成本合计（其余维只携带，不参与排序）。
    pub cost_totals: BTreeMap<String, f64>,
}

/// `atlas.basis_cost_selection/1` 根对象：内嵌请求，使规则可独立复算全部结论。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BasisCostSelection {
    /// 格式版本。
    pub schema: String,
    /// 内嵌请求（复算依据）。
    pub request: BasisCostSelectRequest,
    /// 选中的 L1 tap（排序；无可行解时为空）。
    pub selected: Vec<String>,
    /// 被覆盖的 wants（排序）。
    pub covered_q: Vec<String>,
    /// 未覆盖的 wants，逐条带原因。
    pub uncovered_q: Vec<BasisGap>,
    /// 是否覆盖全部 wants。
    pub complete: bool,
    /// 选中 tap 的逐维成本合计（只汇总数值维）。
    pub cost_totals: BTreeMap<String, f64>,
    /// 逐预算轴读数（按维名排序）。
    pub budget_lines: Vec<BudgetLine>,
    /// 缺数值成本而被排除的候选（排序去重）。
    pub unpriced: Vec<String>,
    /// 计算保证（exact/greedy + 近似因子 + 声明的 exact_limit）。
    pub approximation: Approximation,
    /// 实际检查的子集数（穷举）或贪心轮数。
    pub evaluations: usize,
    /// 可行子集的 Pareto 前沿（只在穷举模式产出；贪心为空）。
    pub frontier: Vec<FrontierEntry>,
    /// 出处。
    pub provenance: String,
}

/// 取某 tap 某维的有限数值成本；缺维/非数值/非有限都返回 None（不补 0）。
fn numeric_cost(costs: &BTreeMap<String, Value>, tap: &str, dimension: &str) -> Option<f64> {
    costs
        .get(tap)?
        .get(dimension)?
        .as_f64()
        .filter(|value| value.is_finite())
}

/// 需要定价的维：目标轴 + 全部预算轴。
fn priced_dimensions(request: &BasisCostSelectRequest) -> Vec<String> {
    let mut dims: BTreeSet<String> = request.budgets.keys().cloned().collect();
    dims.insert(request.objective.clone());
    dims.into_iter().collect()
}

fn is_priced(costs: &BTreeMap<String, Value>, tap: &str, dims: &[String]) -> bool {
    dims.iter()
        .all(|dim| numeric_cost(costs, tap, dim).is_some())
}

/// 逐维合计（只汇总有限数值维；累加不引入默认 0 字面量）。
fn cost_totals(costs: &BTreeMap<String, Value>, selected: &[String]) -> BTreeMap<String, f64> {
    let mut out: BTreeMap<String, f64> = BTreeMap::new();
    for tap in selected {
        if let Some(Value::Object(map)) = costs.get(tap) {
            for (dim, value) in map {
                if let Some(number) = value.as_f64().filter(|item| item.is_finite()) {
                    let sum = match out.get(dim) {
                        Some(existing) => *existing + number,
                        None => number,
                    };
                    out.insert(dim.clone(), sum);
                }
            }
        }
    }
    out
}

/// 目标轴成本（调用方声明的单轴；缺定价的候选不会进到这里）。
fn objective_cost(costs: &BTreeMap<String, Value>, selected: &[String], objective: &str) -> f64 {
    let mut total = 0.0f64;
    for tap in selected {
        if let Some(value) = numeric_cost(costs, tap, objective) {
            total += value;
        }
    }
    total
}

/// 预算可行性：逐维合计 ≤ 声明上限（缺定价的候选已被排除，不会走到这里）。
fn within_budgets(totals: &BTreeMap<String, f64>, budgets: &BTreeMap<String, f64>) -> bool {
    for (dim, limit) in budgets {
        match totals.get(dim) {
            Some(used) if used <= limit => {}
            _ => return false,
        }
    }
    true
}

/// 输入违例（生产者与规则共用，单一实现）。
fn select_input_violations(request: &BasisCostSelectRequest) -> Vec<String> {
    let mut out = Vec::new();
    if request.schema != SCHEMA_BASIS_COST_SELECT_REQUEST {
        out.push(format!(
            "schema 必须是 `{SCHEMA_BASIS_COST_SELECT_REQUEST}`，得到 `{}`",
            request.schema
        ));
    }
    if request.basis.schema != SCHEMA_MEASUREMENT_BASIS_REQUEST {
        out.push(format!(
            "basis.schema 必须是 `{SCHEMA_MEASUREMENT_BASIS_REQUEST}`，得到 `{}`",
            request.basis.schema
        ));
    }
    if request.objective.trim().is_empty() {
        out.push("objective 不能为空（目标成本维必须由调用方声明）".into());
    }
    if request.provenance.trim().is_empty() {
        out.push("provenance 不能为空".into());
    }
    for tap in request.costs.keys() {
        if tap.trim().is_empty() {
            out.push("costs 的 tap 名不能为空".into());
        }
    }
    for (dim, limit) in &request.budgets {
        if dim.trim().is_empty() {
            out.push("budgets 的维名不能为空".into());
        }
        if !limit.is_finite() || *limit < 0.0 {
            out.push(format!("budgets[`{dim}`] 必须是有限非负数，得到 {limit}"));
        }
    }
    out
}

/// 复算结果（生产者与规则共用）。
struct Computed {
    selected: Vec<String>,
    covered_q: Vec<String>,
    uncovered_q: Vec<BasisGap>,
    complete: bool,
    cost_totals: BTreeMap<String, f64>,
    budget_lines: Vec<BudgetLine>,
    unpriced: Vec<String>,
    approximation: Approximation,
    evaluations: usize,
    frontier: Vec<FrontierEntry>,
}

/// 穷举/贪心选择（单一实现）。
fn compute(request: &BasisCostSelectRequest) -> Computed {
    let candidates: Vec<String> = {
        let set: BTreeSet<String> = request.basis.candidates.iter().cloned().collect();
        set.into_iter().collect()
    };
    let targets: BTreeSet<String> = request.basis.targets.iter().cloned().collect();
    let operations = &request.basis.operations;
    let dims = priced_dimensions(request);
    let unpriced: Vec<String> = candidates
        .iter()
        .filter(|tap| !is_priced(&request.costs, tap, &dims))
        .cloned()
        .collect();
    let priced: Vec<String> = candidates
        .iter()
        .filter(|tap| is_priced(&request.costs, tap, &dims))
        .cloned()
        .collect();

    let max_cover = match priced
        .iter()
        .map(|tap| {
            covered_count(
                operations,
                &BTreeSet::from([tap.clone()]),
                &targets,
            )
        })
        .max()
    {
        Some(value) => value,
        None => 0,
    };

    let exact_possible =
        !priced.is_empty() && priced.len() <= request.basis.exact_limit && priced.len() <= EXACT_HARD_LIMIT;

    let mut evaluations = 0usize;
    let mut best_full: Option<(f64, Vec<String>)> = None;
    let mut best_partial: Option<(usize, f64, Vec<String>)> = None;
    let mut feasible: Vec<FrontierEntry> = Vec::new();

    if exact_possible {
        for mask in 1u64..(1u64 << priced.len()) {
            evaluations += 1;
            let chosen: Vec<String> = priced
                .iter()
                .enumerate()
                .filter(|(index, _)| mask & (1u64 << index) != 0)
                .map(|(_, tap)| tap.clone())
                .collect();
            let seeds: BTreeSet<String> = chosen.iter().cloned().collect();
            let coverage = covered_count(operations, &seeds, &targets);
            let totals = cost_totals(&request.costs, &chosen);
            if !within_budgets(&totals, &request.budgets) {
                continue;
            }
            let cost = objective_cost(&request.costs, &chosen, &request.objective);
            feasible.push(FrontierEntry {
                selected: chosen.clone(),
                covered: coverage,
                cost_totals: totals,
            });
            if coverage == targets.len() {
                let better = match &best_full {
                    None => true,
                    Some((best_cost, best_chosen)) => {
                        cost < *best_cost
                            || (cost == *best_cost
                                && (chosen.len() < best_chosen.len()
                                    || (chosen.len() == best_chosen.len() && chosen < *best_chosen)))
                    }
                };
                if better {
                    best_full = Some((cost, chosen.clone()));
                }
            }
            let better_partial = match &best_partial {
                None => true,
                Some((best_coverage, best_cost, best_chosen)) => {
                    coverage > *best_coverage
                        || (coverage == *best_coverage
                            && (cost < *best_cost
                                || (cost == *best_cost
                                    && (chosen.len() < best_chosen.len()
                                        || (chosen.len() == best_chosen.len()
                                            && chosen < *best_chosen)))))
                }
            };
            if better_partial {
                best_partial = Some((coverage, cost, chosen));
            }
        }
    } else {
        let mut chosen: Vec<String> = Vec::new();
        let mut seeds: BTreeSet<String> = BTreeSet::new();
        let mut covered = 0usize;
        loop {
            evaluations += 1;
            let mut pick: Option<(f64, String)> = None;
            for tap in &priced {
                if chosen.iter().any(|item| item == tap) {
                    continue;
                }
                let mut trial = seeds.clone();
                trial.insert(tap.clone());
                let count = covered_count(operations, &trial, &targets);
                if count <= covered {
                    continue;
                }
                let mut trial_chosen = chosen.clone();
                trial_chosen.push(tap.clone());
                trial_chosen.sort();
                let totals = cost_totals(&request.costs, &trial_chosen);
                if !within_budgets(&totals, &request.budgets) {
                    continue;
                }
                let gain = (count - covered) as f64;
                let ratio = objective_cost(&request.costs, &trial_chosen, &request.objective) / gain;
                let better = match &pick {
                    None => true,
                    Some((best_ratio, best_tap)) => {
                        ratio < *best_ratio || (ratio == *best_ratio && tap < best_tap)
                    }
                };
                if better {
                    pick = Some((ratio, tap.clone()));
                }
            }
            let Some((_, tap)) = pick else {
                break;
            };
            seeds.insert(tap.clone());
            chosen.push(tap);
            chosen.sort();
            covered = covered_count(operations, &seeds, &targets);
            if covered == targets.len() {
                break;
            }
        }
        if !chosen.is_empty() {
            best_partial = Some((
                covered,
                objective_cost(&request.costs, &chosen, &request.objective),
                chosen,
            ));
        }
    }

    let selected = match (&best_full, &best_partial) {
        (Some((_, chosen)), _) => chosen.clone(),
        (None, Some((_, _, chosen))) => chosen.clone(),
        (None, None) => Vec::new(),
    };
    let seeds: BTreeSet<String> = selected.iter().cloned().collect();
    let reachable = closure(operations, &seeds);
    let covered_q: Vec<String> = targets
        .iter()
        .filter(|target| reachable.contains(*target))
        .cloned()
        .collect();
    let complete = covered_q.len() == targets.len();

    let all_candidates: BTreeSet<String> = candidates.iter().cloned().collect();
    let reachable_all = closure(operations, &all_candidates);
    let priced_set: BTreeSet<String> = priced.iter().cloned().collect();
    let reachable_priced = closure(operations, &priced_set);
    let uncovered_q: Vec<BasisGap> = targets
        .iter()
        .filter(|target| !reachable.contains(*target))
        .map(|target| {
            let reason = if !reachable_all.contains(target) {
                "no_producer_chain"
            } else if !reachable_priced.contains(target) {
                "cost_missing"
            } else if exact_possible {
                "budget_exceeded"
            } else {
                "greedy_local_optimum"
            };
            BasisGap {
                schema: target.clone(),
                reason: reason.to_string(),
            }
        })
        .collect();

    let totals = cost_totals(&request.costs, &selected);
    let budget_lines: Vec<BudgetLine> = request
        .budgets
        .iter()
        .map(|(dim, limit)| {
            let used = match totals.get(dim) {
                Some(value) => *value,
                None => 0.0,
            };
            BudgetLine {
                dimension: dim.clone(),
                limit: *limit,
                used,
                within: used <= *limit,
            }
        })
        .collect();

    let frontier = if exact_possible {
        pareto_frontier(feasible, &request.objective)
    } else {
        Vec::new()
    };

    let (method, ratio_symbol, ratio_value) = if exact_possible {
        ("exact", "1".to_string(), 1.0)
    } else {
        ("greedy", format!("H({max_cover})"), harmonic(max_cover))
    };

    Computed {
        selected,
        covered_q,
        uncovered_q,
        complete,
        cost_totals: totals,
        budget_lines,
        unpriced,
        approximation: Approximation {
            method: method.to_string(),
            max_cover,
            ratio_symbol,
            ratio_value,
            exact_limit: request.basis.exact_limit,
        },
        evaluations,
        frontier,
    }
}

/// Pareto 前沿：覆盖数 ↑、声明目标成本 ↓ 的非支配解（其余维只携带，不排序）。
fn pareto_frontier(entries: Vec<FrontierEntry>, objective: &str) -> Vec<FrontierEntry> {
    let cost_of = |entry: &FrontierEntry| match entry.cost_totals.get(objective) {
        Some(value) => *value,
        None => f64::INFINITY,
    };
    let mut kept: Vec<FrontierEntry> = Vec::new();
    for entry in entries {
        let dominated = kept.iter().any(|other| {
            other.covered >= entry.covered
                && cost_of(other) <= cost_of(&entry)
                && (other.covered > entry.covered || cost_of(other) < cost_of(&entry))
        });
        if dominated {
            continue;
        }
        kept.retain(|other| {
            !(entry.covered >= other.covered
                && cost_of(&entry) <= cost_of(other)
                && (entry.covered > other.covered || cost_of(&entry) < cost_of(other)))
        });
        kept.push(entry);
    }
    kept.sort_by(|left, right| {
        right
            .covered
            .cmp(&left.covered)
            .then_with(|| cost_of(left).total_cmp(&cost_of(right)))
            .then_with(|| left.selected.cmp(&right.selected))
    });
    kept
}

/// 成本感知选择纯生产者（可独立复算）。
pub fn basis_cost_select(
    request: BasisCostSelectRequest,
) -> Result<BasisCostSelection, BasisSelectError> {
    let violations = select_input_violations(&request);
    if !violations.is_empty() {
        return Err(BasisSelectError::Invalid(violations.join("; ")));
    }
    let computed = compute(&request);
    let provenance = request.provenance.clone();
    let report = BasisCostSelection {
        schema: SCHEMA_BASIS_COST_SELECTION.into(),
        request,
        selected: computed.selected,
        covered_q: computed.covered_q,
        uncovered_q: computed.uncovered_q,
        complete: computed.complete,
        cost_totals: computed.cost_totals,
        budget_lines: computed.budget_lines,
        unpriced: computed.unpriced,
        approximation: computed.approximation,
        evaluations: computed.evaluations,
        frontier: computed.frontier,
        provenance,
    };
    let violations = basis_cost_selection_violations(&report);
    if violations.is_empty() {
        Ok(report)
    } else {
        Err(BasisSelectError::Invalid(violations.join("; ")))
    }
}

/// 选择违例核（规则 `capability.basis_cost_selection_sound`）：全部结论必须由内嵌请求复算。
pub fn basis_cost_selection_violations(r: &BasisCostSelection) -> Vec<String> {
    let mut out = Vec::new();
    if r.schema != SCHEMA_BASIS_COST_SELECTION {
        out.push(format!(
            "schema 必须是 `{SCHEMA_BASIS_COST_SELECTION}`，得到 `{}`",
            r.schema
        ));
    }
    out.extend(select_input_violations(&r.request));
    if r.provenance != r.request.provenance {
        out.push("provenance 必须等于内嵌请求的出处".into());
    }
    let computed = compute(&r.request);
    if r.selected != computed.selected {
        out.push(format!(
            "selected {:?} 与成本/预算/覆盖复算 {:?} 不一致",
            r.selected, computed.selected
        ));
    }
    if r.covered_q != computed.covered_q {
        out.push("covered_q 与选中 tap 的 L2 闭包复算不一致".into());
    }
    if r.uncovered_q != computed.uncovered_q {
        out.push(format!(
            "uncovered_q {:?} 与缺口原因复算 {:?} 不一致",
            r.uncovered_q, computed.uncovered_q
        ));
    }
    if r.complete != computed.complete {
        out.push(format!(
            "complete={} 与覆盖复算 {} 不一致",
            r.complete, computed.complete
        ));
    }
    if r.cost_totals != computed.cost_totals {
        out.push("cost_totals 与选中 tap 的声明成本复算不一致".into());
    }
    if r.budget_lines != computed.budget_lines {
        out.push("budget_lines 与逐维预算复算不一致".into());
    }
    if r.unpriced != computed.unpriced {
        out.push(format!(
            "unpriced {:?} 与缺定价候选复算 {:?} 不一致（缺成本不得补 0）",
            r.unpriced, computed.unpriced
        ));
    }
    if r.approximation != computed.approximation {
        out.push("approximation 与选择方法/近似因子复算不一致".into());
    }
    if r.evaluations != computed.evaluations {
        out.push(format!(
            "evaluations={} 与实际检查子集数/贪心轮数复算 {} 不一致",
            r.evaluations, computed.evaluations
        ));
    }
    if r.frontier != computed.frontier {
        out.push("frontier 与可行子集 Pareto 复算不一致（贪心不得声称前沿）".into());
    }
    out
}

#[cfg(test)]
mod tests;
