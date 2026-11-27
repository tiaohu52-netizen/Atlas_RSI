//! `VoI/cost` 查询规划器。
//!
//! 输入是自告知账本与候选查询；输出是每个决策的查询计划。
//! 查询集合由**决策边界**决定：落在同一决策区域就停止，跨阈值才算
//! `VoI > 0`。规划器不测量、不训练，只决定“下一步问什么、值不值”。
//!
//! 口径声明：
//! - 当前区间内的分布按均匀先验处理（没有更多信息时的最大熵假设）；
//! - 一次查询把区间半宽按 `shrink` 收缩，中心不变；
//! - `VoI = swing × (查询前翻转概率 − 查询后翻转概率)`；
//! - `max VoI/cost < 1` 或预算耗尽即停止；仍跨阈值则升级为 `U`。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::cost::Cost;
use crate::error::LedgerError;
use crate::reliability::{admit, AllowedUse, Band, ReliabilityType};
use crate::report::SelfReportLedger;

/// 候选查询的 schema 标识（与 atlas-compute 的 `atlas.query/1` 不同）。
pub const SCHEMA_QUERY_CANDIDATES: &str = "atlas.query_candidates/1";
/// 查询计划的 schema 标识。
pub const SCHEMA_QUERY_PLAN: &str = "atlas.query_plan/1";

/// 查询类型。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum QueryKind {
    /// 再测一次。
    Measurement,
    /// 加 seed。
    Seed,
    /// 加扰动。
    Perturbation,
}

/// 候选查询。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct QueryCandidate {
    /// 查询 id。
    pub id: String,
    /// 查询类型。
    pub kind: QueryKind,
    /// 成本。
    pub cost: Cost,
    /// 区间半宽收缩比例，必须在 (0, 1]。
    pub shrink: f64,
    /// 只作用于该 report id；缺省表示适用于所有决策。
    #[serde(default)]
    pub report: Option<String>,
    /// 追加的 seed 数。
    #[serde(default)]
    pub seeds: Option<usize>,
    /// 备注。
    #[serde(default)]
    pub note: Option<String>,
}

/// 候选查询集合。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct QueryCandidates {
    /// schema 标识。
    #[serde(default = "query_schema")]
    pub schema: String,
    /// 成本单位；所有查询必须一致。
    pub unit: String,
    /// 候选查询。
    pub queries: Vec<QueryCandidate>,
}

fn query_schema() -> String {
    SCHEMA_QUERY_CANDIDATES.to_string()
}

impl QueryCandidates {
    /// 校验 schema、单位、id 唯一与 shrink/cost。
    pub fn validate(&self) -> Result<(), LedgerError> {
        if self.schema != SCHEMA_QUERY_CANDIDATES {
            return Err(LedgerError::invalid(
                "schema",
                format!("应为 {SCHEMA_QUERY_CANDIDATES}，得到 {}", self.schema),
            ));
        }
        if self.unit.trim().is_empty() {
            return Err(LedgerError::invalid("unit", "不能为空"));
        }
        let mut ids = std::collections::BTreeSet::new();
        for query in &self.queries {
            if query.id.trim().is_empty() {
                return Err(LedgerError::invalid("queries.id", "不能为空"));
            }
            if !ids.insert(query.id.clone()) {
                return Err(LedgerError::invalid(
                    "queries.id",
                    format!("{} 重复", query.id),
                ));
            }
            query.cost.validate()?;
            if query.cost.unit != self.unit {
                return Err(LedgerError::Incompatible(format!(
                    "查询 {} 的单位 {} 与集合单位 {} 不同",
                    query.id, query.cost.unit, self.unit
                )));
            }
            if query.cost.n <= 0.0 {
                return Err(LedgerError::invalid(
                    "queries.cost.n",
                    format!("查询 {} 的成本必须 > 0", query.id),
                ));
            }
            if !query.shrink.is_finite() || query.shrink <= 0.0 || query.shrink > 1.0 {
                return Err(LedgerError::invalid(
                    "queries.shrink",
                    format!(
                        "查询 {} 的 shrink 必须在 (0,1]，得到 {}",
                        query.id, query.shrink
                    ),
                ));
            }
            if let Some(seeds) = query.seeds {
                if seeds == 0 {
                    return Err(LedgerError::invalid(
                        "queries.seeds",
                        format!("查询 {} 的 seeds 必须 > 0", query.id),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// 规划状态。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PlanStatus {
    /// 决策区域已确定。
    Resolved,
    /// 仍跨阈值。
    Unresolved,
    /// 预算耗尽。
    BudgetExhausted,
}

/// 一步查询。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct QueryStep {
    /// 查询 id。
    pub query: String,
    /// 查询类型。
    pub kind: QueryKind,
    /// 成本。
    pub cost: f64,
    /// 估计的决策价值。
    pub voi: f64,
    /// `VoI / cost`。
    pub ratio: f64,
    /// 查询前区间。
    pub before: Band,
    /// 查询后区间。
    pub after: Band,
    /// 追加 seed 数。
    #[serde(default)]
    pub seeds: Option<usize>,
}

/// 单个决策的查询计划。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DecisionPlan {
    /// 对应 report id。
    pub report: String,
    /// 问题。
    pub question: String,
    /// 决策阈值。
    pub threshold: f64,
    /// 效用差。
    pub swing: f64,
    /// 初始区间；没有 band 时为 null。
    pub initial_interval: Option<Band>,
    /// 最终区间。
    pub final_interval: Option<Band>,
    /// 状态。
    pub status: PlanStatus,
    /// 已花成本。
    pub spent: f64,
    /// 执行过的查询。
    pub steps: Vec<QueryStep>,
    /// 最终允许用途。
    pub allowed_use: AllowedUse,
    /// 仍不可靠时升级到的类型。
    #[serde(default)]
    pub escalate_to: Option<ReliabilityType>,
    /// 备注。
    #[serde(default)]
    pub note: Option<String>,
}

/// 未进入规划的条目。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SkippedDecision {
    /// report id。
    pub report: String,
    /// 原因。
    pub reason: String,
}

/// 查询计划产物。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct QueryPlanArtifact {
    /// schema 标识。
    #[serde(default = "plan_schema")]
    pub schema: String,
    /// 模型标识。
    pub model: String,
    /// 语料标识。
    pub corpus: String,
    /// 成本单位。
    pub unit: String,
    /// 预算。
    pub budget: f64,
    /// 已花。
    pub spent: f64,
    /// 逐决策计划。
    #[serde(default)]
    pub plans: Vec<DecisionPlan>,
    /// 未规划的决策。
    #[serde(default)]
    pub skipped: Vec<SkippedDecision>,
}

fn plan_schema() -> String {
    SCHEMA_QUERY_PLAN.to_string()
}

/// 规划全部决策。
pub fn plan(
    ledger: &SelfReportLedger,
    candidates: &QueryCandidates,
    budget: f64,
) -> Result<QueryPlanArtifact, LedgerError> {
    ledger.validate()?;
    candidates.validate()?;
    if !budget.is_finite() || budget < 0.0 {
        return Err(LedgerError::invalid(
            "budget",
            format!("必须为非负有限数，得到 {budget}"),
        ));
    }

    let mut plans = Vec::new();
    let mut skipped = Vec::new();
    for entry in &ledger.reports {
        let threshold = match entry.threshold {
            Some(value) if value.is_finite() => value,
            Some(_) => {
                return Err(LedgerError::NonFinite(format!(
                    "report.{} 的 threshold",
                    entry.id
                )))
            }
            None => {
                skipped.push(SkippedDecision {
                    report: entry.id.clone(),
                    reason: "no_threshold".to_string(),
                });
                continue;
            }
        };
        if entry.statistic.is_none() {
            skipped.push(SkippedDecision {
                report: entry.id.clone(),
                reason: "no_statistic".to_string(),
            });
            continue;
        }
        let swing = entry.swing.unwrap_or(1.0);
        if !swing.is_finite() || swing < 0.0 {
            return Err(LedgerError::invalid(
                "report.swing",
                format!("{} 的 swing 非法：{swing}", entry.id),
            ));
        }
        let interval = entry.reliability.band;
        let resolved_without_query = match interval {
            Some(band) => !band.contains(threshold),
            None => entry.reliability.kind.can_ever_decide(),
        };
        let status = if resolved_without_query {
            PlanStatus::Resolved
        } else {
            PlanStatus::Unresolved
        };
        let mut plan = DecisionPlan {
            report: entry.id.clone(),
            question: entry.question.clone(),
            threshold,
            swing,
            initial_interval: interval,
            final_interval: interval,
            status,
            spent: 0.0,
            steps: Vec::new(),
            allowed_use: entry.allowed_use,
            escalate_to: None,
            note: None,
        };
        if plan.status == PlanStatus::Resolved {
            plan.allowed_use = final_allowed_use(entry, interval);
        }
        plans.push(plan);
    }

    let mut used = vec![false; candidates.queries.len()];
    let mut remaining = budget;
    let mut spent = 0.0;

    loop {
        if !plans.iter().any(|p| p.status == PlanStatus::Unresolved) {
            break;
        }
        let mut best: Option<(usize, usize, f64, f64, Band)> = None;
        for (plan_idx, plan) in plans.iter().enumerate() {
            if plan.status != PlanStatus::Unresolved {
                continue;
            }
            let band = match plan.final_interval {
                Some(band) => band,
                None => continue,
            };
            for (query_idx, query) in candidates.queries.iter().enumerate() {
                if used[query_idx] {
                    continue;
                }
                if let Some(target) = &query.report {
                    if target != &plan.report {
                        continue;
                    }
                }
                if query.cost.n > remaining + 1e-12 {
                    continue;
                }
                let (voi, after) = value_of_information(band, plan.threshold, plan.swing, query);
                if voi <= 0.0 {
                    continue;
                }
                let ratio = voi / query.cost.n;
                let better = match best {
                    None => true,
                    Some((_, _, best_ratio, _, _)) => {
                        ratio > best_ratio + 1e-12
                            || ((ratio - best_ratio).abs() <= 1e-12
                                && query.cost.n < candidates.queries[best.unwrap().1].cost.n)
                    }
                };
                if better {
                    best = Some((plan_idx, query_idx, voi, ratio, after));
                }
            }
        }
        let (plan_idx, query_idx, voi, ratio, after) = match best {
            Some(value) => value,
            None => {
                mark_unresolved(
                    &mut plans,
                    &candidates.queries,
                    &used,
                    remaining,
                    "no_candidate",
                );
                break;
            }
        };
        if ratio < 1.0 {
            mark_unresolved(
                &mut plans,
                &candidates.queries,
                &used,
                remaining,
                "voi_below_cost",
            );
            break;
        }
        let query = &candidates.queries[query_idx];
        let plan = &mut plans[plan_idx];
        let before = plan
            .final_interval
            .expect("unresolved plan has an interval");
        plan.steps.push(QueryStep {
            query: query.id.clone(),
            kind: query.kind,
            cost: query.cost.n,
            voi,
            ratio,
            before,
            after,
            seeds: query.seeds,
        });
        plan.final_interval = Some(after);
        plan.spent += query.cost.n;
        spent += query.cost.n;
        remaining -= query.cost.n;
        used[query_idx] = true;
        if !after.contains(plan.threshold) {
            plan.status = PlanStatus::Resolved;
            plan.allowed_use = final_allowed_use(
                ledger
                    .reports
                    .iter()
                    .find(|entry| entry.id == plan.report)
                    .expect("plan must reference a report"),
                Some(after),
            );
        } else if after.half_width() <= 0.0 {
            plan.status = PlanStatus::Unresolved;
            plan.note = Some("区间已收缩到 0 但仍压在阈值上".to_string());
            mark_unresolved(
                &mut plans,
                &candidates.queries,
                &used,
                remaining,
                "zero_width_on_threshold",
            );
            break;
        }
    }

    if remaining <= 0.0 {
        mark_unresolved(
            &mut plans,
            &candidates.queries,
            &used,
            remaining,
            "budget_exhausted",
        );
    }
    for plan in &mut plans {
        if plan.status == PlanStatus::Resolved {
            continue;
        }
        let entry = ledger
            .reports
            .iter()
            .find(|entry| entry.id == plan.report)
            .expect("plan must reference a report");
        plan.allowed_use = final_allowed_use(entry, plan.final_interval);
        plan.escalate_to = match entry.reliability.kind {
            ReliabilityType::E | ReliabilityType::B | ReliabilityType::S => {
                Some(ReliabilityType::U)
            }
            other => Some(other),
        };
        if plan.note.is_none() {
            plan.note = Some(match (plan.status, plan.final_interval) {
                (PlanStatus::BudgetExhausted, _) => "预算耗尽，仍跨阈值".to_string(),
                (_, Some(_)) => "仍跨阈值，升级为 U，进入探索预算".to_string(),
                (_, None) => "无可计算区间（band），不能进入 VoI 排序；保持原可靠性".to_string(),
            });
        }
    }

    let artifact = QueryPlanArtifact {
        schema: SCHEMA_QUERY_PLAN.to_string(),
        model: ledger.model.clone(),
        corpus: ledger.corpus.clone(),
        unit: candidates.unit.clone(),
        budget,
        spent,
        plans,
        skipped,
    };
    artifact.validate()?;
    Ok(artifact)
}

fn mark_unresolved(
    plans: &mut [DecisionPlan],
    queries: &[QueryCandidate],
    used: &[bool],
    remaining: f64,
    note: &str,
) {
    let cheapest = queries
        .iter()
        .enumerate()
        .filter(|(idx, _)| !used[*idx])
        .map(|(_, query)| query.cost.n)
        .fold(f64::INFINITY, f64::min);
    for plan in plans
        .iter_mut()
        .filter(|p| p.status == PlanStatus::Unresolved)
    {
        // 无 band 的 U/P 不能算 VoI；不要用“预算耗尽/仍跨阈值”掩盖缺区间。
        if plan.final_interval.is_none() {
            if plan.note.is_none() {
                plan.note =
                    Some("无可计算区间（band），不能进入 VoI 排序；保持原可靠性".to_string());
            }
            continue;
        }
        if remaining < cheapest {
            plan.status = PlanStatus::BudgetExhausted;
        }
        if plan.note.is_none() {
            plan.note = Some(note.to_string());
        }
    }
}

fn final_allowed_use(entry: &crate::report::SelfReportEntry, interval: Option<Band>) -> AllowedUse {
    let mut reliability = entry.reliability.clone();
    reliability.band = interval;
    admit(&reliability, entry.statistic, entry.threshold)
}

/// 决策翻转概率（区间内均匀先验下，落在“当前决策反侧”的质量比例）。
pub fn flip_mass(band: Band, threshold: f64) -> f64 {
    if !band.contains(threshold) {
        return 0.0;
    }
    let half = band.half_width();
    if half <= 0.0 {
        return 0.5;
    }
    let center = band.center();
    if center < threshold {
        ((center + half - threshold) / (2.0 * half)).clamp(0.0, 1.0)
    } else if center > threshold {
        ((threshold - (center - half)) / (2.0 * half)).clamp(0.0, 1.0)
    } else {
        0.5
    }
}

/// 一次查询的 `(VoI, 新区间)`。
pub fn value_of_information(
    band: Band,
    threshold: f64,
    swing: f64,
    query: &QueryCandidate,
) -> (f64, Band) {
    let center = band.center();
    let half = band.half_width();
    let after =
        Band::around(center, half * (1.0 - query.shrink)).expect("validated band and shrink");
    let before_mass = flip_mass(band, threshold);
    let after_mass = if query.shrink >= 1.0 {
        0.0
    } else {
        flip_mass(after, threshold)
    };
    let voi = swing * (before_mass - after_mass).max(0.0);
    (voi, after)
}

impl QueryPlanArtifact {
    /// 校验：schema、预算守恒、计划引用唯一、支出与步骤一致。
    pub fn validate(&self) -> Result<(), LedgerError> {
        if self.schema != SCHEMA_QUERY_PLAN {
            return Err(LedgerError::invalid(
                "schema",
                format!("应为 {SCHEMA_QUERY_PLAN}，得到 {}", self.schema),
            ));
        }
        if !self.budget.is_finite() || !self.spent.is_finite() || self.spent > self.budget + 1e-12 {
            return Err(LedgerError::invalid(
                "spent",
                format!("spent {} 超过 budget {}", self.spent, self.budget),
            ));
        }
        let step_sum: f64 = self.plans.iter().map(|plan| plan.spent).sum();
        if (step_sum - self.spent).abs() > 1e-9 {
            return Err(LedgerError::Invariant(format!(
                "spent {} 与逐计划支出 {step_sum} 不一致",
                self.spent
            )));
        }
        for plan in &self.plans {
            let plan_steps: f64 = plan.steps.iter().map(|step| step.cost).sum();
            if (plan_steps - plan.spent).abs() > 1e-9 {
                return Err(LedgerError::Invariant(format!(
                    "计划 {} 的 spent {} 与步骤成本 {plan_steps} 不一致",
                    plan.report, plan.spent
                )));
            }
            if plan.status == PlanStatus::Resolved
                && plan
                    .final_interval
                    .is_some_and(|band| band.contains(plan.threshold))
            {
                return Err(LedgerError::Invariant(format!(
                    "计划 {} 标 resolved 但区间仍含阈值",
                    plan.report
                )));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
