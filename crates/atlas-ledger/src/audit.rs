//! 账本的全量审计：把 §20.8 的设计不变量变成可执行的检查。
//!
//! 审计不是“打个分”，而是逐条列出**哪个对象违反了哪条不变量**：
//! - L3 无证据；
//! - `U/P` 进入决策；
//! - `B` 超半径；
//! - `S` 的 band 跨阈值却标 decision；
//! - 角色卡有标量但没声明投影；
//! - 函数层效应落不上程序路径却冒充 mapped；
//! - 决策条目没有被查询计划消费。
//!
//! 缺席的产物会列进 `skipped`，不会被当成通过。

use std::collections::BTreeSet;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::LedgerError;
use crate::program::{MappingStatus, ProgramLedger};
use crate::query::{PlanStatus, QueryPlanArtifact};
use crate::reliability::{admit, AllowedUse, ReliabilityType};
use crate::report::SelfReportLedger;
use crate::role::{RoleArtifact, RoleStatus};

/// 账本审计的 schema 标识。
pub const SCHEMA_LEDGER_AUDIT: &str = "atlas.ledger_audit/1";

/// 单条违规。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Violation {
    /// 检查名。
    pub check: String,
    /// 违规对象 id。
    pub subject: String,
    /// 说明。
    pub message: String,
}

/// 单项检查。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct AuditCheck {
    /// 检查名。
    pub name: String,
    /// 是否通过。
    pub ok: bool,
    /// 违规明细。
    #[serde(default)]
    pub details: Vec<String>,
}

/// 审计产物。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct LedgerAudit {
    /// schema 标识。
    #[serde(default = "audit_schema")]
    pub schema: String,
    /// 是否全部通过。
    pub ok: bool,
    /// 已执行的检查。
    pub checks: Vec<AuditCheck>,
    /// 违规明细（按 check 排序）。
    #[serde(default)]
    pub violations: Vec<Violation>,
    /// 未提供的产物（无法证明的部分）。
    #[serde(default)]
    pub skipped: Vec<String>,
}

fn audit_schema() -> String {
    SCHEMA_LEDGER_AUDIT.to_string()
}

/// 全量审计；四个产物都可缺席，缺席者进入 `skipped`。
pub fn audit(
    report: Option<&SelfReportLedger>,
    role: Option<&RoleArtifact>,
    query: Option<&QueryPlanArtifact>,
    program: Option<&ProgramLedger>,
) -> LedgerAudit {
    let mut checks = Vec::new();
    let mut skipped = Vec::new();

    if let Some(report) = report {
        if let Err(err) = report.validate() {
            checks.push(failed("report:schema", vec![err.to_string()]));
        } else {
            checks.push(passed("report:schema"));
        }
        checks.push(check_report_isolation(report));
        checks.push(check_report_radius(report));
        checks.push(check_report_band(report));
        checks.push(check_report_l3(report, role, program));
    } else {
        skipped.push("self_report".to_string());
    }

    match role {
        Some(role) => checks.push(check_role(role)),
        None => skipped.push("role".to_string()),
    }

    match query {
        Some(query) => {
            checks.push(check_query(query, report));
            checks.push(check_consumption(report, query));
        }
        None => skipped.push("query_plan".to_string()),
    }

    match program {
        Some(program) => checks.push(check_program(program)),
        None => skipped.push("program_ledger".to_string()),
    }

    if let (Some(report), Some(role)) = (report, role) {
        let mut details = Vec::new();
        if report.model != role.model {
            details.push(format!(
                "report.model {} != role.model {}",
                report.model, role.model
            ));
        }
        if report.corpus != role.corpus {
            details.push(format!(
                "report.corpus {} != role.corpus {}",
                report.corpus, role.corpus
            ));
        }
        checks.push(if details.is_empty() {
            passed("artifacts:model_corpus")
        } else {
            failed("artifacts:model_corpus", details)
        });
    }
    if let (Some(report), Some(query)) = (report, query) {
        let mut details = Vec::new();
        if report.model != query.model {
            details.push(format!(
                "report.model {} != query.model {}",
                report.model, query.model
            ));
        }
        if report.corpus != query.corpus {
            details.push(format!(
                "report.corpus {} != query.corpus {}",
                report.corpus, query.corpus
            ));
        }
        checks.push(if details.is_empty() {
            passed("artifacts:query_model_corpus")
        } else {
            failed("artifacts:query_model_corpus", details)
        });
    }

    let violations: Vec<Violation> = checks
        .iter()
        .filter(|check| !check.ok)
        .flat_map(|check| {
            check.details.iter().map(move |detail| Violation {
                check: check.name.clone(),
                subject: subject_of(detail),
                message: detail.clone(),
            })
        })
        .collect();
    LedgerAudit {
        schema: SCHEMA_LEDGER_AUDIT.to_string(),
        ok: checks.iter().all(|check| check.ok),
        checks,
        violations,
        skipped,
    }
}

fn passed(name: &str) -> AuditCheck {
    AuditCheck {
        name: name.to_string(),
        ok: true,
        details: Vec::new(),
    }
}

fn failed(name: &str, details: Vec<String>) -> AuditCheck {
    AuditCheck {
        name: name.to_string(),
        ok: false,
        details,
    }
}

fn subject_of(detail: &str) -> String {
    detail.split(':').next().unwrap_or(detail).to_string()
}

fn check_report_isolation(report: &SelfReportLedger) -> AuditCheck {
    let mut details = Vec::new();
    for entry in &report.reports {
        if entry.allowed_use == AllowedUse::Decision {
            if entry.reliability.kind.rank() >= ReliabilityType::U.rank() {
                details.push(format!(
                    "{}: {:?} 不允许 decision",
                    entry.id, entry.reliability.kind
                ));
                continue;
            }
            let derived = admit(&entry.reliability, entry.statistic, entry.threshold);
            if derived != AllowedUse::Decision {
                details.push(format!(
                    "{}: 声明 decision，但可靠性代数只给 {derived:?}",
                    entry.id
                ));
            }
        }
        if entry.reliability.kind == ReliabilityType::P
            && entry.allowed_use == AllowedUse::Exploration
        {
            details.push(format!("{}: P 类型不能进入探索预算", entry.id));
        }
    }
    if details.is_empty() {
        passed("report:u_p_isolation")
    } else {
        failed("report:u_p_isolation", details)
    }
}

fn check_report_radius(report: &SelfReportLedger) -> AuditCheck {
    let mut details = Vec::new();
    for entry in &report.reports {
        if entry.reliability.kind != ReliabilityType::B {
            continue;
        }
        match (entry.reliability.radius, entry.distance) {
            (Some(radius), Some(distance)) if distance > radius => {
                details.push(format!("{}: 距离 {distance} 超出半径 {radius}", entry.id))
            }
            (Some(_), None) => details.push(format!("{}: B 没有 distance", entry.id)),
            (None, _) => details.push(format!("{}: B 没有 radius", entry.id)),
            _ => {}
        }
    }
    if details.is_empty() {
        passed("report:radius")
    } else {
        failed("report:radius", details)
    }
}

fn check_report_band(report: &SelfReportLedger) -> AuditCheck {
    let mut details = Vec::new();
    for entry in &report.reports {
        if entry.reliability.kind != ReliabilityType::S {
            continue;
        }
        match (entry.allowed_use, entry.reliability.band, entry.threshold) {
            (AllowedUse::Decision, Some(band), Some(threshold)) if band.contains(threshold) => {
                details.push(format!(
                    "{}: band 跨阈值 {threshold} 却标 decision",
                    entry.id
                ));
            }
            (AllowedUse::Decision, None, _) => {
                details.push(format!("{}: S 没有 band 却标 decision", entry.id));
            }
            (AllowedUse::Decision, _, None) => {
                details.push(format!("{}: S 没有阈值却标 decision", entry.id));
            }
            _ => {}
        }
    }
    if details.is_empty() {
        passed("report:band_threshold")
    } else {
        failed("report:band_threshold", details)
    }
}

fn check_report_l3(
    report: &SelfReportLedger,
    role: Option<&RoleArtifact>,
    program: Option<&ProgramLedger>,
) -> AuditCheck {
    let mut known: BTreeSet<String> = report
        .reports
        .iter()
        .filter(|entry| !entry.level.is_prediction())
        .map(|entry| entry.id.clone())
        .collect();
    if let Some(role) = role {
        known.extend(role.cards.iter().map(|card| card.id.clone()));
    }
    if let Some(program) = program {
        known.extend(program.modules.iter().map(|module| module.id.clone()));
    }
    let mut details = Vec::new();
    for entry in &report.reports {
        if !entry.level.is_prediction() {
            continue;
        }
        if entry.provenance.evidence.is_empty() {
            details.push(format!("{}: L3 没有 provenance 证据", entry.id));
            continue;
        }
        for evidence in &entry.provenance.evidence {
            if !known.contains(evidence) {
                details.push(format!("{}: 证据 {evidence} 在当前产物里不存在", entry.id));
            }
        }
    }
    if details.is_empty() {
        passed("report:l3_provenance")
    } else {
        failed("report:l3_provenance", details)
    }
}

fn check_role(role: &RoleArtifact) -> AuditCheck {
    let mut details = Vec::new();
    if role.schema != crate::role::SCHEMA_ROLE {
        details.push(format!("schema {} 不是 atlas.role/1", role.schema));
    }
    let expected = role.data.len() * role.tasks.len() * role.variables.len();
    if role.cards.len() + role.missing.len() != expected {
        details.push(format!(
            "卡片 {} + 缺因子 {} != data×task×variable {expected}",
            role.cards.len(),
            role.missing.len()
        ));
    }
    for card in &role.cards {
        if card.role.is_some()
            && (card.g_z.is_empty() || card.g_f.is_empty() || card.g_vv.is_empty())
        {
            details.push(format!("{}: 有 role 但没有完整三元组", card.id));
        }
        if card.scalar.is_some() && card.projection.is_none() {
            details.push(format!("{}: 有 scalar 但没有投影声明", card.id));
        }
        if let Some(projection) = &role.projection {
            let covered = projection.task_weights.contains_key(&card.task)
                && projection.variable_weights.contains_key(&card.variable);
            if covered
                && card.role.is_some()
                && card.status == RoleStatus::Computed
                && card.scalar.is_none()
            {
                details.push(format!("{}: 投影覆盖但缺 scalar", card.id));
            }
            if card.scalar.is_some() && card.projection.as_deref() != Some(projection.name.as_str())
            {
                details.push(format!("{}: scalar 的投影名与声明不一致", card.id));
            }
        }
        if card.status == RoleStatus::CondExceeded
            && card.reliability.kind.rank() < ReliabilityType::U.rank()
        {
            details.push(format!("{}: cond 超阈值但未降 U", card.id));
        }
        if card.status == RoleStatus::Computed && card.role.is_none() {
            details.push(format!("{}: 标 computed 但 role=null", card.id));
        }
    }
    for missing in &role.missing {
        if missing.missing.is_empty() {
            details.push(format!(
                "{}:{}:{}: 缺因子记录为空",
                missing.data, missing.task, missing.variable
            ));
        }
    }
    if role.projection.is_some() && role.data_scalars.is_empty() && !role.data.is_empty() {
        details.push("声明了投影但没有 data_scalars".to_string());
    }
    if details.is_empty() {
        passed("role:three_index")
    } else {
        failed("role:three_index", details)
    }
}

fn check_query(query: &QueryPlanArtifact, report: Option<&SelfReportLedger>) -> AuditCheck {
    let mut details = if let Err(err) = query.validate() {
        vec![err.to_string()]
    } else {
        Vec::new()
    };
    let known: BTreeSet<&str> = report
        .map(|ledger| {
            ledger
                .reports
                .iter()
                .map(|entry| entry.id.as_str())
                .collect()
        })
        .unwrap_or_default();
    for plan in &query.plans {
        if !known.is_empty() && !known.contains(plan.report.as_str()) {
            details.push(format!("{}: 计划引用了不存在的 report", plan.report));
        }
        if plan.allowed_use == AllowedUse::Decision && plan.status != PlanStatus::Resolved {
            details.push(format!("{}: 未解决却给 decision", plan.report));
        }
        if plan.status == PlanStatus::Resolved
            && plan
                .final_interval
                .is_some_and(|band| band.contains(plan.threshold))
            && plan.allowed_use == AllowedUse::Decision
        {
            details.push(format!("{}: settled 后区间仍含阈值", plan.report));
        }
        if plan.escalate_to.is_some() && plan.allowed_use == AllowedUse::Decision {
            details.push(format!("{}: 已升级却仍给 decision", plan.report));
        }
    }
    for skipped in &query.skipped {
        if !known.is_empty() && !known.contains(skipped.report.as_str()) {
            details.push(format!("{}: skipped 引用了不存在的 report", skipped.report));
        }
    }
    if details.is_empty() {
        passed("query:plan_valid")
    } else {
        failed("query:plan_valid", details)
    }
}

fn check_consumption(report: Option<&SelfReportLedger>, query: &QueryPlanArtifact) -> AuditCheck {
    let report = match report {
        Some(report) => report,
        None => {
            return failed(
                "query:decision_consumed",
                vec!["缺少 self_report，无法核对".to_string()],
            )
        }
    };
    let planned: BTreeSet<&str> = query
        .plans
        .iter()
        .map(|plan| plan.report.as_str())
        .chain(query.skipped.iter().map(|item| item.report.as_str()))
        .collect();
    let mut details = Vec::new();
    for entry in &report.reports {
        if entry.allowed_use == AllowedUse::Decision && !planned.contains(entry.id.as_str()) {
            details.push(format!("{}: decision 条目没有被查询计划消费", entry.id));
        }
    }
    for entry in &report.reports {
        if entry.allowed_use == AllowedUse::Decision && entry.threshold.is_none() {
            details.push(format!("{}: decision 条目没有阈值，无法被消费", entry.id));
        }
    }
    if details.is_empty() {
        passed("query:decision_consumed")
    } else {
        failed("query:decision_consumed", details)
    }
}

fn check_program(program: &ProgramLedger) -> AuditCheck {
    let mut details = if let Err(err) = program.validate() {
        vec![err.to_string()]
    } else {
        Vec::new()
    };
    for module in &program.modules {
        if module.jacobian.is_empty() {
            details.push(format!("{}: J_m 为空", module.id));
        }
        if module.path.is_empty() {
            details.push(format!("{}: path 为空", module.id));
        }
    }
    for effect in &program.effects {
        match effect.status {
            MappingStatus::Mapped if effect.modules.len() != 1 => details.push(format!(
                "{}: mapped 但命中 {} 个模块",
                effect.id,
                effect.modules.len()
            )),
            MappingStatus::Distributed if effect.modules.len() < 2 => details.push(format!(
                "{}: distributed 但只命中 {} 个模块",
                effect.id,
                effect.modules.len()
            )),
            MappingStatus::Unknown if !effect.modules.is_empty() => {
                details.push(format!("{}: unknown 却带着模块命中", effect.id))
            }
            _ => {}
        }
    }
    if details.is_empty() {
        passed("program:mapping")
    } else {
        failed("program:mapping", details)
    }
}

impl LedgerAudit {
    /// 校验审计产物自身的一致性。
    pub fn validate(&self) -> Result<(), LedgerError> {
        if self.schema != SCHEMA_LEDGER_AUDIT {
            return Err(LedgerError::invalid(
                "schema",
                format!("应为 {SCHEMA_LEDGER_AUDIT}，得到 {}", self.schema),
            ));
        }
        let computed = self.checks.iter().all(|check| check.ok);
        if computed != self.ok {
            return Err(LedgerError::Invariant(format!(
                "ok={}，但检查合计为 {computed}",
                self.ok
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
