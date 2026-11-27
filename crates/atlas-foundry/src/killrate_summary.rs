//! 汇总各组规则对报告变异的检出情况。
//!
//! 逐组列出已检出、未检出、无法应用的变异，以及缺少报告的规则组。
//! `all_vacuous_zero` 要求已声明非空范围、每组都有检查且无未检出项。
//! `vacuous_pointers` 中保存的是 `family.mutation` 形式的案例标识。

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{killrate_violations, KillrateReport};

/// `atlas.foundry_killrate_summary/1`：逐族杀伤率汇总。
pub const SCHEMA_KILLRATE_SUMMARY: &str = "atlas.foundry_killrate_summary/1";
/// `atlas.foundry_killrate_summary_request/1`：汇总请求（独立 id，不与既有契约共形状）。
pub const SCHEMA_KILLRATE_SUMMARY_REQUEST: &str = "atlas.foundry_killrate_summary_request/1";

/// 一个规则族的杀伤率汇总行。
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct KillrateFamilySummary {
    /// 族名（调用方声明的口径，核不硬编码）。
    pub family: String,
    /// 该族变体总数（= killed + vacuous + skipped）。
    pub checks: u64,
    /// 被裁判杀掉的变体数。
    pub killed: u64,
    /// 裁判放行的变体数（空转；必须为 0 才算有杀伤力）。
    pub vacuous: u64,
    /// 夹具不适用而跳过的变体数。
    pub skipped: u64,
    /// 空转检查标识（升序去重；必须与台账里 verdict=vacuous 的检查一一对应）。
    pub vacuous_pointers: Vec<String>,
    /// 该族的报告来源标识（升序去重，取自台账的 `reports[family]`）。
    pub reports: Vec<String>,
}

/// 汇总计数（守恒账：逐族之和 = 总计数）。
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct KillrateSummaryCounts {
    /// 有台账的声明族数。
    pub families: u64,
    /// 内嵌台账份数。
    pub reports: u64,
    /// 逐族变体总数之和。
    pub checks: u64,
    /// 逐族 killed 之和。
    pub killed: u64,
    /// 逐族 vacuous 之和。
    pub vacuous: u64,
    /// 逐族 skipped 之和。
    pub skipped: u64,
}

/// 汇总请求：调用方声明收口范围 + 已产出的逐族台账。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct KillrateSummaryRequest {
    /// 格式版本（[`SCHEMA_KILLRATE_SUMMARY_REQUEST`]）。
    pub schema: String,
    /// 已产出的杀伤率台账（每份必须自洽，核不替它修计数）。
    pub reports: Vec<KillrateReport>,
    /// 本轮要收口的族名（非空、不重复；核不硬编码族名单）。
    pub declared_families: Vec<String>,
    /// 出处（调用方声明，非空）。
    pub provenance: String,
}

/// `atlas.foundry_killrate_summary/1` 根对象。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct KillrateSummary {
    /// 格式版本（[`SCHEMA_KILLRATE_SUMMARY`]）。
    pub schema: String,
    /// 出处（等于请求出处）。
    pub provenance: String,
    /// 本轮声明的族（等于请求声明，顺序保留）。
    pub declared_families: Vec<String>,
    /// 逐族汇总（只含声明族里有检查的族，按声明顺序）。
    pub families: Vec<KillrateFamilySummary>,
    /// 声明了却没有台账检查的族（点名；缺报告不得算通过）。
    pub uncovered_families: Vec<String>,
    /// 只有「声明族非空 + 无缺报告族 + 各族 vacuous 全为 0」才为 true。
    pub all_vacuous_zero: bool,
    /// 计数守恒账。
    pub counts: KillrateSummaryCounts,
    /// 内嵌请求（独立复算的唯一输入）。
    pub request: KillrateSummaryRequest,
}

/// 一族的重算中间账（生产者与违例核共用，避免两份口径）。
#[derive(Debug, Clone, Default)]
struct FamilyTally {
    checks: u64,
    killed: u64,
    vacuous: u64,
    skipped: u64,
    vacuous_pointers: BTreeSet<String>,
    reports: BTreeSet<String>,
}

/// 从请求里的台账逐条重算每族的账。
fn tally_families(request: &KillrateSummaryRequest) -> BTreeMap<String, FamilyTally> {
    let mut tallies: BTreeMap<String, FamilyTally> = BTreeMap::new();
    for report in &request.reports {
        for (family, source) in &report.reports {
            tallies
                .entry(family.clone())
                .or_default()
                .reports
                .insert(source.clone());
        }
        for check in &report.checks {
            let tally = tallies.entry(check.family.clone()).or_default();
            tally.checks += 1;
            match check.verdict.as_str() {
                "killed" => tally.killed += 1,
                "vacuous" => {
                    tally.vacuous += 1;
                    tally.vacuous_pointers.insert(check.check.clone());
                }
                "skipped" => tally.skipped += 1,
                // 未知 verdict 由 killrate_violations 在台账层点名，这里不替它归类。
                _ => {}
            }
        }
    }
    tallies
}

/// 按声明顺序切出「有检查的族」与「缺报告的族」。
///
/// 只有报告来源标识、却没有任何检查的族算**缺报告**：0 个变体不构成杀伤率证据，
/// 不能靠 vacuous=0 误报通过。
fn split_declared(
    request: &KillrateSummaryRequest,
    tallies: &BTreeMap<String, FamilyTally>,
) -> (Vec<KillrateFamilySummary>, Vec<String>) {
    let mut families = Vec::new();
    let mut uncovered = Vec::new();
    for name in &request.declared_families {
        match tallies.get(name) {
            Some(tally) if tally.checks > 0 => families.push(KillrateFamilySummary {
                family: name.clone(),
                checks: tally.checks,
                killed: tally.killed,
                vacuous: tally.vacuous,
                skipped: tally.skipped,
                vacuous_pointers: tally.vacuous_pointers.iter().cloned().collect(),
                reports: tally.reports.iter().cloned().collect(),
            }),
            _ => uncovered.push(name.clone()),
        }
    }
    (families, uncovered)
}

/// 总判定：声明族非空、无缺报告族、各族 vacuous 全为 0。
fn verdict_all_vacuous_zero(
    request: &KillrateSummaryRequest,
    families: &[KillrateFamilySummary],
    uncovered: &[String],
) -> bool {
    !request.declared_families.is_empty()
        && uncovered.is_empty()
        && families.iter().all(|family| family.vacuous == 0)
}

fn counts_of(families: &[KillrateFamilySummary], reports: usize) -> KillrateSummaryCounts {
    KillrateSummaryCounts {
        families: families.len() as u64,
        reports: reports as u64,
        checks: families.iter().map(|family| family.checks).sum(),
        killed: families.iter().map(|family| family.killed).sum(),
        vacuous: families.iter().map(|family| family.vacuous).sum(),
        skipped: families.iter().map(|family| family.skipped).sum(),
    }
}

/// 组装产物（唯一实现；违例核按同一口径复算）。
fn build_summary(request: KillrateSummaryRequest) -> KillrateSummary {
    let tallies = tally_families(&request);
    let (families, uncovered) = split_declared(&request, &tallies);
    let all_vacuous_zero = verdict_all_vacuous_zero(&request, &families, &uncovered);
    let counts = counts_of(&families, request.reports.len());
    KillrateSummary {
        schema: SCHEMA_KILLRATE_SUMMARY.into(),
        provenance: request.provenance.clone(),
        declared_families: request.declared_families.clone(),
        families,
        uncovered_families: uncovered,
        all_vacuous_zero,
        counts,
        request,
    }
}

/// 逐族汇总纯生产者：聚合调用方供给的台账，点名空转与缺报告，返回前自检。
///
/// 拒绝而不是修补：请求 schema 不对、出处为空、声明族为空/重复/空名、
/// 任一份台账自身不自洽（计数撒谎、空转藏列表）都直接 Err。
pub fn summarize_killrate(req: KillrateSummaryRequest) -> Result<KillrateSummary, String> {
    if req.schema != SCHEMA_KILLRATE_SUMMARY_REQUEST {
        return Err(format!(
            "request schema 必须是 `{SCHEMA_KILLRATE_SUMMARY_REQUEST}`，得到 `{}`",
            req.schema
        ));
    }
    if req.provenance.trim().is_empty() {
        return Err("provenance 不能为空".into());
    }
    if req.declared_families.is_empty() {
        return Err(
            "declared_families 为空：没有声明收口范围就没有全族结论，vacuous=0 不构成绿灯".into(),
        );
    }
    let mut declared = BTreeSet::new();
    for name in &req.declared_families {
        if name.trim().is_empty() {
            return Err("declared_families 含空族名".into());
        }
        if !declared.insert(name.as_str()) {
            return Err(format!("declared_families 重复声明族 `{name}`"));
        }
    }
    for (index, report) in req.reports.iter().enumerate() {
        let violations = killrate_violations(report);
        if !violations.is_empty() {
            return Err(format!(
                "reports[{index}] 不是自洽的 `{}` 台账：{}",
                crate::SCHEMA_KILLRATE,
                violations.join("; ")
            ));
        }
    }
    let summary = build_summary(req);
    let violations = killrate_summary_violations(&summary);
    if violations.is_empty() {
        Ok(summary)
    } else {
        Err(violations.join("; "))
    }
}

/// 汇总违例核（规则挂载待主控补）：从内嵌请求复算全部结论。
///
/// 复算面：逐族三计数与变体总数、空转点名、报告来源、缺报告点名、总判定、
/// 计数守恒、声明族一致性，以及每份内嵌台账自身的自洽性。
pub fn killrate_summary_violations(summary: &KillrateSummary) -> Vec<String> {
    let mut out = Vec::new();
    if summary.schema != SCHEMA_KILLRATE_SUMMARY {
        out.push(format!(
            "schema 必须是 `{SCHEMA_KILLRATE_SUMMARY}`，得到 `{}`",
            summary.schema
        ));
    }
    let request = &summary.request;
    if request.schema != SCHEMA_KILLRATE_SUMMARY_REQUEST {
        out.push(format!(
            "request.schema 必须是 `{SCHEMA_KILLRATE_SUMMARY_REQUEST}`，得到 `{}`",
            request.schema
        ));
    }
    if request.provenance.trim().is_empty() {
        out.push("request.provenance 不能为空".into());
    }
    if summary.provenance != request.provenance {
        out.push(format!(
            "provenance `{}` 与内嵌请求 `{}` 不一致",
            summary.provenance, request.provenance
        ));
    }
    if request.declared_families.is_empty() {
        out.push(
            "declared_families 为空：没有声明收口范围就没有全族结论，vacuous=0 不构成绿灯".into(),
        );
    }
    let mut declared = BTreeSet::new();
    for name in &request.declared_families {
        if name.trim().is_empty() {
            out.push("declared_families 含空族名".into());
        } else if !declared.insert(name.as_str()) {
            out.push(format!("declared_families 重复声明族 `{name}`"));
        }
    }
    if summary.declared_families != request.declared_families {
        out.push(format!(
            "declared_families {:?} 与内嵌请求 {:?} 不一致",
            summary.declared_families, request.declared_families
        ));
    }
    for (index, report) in request.reports.iter().enumerate() {
        for message in killrate_violations(report) {
            out.push(format!("request.reports[{index}]: {message}"));
        }
    }

    let tallies = tally_families(request);
    let (families, uncovered) = split_declared(request, &tallies);
    let expected_names: Vec<&str> = families.iter().map(|family| family.family.as_str()).collect();
    let got_names: Vec<&str> = summary
        .families
        .iter()
        .map(|family| family.family.as_str())
        .collect();
    if got_names != expected_names {
        out.push(format!(
            "families 族名单 {got_names:?} 与内嵌请求复算 {expected_names:?} 不一致（顺序按声明）"
        ));
    }
    for row in &summary.families {
        let path = format!("family[{}]", row.family);
        let Some(expected) = families.iter().find(|family| family.family == row.family) else {
            out.push(format!("{path}: 不在声明族复算结果里（未声明或无台账检查）"));
            continue;
        };
        for (name, got, want) in [
            ("checks", row.checks, expected.checks),
            ("killed", row.killed, expected.killed),
            ("vacuous", row.vacuous, expected.vacuous),
            ("skipped", row.skipped, expected.skipped),
        ] {
            if got != want {
                out.push(format!("{path}.{name}={got} 与逐条重算 {want} 不一致"));
            }
        }
        if row.checks != row.killed + row.vacuous + row.skipped {
            out.push(format!(
                "{path}: checks={} 不等于 killed+vacuous+skipped={}",
                row.checks,
                row.killed + row.vacuous + row.skipped
            ));
        }
        if row.vacuous_pointers != expected.vacuous_pointers {
            out.push(format!(
                "{path}.vacuous_pointers {:?} 与台账空转检查 {:?} 不一致",
                row.vacuous_pointers, expected.vacuous_pointers
            ));
        }
        if row.reports != expected.reports {
            out.push(format!(
                "{path}.reports {:?} 与台账报告来源 {:?} 不一致",
                row.reports, expected.reports
            ));
        }
    }
    if summary.uncovered_families != uncovered {
        out.push(format!(
            "uncovered_families {:?} 与内嵌请求复算 {:?} 不一致（声明了却没有台账检查的族必须点名）",
            summary.uncovered_families, uncovered
        ));
    }
    let expected_verdict = verdict_all_vacuous_zero(request, &families, &uncovered);
    if summary.all_vacuous_zero != expected_verdict {
        out.push(format!(
            "all_vacuous_zero={} 与复算 {expected_verdict} 不一致（声明族非空 + 无缺报告 + 各族 vacuous=0 才为 true）",
            summary.all_vacuous_zero
        ));
    }
    let expected_counts = counts_of(&families, request.reports.len());
    for (name, got, want) in [
        ("families", summary.counts.families, expected_counts.families),
        ("reports", summary.counts.reports, expected_counts.reports),
        ("checks", summary.counts.checks, expected_counts.checks),
        ("killed", summary.counts.killed, expected_counts.killed),
        ("vacuous", summary.counts.vacuous, expected_counts.vacuous),
        ("skipped", summary.counts.skipped, expected_counts.skipped),
    ] {
        if got != want {
            out.push(format!("counts.{name}={got} 与逐族重算 {want} 不一致"));
        }
    }
    out
}

#[cfg(test)]
mod tests;