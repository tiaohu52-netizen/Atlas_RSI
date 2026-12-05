//! 修改报告后重跑检查规则，逐项记录是否检出。
//!
//! 从 `validation.rs`（行数上限闸）拆出；`atlas.foundry_killrate/1` 的契约、
//! `killrate_violations` 复算与 `measure_killrate` 数据驱动生产者在此，
//! 家族分派的判定核经 `crate::validation` 引用（math / declare / emergent / cast）。

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::validation::{
    cast_violations, emergent_violations, validation_report_violations,
    CastReport, EmergentValidationReport, ValidationReport, SCHEMA_CAST_REPORT,
    SCHEMA_DECLARE_VALIDATION, SCHEMA_EMERGENT_VALIDATION, SCHEMA_KILLRATE,
    SCHEMA_MATH_VALIDATION,
};

/// `atlas.foundry_killrate/1` 计数。
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct KillrateCounts {
    /// 变体总数。
    pub checks: u64,
    /// 被规则杀掉的变体数。
    pub killed: u64,
    /// 规则放行的变体数（检查空转）。
    pub vacuous: u64,
    /// 夹具不适用而跳过的变体数。
    pub skipped: u64,
}

/// 一条杀伤率结果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct KillrateCheck {
    /// 检查标识（`family.mutation`）。
    pub check: String,
    /// 报告族（math / declare / emergent / cast / twins / chain）。
    pub family: String,
    /// `killed` / `vacuous` / `skipped`。
    pub verdict: String,
    /// 注入的变体说明。
    #[serde(default)]
    pub mutation: Option<String>,
    /// 跳过原因。
    #[serde(default)]
    pub detail: Option<String>,
    /// 规则给出的第一条违例（证据）。
    #[serde(default)]
    pub evidence: Option<String>,
}

/// `atlas.foundry_killrate/1` 根对象：错误读数注入后每类检查的杀伤情况。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct KillrateReport {
    /// 格式版本。
    pub schema: String,
    /// 生产者脚本。
    pub generator: String,
    /// 生产者版本。
    pub generator_version: String,
    /// 各报告族到报告路径的对照。
    #[serde(default)]
    pub reports: BTreeMap<String, String>,
    /// 计数。
    pub counts: KillrateCounts,
    /// 逐变体结果。
    pub checks: Vec<KillrateCheck>,
    /// 被放行的检查（必须为空才算有杀伤力）。
    #[serde(default)]
    pub vacuous: Vec<String>,
}

/// 校验 `atlas.foundry_killrate/1`：计数必须等于逐条统计，vacuous 列表必须一一对应。
pub fn killrate_violations(report: &KillrateReport) -> Vec<String> {
    let mut out = Vec::new();
    if report.schema != SCHEMA_KILLRATE {
        out.push(format!(
            "schema 必须是 `{SCHEMA_KILLRATE}`，得到 `{}`",
            report.schema
        ));
    }
    if report.checks.is_empty() {
        out.push("checks 为空：没有变体就没有杀伤率证据".into());
    }
    let mut ids = BTreeSet::new();
    let (mut killed, mut vacuous, mut skipped) = (0u64, 0u64, 0u64);
    for check in &report.checks {
        let path = format!("check[{}]", check.check);
        if check.check.trim().is_empty() {
            out.push("check 标识不能为空".into());
        } else if !ids.insert(check.check.as_str()) {
            out.push(format!("{path}: check 标识重复"));
        }
        if check.family.trim().is_empty() {
            out.push(format!("{path}: family 不能为空"));
        }
        match check.verdict.as_str() {
            "killed" => killed += 1,
            "vacuous" => {
                vacuous += 1;
                if check.mutation.as_deref().map(str::trim).unwrap_or("").is_empty() {
                    out.push(format!("{path}: verdict=vacuous 必须记录注入的变体"));
                }
            }
            "skipped" => {
                skipped += 1;
                if check.detail.as_deref().map(str::trim).unwrap_or("").is_empty() {
                    out.push(format!("{path}: verdict=skipped 必须记录跳过原因"));
                }
            }
            other => out.push(format!("{path}: 未知 verdict `{other}`")),
        }
    }
    for (name, want, got) in [
        ("checks", report.counts.checks, report.checks.len() as u64),
        ("killed", report.counts.killed, killed),
        ("vacuous", report.counts.vacuous, vacuous),
        ("skipped", report.counts.skipped, skipped),
    ] {
        if want != got {
            out.push(format!("counts.{name}={want} 与逐条统计 {got} 不一致"));
        }
    }
    let listed: BTreeSet<&str> = report.vacuous.iter().map(String::as_str).collect();
    let actual: BTreeSet<&str> = report
        .checks
        .iter()
        .filter(|check| check.verdict == "vacuous")
        .map(|check| check.check.as_str())
        .collect();
    if listed != actual {
        out.push(format!(
            "vacuous 列表 {:?} 与 verdict=vacuous 的检查 {:?} 不一致",
            listed, actual
        ));
    }
    out
}

/// `atlas.foundry_killrate_request/1`：杀伤率测量请求。
pub const SCHEMA_KILLRATE_REQUEST: &str = "atlas.foundry_killrate_request/1";

/// 一条杀伤率变异声明（调用方声明往报告哪个位置注入什么错误读数；核不硬编码变异）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct KillrateMutation {
    /// 检查标识（`family.mutation`，在本请求内唯一）。
    pub check: String,
    /// 报告族（必须等于被测报告的族：math / declare / emergent / cast）。
    pub family: String,
    /// 注入位置（报告内的 JSON pointer，如 `/rows/0/measured`）。
    pub pointer: String,
    /// 注入的错误读数（替换 pointer 处的值）。
    pub replacement: Value,
    /// 变异说明（verdict=vacuous 时必须留痕）。
    pub mutation: String,
}

/// 杀伤率测量请求：被测报告 + 调用方声明的变异集。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct KillrateRequest {
    /// 格式版本。
    pub schema: String,
    /// 被测的 foundry 报告（math / declare / emergent / cast 之一）。
    pub report: Value,
    /// 被测报告的来源标识（调用方声明，写入 KillrateReport.reports）。
    pub report_id: String,
    /// 变异集（非空）。
    pub mutations: Vec<KillrateMutation>,
    /// 生产者标识。
    pub generator: String,
    /// 生产者版本。
    pub generator_version: String,
    /// 出处。
    pub provenance: String,
}

/// 规则族杀伤率测量请求契约 id（P4 收口：全规则族，不止 foundry 四族）。
///
/// 契约归 foundry（台账族 `atlas.foundry_killrate/1` 的拥有者），**执行归 atlas-check**
/// （规则表的拥有者，`check.measure_killrate`）：foundry 不能依赖 check（会成环），
/// 而「变异能不能被规则杀掉」只有规则表自己答得了。产物仍是既有台账契约，不新造形状。
pub const SCHEMA_RULE_KILLRATE_REQUEST: &str = "atlas.rule_killrate_request/1";

/// 规则族杀伤率测量请求：调用方声明基线产物 + 规则集 + 变异集。
///
/// 核不硬编码族名单、不发明变异：`rule_ids` 与 `mutations` 全部由调用方供给
/// （语料在 `fixtures/killrate/<family>.json`，逐条带 `source_test` 证据链）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RuleKillrateRequest {
    /// 格式版本（[`SCHEMA_RULE_KILLRATE_REQUEST`]）。
    pub schema: String,
    /// 台账族名（调用方口径，写入 `KillrateReport.reports` 与逐条 `family`）。
    pub family: String,
    /// 参与判定的规则 id（非空、不重复；必须都在规则表里，未知 id 具名拒绝）。
    pub rule_ids: Vec<String>,
    /// 基线产物：必须**先被声明的规则集接受**，否则杀伤率无从谈起（核拒绝脏基线）。
    pub artifact: Value,
    /// 基线产物与变异声明的来源标识（调用方声明）。
    pub report_id: String,
    /// 变异集（非空；逐条 `family` 必须等于本请求的 `family`）。
    pub mutations: Vec<KillrateMutation>,
    /// 生产者标识。
    pub generator: String,
    /// 生产者版本。
    pub generator_version: String,
    /// 出处。
    pub provenance: String,
}

/// 报告 schema → 族名。
pub(crate) fn killrate_family(schema: &str) -> Option<&'static str> {
    match schema {
        SCHEMA_MATH_VALIDATION => Some("math"),
        SCHEMA_DECLARE_VALIDATION => Some("declare"),
        SCHEMA_EMERGENT_VALIDATION => Some("emergent"),
        SCHEMA_CAST_REPORT => Some("cast"),
        _ => None,
    }
}

/// 按报告 schema 分派到既有验证核；解析失败返回 Err（视为被裁判拒绝）。
pub(crate) fn run_family_kernel(schema: &str, report: &Value) -> Result<Vec<String>, String> {
    match schema {
        SCHEMA_MATH_VALIDATION | SCHEMA_DECLARE_VALIDATION => {
            let parsed: ValidationReport =
                serde_json::from_value(report.clone()).map_err(|error| error.to_string())?;
            Ok(validation_report_violations(schema, &parsed))
        }
        SCHEMA_EMERGENT_VALIDATION => {
            let parsed: EmergentValidationReport =
                serde_json::from_value(report.clone()).map_err(|error| error.to_string())?;
            Ok(emergent_violations(&parsed))
        }
        SCHEMA_CAST_REPORT => {
            let parsed: CastReport =
                serde_json::from_value(report.clone()).map_err(|error| error.to_string())?;
            Ok(cast_violations(&parsed))
        }
        other => Err(format!("未知报告 schema `{other}`")),
    }
}

/// 杀伤率测量纯生产者：逐变异注入 → 分派验证核 → killed/vacuous/skipped（数据驱动，可复算）。
///
/// killed = 裁判拒绝变异体（核给出违例，或变异体解析失败）；vacuous = 裁判放行变异体
/// （核无违例 ⇒ 该检查对此变异空转）；skipped = pointer 在被测报告里不存在（变异不适用）。
pub fn measure_killrate(req: KillrateRequest) -> Result<KillrateReport, String> {
    if req.schema != SCHEMA_KILLRATE_REQUEST {
        return Err(format!(
            "request schema 必须是 `{SCHEMA_KILLRATE_REQUEST}`，得到 `{}`",
            req.schema
        ));
    }
    let report_schema = req
        .report
        .get("schema")
        .and_then(Value::as_str)
        .ok_or("被测报告缺 schema 字段")?;
    let family = killrate_family(report_schema)
        .ok_or_else(|| format!("被测报告 schema `{report_schema}` 不是可测杀伤率的 foundry 族"))?;
    if req.report_id.trim().is_empty() {
        return Err("report_id 不能为空".into());
    }
    if req.generator.trim().is_empty() || req.generator_version.trim().is_empty() {
        return Err("generator / generator_version 不能为空".into());
    }
    if req.provenance.trim().is_empty() {
        return Err("provenance 不能为空".into());
    }
    if req.mutations.is_empty() {
        return Err("mutations 为空：没有变异就没有杀伤率证据".into());
    }
    let mut ids = BTreeSet::new();
    for mutation in &req.mutations {
        if mutation.check.trim().is_empty() {
            return Err("mutation.check 不能为空".into());
        }
        if !ids.insert(mutation.check.as_str()) {
            return Err(format!("mutation.check 重复：{}", mutation.check));
        }
        if mutation.family != family {
            return Err(format!(
                "mutation `{}` 的 family `{}` 与被测报告族 `{family}` 不一致",
                mutation.check, mutation.family
            ));
        }
        if mutation.pointer.trim().is_empty() {
            return Err(format!("mutation `{}` 的 pointer 不能为空", mutation.check));
        }
        if mutation.mutation.trim().is_empty() {
            return Err(format!("mutation `{}` 的说明不能为空", mutation.check));
        }
    }

    let mut checks = Vec::new();
    let mut vacuous = Vec::new();
    let (mut killed, mut vacuous_count, mut skipped) = (0u64, 0u64, 0u64);
    for mutation in &req.mutations {
        let mut mutant = req.report.clone();
        let applied = mutant
            .pointer_mut(&mutation.pointer)
            .map(|slot| *slot = mutation.replacement.clone());
        let (verdict, detail, evidence) = if applied.is_none() {
            skipped += 1;
            (
                "skipped",
                Some(format!("pointer `{}` 在被测报告里不存在", mutation.pointer)),
                None,
            )
        } else {
            match run_family_kernel(report_schema, &mutant) {
                Err(parse_error) => {
                    killed += 1;
                    ("killed", None, Some(format!("变异体被裁判拒绝（解析失败）：{parse_error}")))
                }
                Ok(violations) if !violations.is_empty() => {
                    killed += 1;
                    ("killed", None, Some(violations[0].clone()))
                }
                Ok(_) => {
                    vacuous_count += 1;
                    vacuous.push(mutation.check.clone());
                    ("vacuous", None, None)
                }
            }
        };
        checks.push(KillrateCheck {
            check: mutation.check.clone(),
            family: mutation.family.clone(),
            verdict: verdict.into(),
            mutation: Some(mutation.mutation.clone()),
            detail,
            evidence,
        });
    }
    let mut reports = BTreeMap::new();
    reports.insert(family.to_string(), req.report_id.clone());
    let report = KillrateReport {
        schema: SCHEMA_KILLRATE.into(),
        generator: req.generator,
        generator_version: req.generator_version,
        reports,
        counts: KillrateCounts {
            checks: checks.len() as u64,
            killed,
            vacuous: vacuous_count,
            skipped,
        },
        checks,
        vacuous,
    };
    let violations = killrate_violations(&report);
    if violations.is_empty() {
        Ok(report)
    } else {
        Err(violations.join("; "))
    }
}
