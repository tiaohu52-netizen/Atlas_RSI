//! 检查虚构模型的构造和观测报告。
//!
//! 按逐项结果复算计数，用记录的参照和容差核对测量，保留未测和无法判定的原因。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// `atlas.foundry_math_validation/1`。
pub const SCHEMA_MATH_VALIDATION: &str = "atlas.foundry_math_validation/1";
/// `atlas.foundry_declare_validation/1`。
pub const SCHEMA_DECLARE_VALIDATION: &str = "atlas.foundry_declare_validation/1";
/// `atlas.foundry_emergent_validation/1`。
pub const SCHEMA_EMERGENT_VALIDATION: &str = "atlas.foundry_emergent_validation/1";
/// `atlas.foundry_cast_report/1`。
pub const SCHEMA_CAST_REPORT: &str = "atlas.foundry_cast_report/1";
/// `atlas.foundry_killrate/1`：把错误读数注入报告后，每类检查是否真的会失败。
pub const SCHEMA_KILLRATE: &str = "atlas.foundry_killrate/1";

/// 读数：数值、文本或布尔。声明验证里既有「命中数 ≥ 期望」的计数，
/// 也有「契约 id 必须相同」的文本比较，不能强行都当数值。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum Reading {
    /// 数值。
    Number(f64),
    /// 文本。
    Text(String),
    /// 布尔。
    Bool(bool),
}

impl Reading {
    /// 作为数值读取。
    pub fn number(&self) -> Option<f64> {
        match self {
            Reading::Number(value) => Some(*value),
            _ => None,
        }
    }
}

/// 一行回收判定。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ValidationRow {
    /// 被比较的量。
    pub quantity: String,
    /// 量所在位置（模型 / 张量 / target）。
    pub location: String,
    /// Atlas 测得值；未判定行可以没有测量。
    #[serde(default)]
    pub measured: Option<Reading>,
    /// 独立参照值；未判定行可以没有参照。
    #[serde(default)]
    pub reference: Option<Reading>,
    /// 判定容差（绝对）；`exact` 比较使用，未判定行可以没有。
    #[serde(default)]
    pub tolerance: Option<f64>,
    /// 容差来源（规格里的路径）；未判定行可以没有。
    #[serde(default)]
    pub tolerance_source: Option<String>,
    /// 比较方式：`exact`（默认，|差| ≤ 容差）、`at_least`（measured ≥ reference）、
    /// `identity`（两侧必须完全相同）。
    #[serde(default = "default_comparison")]
    pub comparison: String,
    /// `recovered` / `mismatch` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 未判定原因。
    #[serde(default)]
    pub reason: Option<String>,
    /// 证据指针；至少要有 spec_digest。
    #[serde(default)]
    pub provenance: Value,
}

fn default_comparison() -> String {
    "exact".into()
}

/// 报告计数。
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ValidationCounts {
    /// 模型数。
    pub models: u64,
    /// 行数。
    pub rows: u64,
    /// 回收数。
    pub recovered: u64,
    /// 不符数。
    pub mismatch: u64,
    /// 未判定数。
    pub undetermined: u64,
    /// 需后端数。
    #[serde(default)]
    pub needs_backend: u64,
}

/// `atlas.foundry_math_validation/1` 与 `atlas.foundry_declare_validation/1` 根对象。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ValidationReport {
    /// 格式版本。
    pub schema: String,
    /// 产者脚本。
    pub generator: String,
    /// 产者版本。
    pub generator_version: String,
    /// 计数。
    pub counts: ValidationCounts,
    /// 逐行判定。
    pub rows: Vec<ValidationRow>,
}

/// 一个涌现 target 的验证块。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EmergentTarget {
    /// 被验证的契约 id。
    pub target: String,
    /// 实际执行的算子链。
    pub chain: Vec<String>,
    /// 计数。
    pub counts: ValidationCounts,
    /// 逐行判定。
    pub rows: Vec<ValidationRow>,
}

/// `atlas.foundry_emergent_validation/1` 根对象。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EmergentValidationReport {
    /// 格式版本。
    pub schema: String,
    /// 产者脚本。
    pub generator: String,
    /// 产者版本。
    pub generator_version: String,
    /// 每个 target 一块。
    pub targets: Vec<EmergentTarget>,
}

/// 一条铸造结果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CastResult {
    /// 规格 id。
    pub spec_id: String,
    /// `cast` / `honest_refusal` / `failure`。
    pub verdict: String,
    /// config 与声明的不一致项；`cast` 必须为空。
    #[serde(default)]
    pub config_mismatches: Vec<String>,
    /// 工件目录（相对 foundry 根）。
    #[serde(default)]
    pub artifact_dir: String,
    /// `model.safetensors` 摘要。
    #[serde(default)]
    pub artifact_digest: String,
    /// 生成器版本（工件自带）。
    #[serde(default)]
    pub model_generator_version: String,
    /// 工件实际实现的轴。
    #[serde(default)]
    pub realized_axes: Value,
}

/// `atlas.foundry_cast_report/1` 根对象。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CastReport {
    /// 格式版本。
    pub schema: String,
    /// 产者脚本。
    pub generator: String,
    /// 产者版本。
    pub generator_version: String,
    /// 计数。
    pub counts: CastCounts,
    /// 逐规格结果。
    pub results: Vec<CastResult>,
}

/// 铸造计数。
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CastCounts {
    /// 尝试数。
    pub attempted: u64,
    /// 成功数。
    pub cast: u64,
    /// 诚实拒绝数。
    pub honest_refusal: u64,
    /// 失败数。
    pub failure: u64,
}

/// 比较是否成立；`exact` 用绝对容差，`at_least` 用于「至少覆盖」的计数，
/// `identity` 用于文本/布尔/枚举 id 的同一性。
pub fn comparison_holds(comparison: &str, measured: &Reading, reference: &Reading, tolerance: f64) -> bool {
    match comparison {
        "exact" => match (measured.number(), reference.number()) {
            (Some(measured), Some(reference)) => (measured - reference).abs() <= tolerance,
            _ => measured == reference,
        },
        "at_least" => match (measured.number(), reference.number()) {
            (Some(measured), Some(reference)) => measured >= reference,
            _ => false,
        },
        "identity" => measured == reference,
        _ => false,
    }
}

/// 单行判定：status 与 `|measured - reference|` 必须自洽。
pub fn row_violations(row: &ValidationRow) -> Vec<String> {
    let mut out = Vec::new();
    let path = format!("{}@{}", row.quantity, row.location);
    if row.quantity.trim().is_empty() {
        out.push(format!("{path}: quantity 不能为空"));
    }
    if row.location.trim().is_empty() {
        out.push(format!("{path}: location 不能为空"));
    }
    if let Some(tolerance) = row.tolerance {
        if !tolerance.is_finite() || tolerance < 0.0 {
            out.push(format!("{path}: tolerance 必须是非负有限数"));
        }
    }
    if matches!(row.status.as_str(), "recovered" | "mismatch") && row.tolerance.is_none() {
        out.push(format!("{path}: status={} 必须带 tolerance", row.status));
    }
    if matches!(row.status.as_str(), "recovered" | "mismatch")
        && row
            .tolerance_source
            .as_deref()
            .map(str::trim)
            .unwrap_or("")
            .is_empty()
    {
        out.push(format!("{path}: tolerance_source 不能为空（容差必须可追溯）"));
    }
    if !matches!(row.comparison.as_str(), "exact" | "at_least" | "identity") {
        out.push(format!(
            "{path}: 未知 comparison `{}`（只允许 exact / at_least / identity）",
            row.comparison
        ));
    }
    for (name, reading) in [("measured", &row.measured), ("reference", &row.reference)] {
        if let Some(Reading::Number(value)) = reading {
            if !value.is_finite() {
                out.push(format!("{path}: {name} 必须是有限数"));
            }
        }
    }
    let comparable = match (&row.measured, &row.reference) {
        (Some(measured), Some(reference)) => Some((measured, reference)),
        _ => {
            if matches!(row.status.as_str(), "recovered" | "mismatch") {
                out.push(format!(
                    "{path}: status={} 必须有 measured 与 reference",
                    row.status
                ));
            }
            None
        }
    };
    // 缺 tolerance 时**不折成 0.0**（§4.4「缺界不补 0」）：holds=None，未声明容差的
    // recovered/mismatch 行已由上面的「必须带 tolerance」单独判违例，不在此再算 0 容差。
    let holds = comparable.and_then(|(measured, reference)| {
        row.tolerance
            .map(|tolerance| comparison_holds(&row.comparison, measured, reference, tolerance))
    });
    match row.status.as_str() {
        "recovered" => {
            if holds == Some(false) {
                out.push(format!(
                    "{path}: status=recovered 但 comparison={} 不成立（measured={:?}, reference={:?}, tolerance={:?}）",
                    row.comparison, row.measured, row.reference, row.tolerance
                ));
            }
        }
        "mismatch" => {
            if holds == Some(true) {
                out.push(format!(
                    "{path}: status=mismatch 但 comparison={} 成立（measured={:?}, reference={:?}, tolerance={:?}）",
                    row.comparison, row.measured, row.reference, row.tolerance
                ));
            }
        }
        "undetermined" | "needs_backend" => {
            let reason = row.reason.as_deref().unwrap_or("").trim();
            if reason.is_empty() {
                out.push(format!("{path}: status={} 必须带 reason", row.status));
            }
        }
        other => out.push(format!("{path}: 未知 status `{other}`")),
    }
    let digest = row
        .provenance
        .get("spec_digest")
        .and_then(Value::as_str)
        .unwrap_or("");
    if digest.trim().is_empty() {
        out.push(format!("{path}: provenance.spec_digest 不能为空"));
    }
    out
}

/// 计数必须等于行统计，status 与容差必须自洽。
pub fn validation_violations(
    label: &str,
    counts: &ValidationCounts,
    rows: &[ValidationRow],
) -> Vec<String> {
    let mut out = Vec::new();
    if counts.rows as usize != rows.len() {
        out.push(format!(
            "{label}: counts.rows={} 与 rows.len()={} 不一致",
            counts.rows,
            rows.len()
        ));
    }
    let mut tallies = ValidationCounts { models: counts.models, rows: rows.len() as u64, ..Default::default() };
    for row in rows {
        match row.status.as_str() {
            "recovered" => tallies.recovered += 1,
            "mismatch" => tallies.mismatch += 1,
            "undetermined" => tallies.undetermined += 1,
            "needs_backend" => tallies.needs_backend += 1,
            _ => {}
        }
        out.extend(row_violations(row));
    }
    for (name, want, got) in [
        ("recovered", counts.recovered, tallies.recovered),
        ("mismatch", counts.mismatch, tallies.mismatch),
        ("undetermined", counts.undetermined, tallies.undetermined),
        ("needs_backend", counts.needs_backend, tallies.needs_backend),
    ] {
        if want != got {
            out.push(format!("{label}: counts.{name}={want} 与行统计 {got} 不一致"));
        }
    }
    let total = counts.recovered + counts.mismatch + counts.undetermined + counts.needs_backend;
    if total != counts.rows {
        out.push(format!(
            "{label}: 四种状态之和 {total} != counts.rows={}",
            counts.rows
        ));
    }
    if counts.models == 0 {
        out.push(format!("{label}: models 不能为 0"));
    }
    out
}

/// 校验 `atlas.foundry_math_validation/1` 或 `atlas.foundry_declare_validation/1`。
pub fn validation_report_violations(
    schema: &str,
    report: &ValidationReport,
) -> Vec<String> {
    let mut out = Vec::new();
    if report.schema != schema {
        out.push(format!("schema 必须是 `{schema}`，得到 `{}`", report.schema));
    }
    if report.generator.trim().is_empty() || report.generator_version.trim().is_empty() {
        out.push("generator / generator_version 不能为空".into());
    }
    out.extend(validation_violations("report", &report.counts, &report.rows));
    if report.rows.is_empty() {
        out.push("rows 为空：没有样本就没有验证".into());
    }
    out
}

/// 校验 `atlas.foundry_emergent_validation/1`。
pub fn emergent_violations(report: &EmergentValidationReport) -> Vec<String> {
    let mut out = Vec::new();
    if report.schema != SCHEMA_EMERGENT_VALIDATION {
        out.push(format!(
            "schema 必须是 `{SCHEMA_EMERGENT_VALIDATION}`，得到 `{}`",
            report.schema
        ));
    }
    if report.targets.is_empty() {
        out.push("targets 为空：没有 target 就没有涌现验证".into());
    }
    for target in &report.targets {
        let label = format!("target[{}]", target.target);
        if target.target.trim().is_empty() {
            out.push(format!("{label}: target 不能为空"));
        }
        if target.chain.is_empty() {
            out.push(format!("{label}: chain 不能为空（必须说明实际执行的算子链）"));
        }
        out.extend(validation_violations(&label, &target.counts, &target.rows));
        if target.rows.is_empty() {
            out.push(format!("{label}: rows 为空"));
        }
    }
    out
}

/// 校验 `atlas.foundry_cast_report/1`。
pub fn cast_violations(report: &CastReport) -> Vec<String> {
    let mut out = Vec::new();
    if report.schema != SCHEMA_CAST_REPORT {
        out.push(format!(
            "schema 必须是 `{SCHEMA_CAST_REPORT}`，得到 `{}`",
            report.schema
        ));
    }
    if report.counts.attempted as usize != report.results.len() {
        out.push(format!(
            "counts.attempted={} 与 results.len()={} 不一致",
            report.counts.attempted,
            report.results.len()
        ));
    }
    let (mut cast, mut refusal, mut failure) = (0, 0, 0);
    for result in &report.results {
        let path = format!("result[{}]", result.spec_id);
        match result.verdict.as_str() {
            "cast" => {
                cast += 1;
                if !result.config_mismatches.is_empty() {
                    out.push(format!(
                        "{path}: verdict=cast 但 config_mismatches 非空：{:?}",
                        result.config_mismatches
                    ));
                }
                if result.artifact_digest.trim().is_empty() {
                    out.push(format!("{path}: verdict=cast 但缺 artifact_digest"));
                }
                if result.model_generator_version.trim().is_empty() {
                    out.push(format!(
                        "{path}: verdict=cast 但缺 model_generator_version（工件必须自述生成器版本）"
                    ));
                }
                if result.realized_axes.as_object().map(|m| m.is_empty()).unwrap_or(true) {
                    out.push(format!("{path}: verdict=cast 但 realized_axes 为空"));
                }
            }
            "honest_refusal" => refusal += 1,
            "failure" => failure += 1,
            other => out.push(format!("{path}: 未知 verdict `{other}`")),
        }
    }
    for (name, want, got) in [
        ("cast", report.counts.cast, cast),
        ("honest_refusal", report.counts.honest_refusal, refusal),
        ("failure", report.counts.failure, failure),
    ] {
        if want != got {
            out.push(format!("counts.{name}={want} 与结果统计 {got} 不一致"));
        }
    }
    out
}
