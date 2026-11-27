//! `atlas.fuzz_report/1`：架构采样跑批的失败分类报告。
//!
//! 采样器按种子在开放轴上组合规格，每个采样跑一遍铸造 → 真值 → 测量 → 回收管线。
//! 结局只有五类：`ok`（管线自洽）、`crash`（工程 bug）、`silent_wrong`（与真值不符
//! 且未声明）、`architecture_guess`（未实现的轴被静默按默认架构铸造）、
//! `honest_refusal`（未实现的轴明确拒绝，是正确行为）。
//!
//! 报告是逐条事实：计数与覆盖必须能从用例重算，速率必须能从 elapsed_ms 重算。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// schema id。
pub const SCHEMA_FUZZ_REPORT: &str = "atlas.fuzz_report/1";

/// 采样跑通且产物通过 `atlas check`。
pub const OUTCOME_OK: &str = "ok";
/// 管线崩溃（工程 bug）。
pub const OUTCOME_CRASH: &str = "crash";
/// 与真值/oracle 不符且未声明（law 违例）。
pub const OUTCOME_SILENT_WRONG: &str = "silent_wrong";
/// 未声明的属性被按某默认架构铸造（隐形硬编码违例）。
pub const OUTCOME_ARCHITECTURE_GUESS: &str = "architecture_guess";
/// 未实现的 kind 明确拒绝（正确行为，记入覆盖报告）。
pub const OUTCOME_HONEST_REFUSAL: &str = "honest_refusal";

/// 结局白名单。
pub const OUTCOMES: [&str; 5] = [
    OUTCOME_OK,
    OUTCOME_CRASH,
    OUTCOME_SILENT_WRONG,
    OUTCOME_ARCHITECTURE_GUESS,
    OUTCOME_HONEST_REFUSAL,
];

/// 一个采样的结局。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct FuzzCase {
    /// 采样 id（在报告内唯一）。
    pub sample_id: String,
    /// 该采样在开放轴上的声明值（轴名 → 值）。
    pub axes: BTreeMap<String, String>,
    /// 结局（[`OUTCOMES`] 之一）。
    pub outcome: String,
    /// 结局原因；除 `ok` 外必须给出。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 规格内容摘要。
    pub spec_digest: String,
    /// 管线产出的回收报告摘要；仅 `ok` 必须给出。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub report_digest: Option<String>,
    /// 该采样耗时（毫秒）。
    pub duration_ms: u64,
}

/// 按结局统计的计数（必须与逐例重算一致）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct FuzzCounts {
    /// 采样总数。
    pub samples: usize,
    /// 管线自洽的采样数。
    pub ok: usize,
    /// 诚实拒绝的采样数。
    pub honest_refusal: usize,
    /// 三类失败的合计。
    pub failures: usize,
    /// 崩溃数。
    pub crash: usize,
    /// 静默错数。
    pub silent_wrong: usize,
    /// 架构猜测数。
    pub architecture_guess: usize,
}

/// 跑批实测：只登记实测值与由它算出的速率，不设目标值。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FuzzMeasurement {
    /// 整个跑批的墙钟耗时（毫秒）。
    pub elapsed_ms: u64,
    /// 参与计时的采样数。
    pub samples: u64,
    /// 由 `samples / elapsed_ms` 换算的每小时用例数。
    pub cases_per_hour: f64,
}

/// `atlas.fuzz_report/1` 根对象。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FuzzReport {
    /// 格式版本。
    pub schema: String,
    /// 生产者脚本名。
    pub generator: String,
    /// 生产者版本。
    pub generator_version: String,
    /// 采样种子；同一 seed + 样本数必须复现同一组规格。
    pub seed: u64,
    /// 逐采样结局。
    pub cases: Vec<FuzzCase>,
    /// 结局计数。
    pub counts: FuzzCounts,
    /// 开放轴的实测覆盖（轴名 → 出现过的值，升序去重）。
    pub coverage: BTreeMap<String, Vec<String>>,
    /// 跑批实测。
    pub measured: FuzzMeasurement,
    /// 人话说明（本批采样的边界与已知未实现轴）。
    pub note: String,
}

/// 从逐例结局重算计数。
pub fn fuzz_counts(cases: &[FuzzCase]) -> FuzzCounts {
    let mut counts = FuzzCounts {
        samples: cases.len(),
        ok: 0,
        honest_refusal: 0,
        failures: 0,
        crash: 0,
        silent_wrong: 0,
        architecture_guess: 0,
    };
    for case in cases {
        match case.outcome.as_str() {
            OUTCOME_OK => counts.ok += 1,
            OUTCOME_HONEST_REFUSAL => counts.honest_refusal += 1,
            OUTCOME_CRASH => counts.crash += 1,
            OUTCOME_SILENT_WRONG => counts.silent_wrong += 1,
            OUTCOME_ARCHITECTURE_GUESS => counts.architecture_guess += 1,
            _ => {}
        }
    }
    counts.failures = counts.crash + counts.silent_wrong + counts.architecture_guess;
    counts
}

/// 从逐例声明重算轴覆盖。
pub fn fuzz_coverage(cases: &[FuzzCase]) -> BTreeMap<String, Vec<String>> {
    let mut seen: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for case in cases {
        for (axis, value) in &case.axes {
            seen.entry(axis.clone()).or_default().insert(value.clone());
        }
    }
    seen.into_iter()
        .map(|(axis, values)| (axis, values.into_iter().collect()))
        .collect()
}

/// 重算并校验报告；返回全部违例（空 = 通过）。
pub fn fuzz_violations(report: &FuzzReport) -> Vec<String> {
    let mut violations = Vec::new();
    if report.schema != SCHEMA_FUZZ_REPORT {
        violations.push(format!(
            "schema 应为 {SCHEMA_FUZZ_REPORT}，得到 `{}`",
            report.schema
        ));
    }
    if report.generator.trim().is_empty() {
        violations.push("generator 不能为空".into());
    }
    if report.generator_version.trim().is_empty() {
        violations.push("generator_version 不能为空".into());
    }
    if report.note.trim().is_empty() {
        violations.push("note 必须说明本批采样的边界".into());
    }
    if report.cases.is_empty() {
        violations.push("跑批报告至少要有 1 条采样".into());
    }
    let mut sample_ids = BTreeSet::new();
    for case in &report.cases {
        let id = &case.sample_id;
        if id.trim().is_empty() {
            violations.push("采样 id 不能为空".into());
        } else if !sample_ids.insert(id.clone()) {
            violations.push(format!("采样 id 重复：{id}"));
        }
        if case.axes.is_empty() {
            violations.push(format!("采样 {id} 必须声明至少 1 个轴"));
        }
        for (axis, value) in &case.axes {
            if axis.trim().is_empty() || value.trim().is_empty() {
                violations.push(format!("采样 {id} 的轴名/轴值不能为空"));
            }
        }
        if case.spec_digest.trim().is_empty() {
            violations.push(format!("采样 {id} 缺规格摘要"));
        }
        if !OUTCOMES.contains(&case.outcome.as_str()) {
            violations.push(format!(
                "采样 {id} 的结局 `{}` 不在白名单 {:?}",
                case.outcome, OUTCOMES
            ));
            continue;
        }
        let reason = case.reason.as_deref().unwrap_or("").trim();
        match case.outcome.as_str() {
            OUTCOME_OK => {
                if !reason.is_empty() {
                    violations.push(format!("采样 {id} 判 ok 但附带失败原因 `{reason}`"));
                }
                if case
                    .report_digest
                    .as_deref()
                    .unwrap_or("")
                    .trim()
                    .is_empty()
                {
                    violations.push(format!("采样 {id} 判 ok 必须附回收报告摘要"));
                }
            }
            OUTCOME_HONEST_REFUSAL => {
                if reason.is_empty() {
                    violations.push(format!("采样 {id} 判 honest_refusal 必须给出拒绝原因"));
                }
                if case.report_digest.is_some() {
                    violations.push(format!("采样 {id} 判 honest_refusal 不应有回收报告"));
                }
            }
            _ => {
                if reason.is_empty() {
                    violations.push(format!(
                        "采样 {id} 判 {} 必须给出原因/证据",
                        case.outcome
                    ));
                }
            }
        }
    }
    let expected = fuzz_counts(&report.cases);
    if report.counts != expected {
        violations.push(format!(
            "counts 与逐例重算不一致：声明 {:?}，重算 {:?}",
            report.counts, expected
        ));
    }
    let coverage = fuzz_coverage(&report.cases);
    if report.coverage != coverage {
        violations.push(format!(
            "coverage 与逐例重算不一致：声明 {:?}，重算 {:?}",
            report.coverage, coverage
        ));
    }
    if report.measured.samples != report.cases.len() as u64 {
        violations.push(format!(
            "measured.samples（{}）必须等于采样数（{}）",
            report.measured.samples,
            report.cases.len()
        ));
    }
    if report.measured.elapsed_ms == 0 {
        violations.push("measured.elapsed_ms 必须 > 0".into());
    } else {
        let recomputed =
            report.measured.samples as f64 * 3_600_000.0 / report.measured.elapsed_ms as f64;
        let declared = report.measured.cases_per_hour;
        if !declared.is_finite() || (declared - recomputed).abs() > 1e-6 * recomputed.abs().max(1.0)
        {
            violations.push(format!(
                "cases_per_hour（{declared}）必须由 samples/elapsed_ms 重算得到（{recomputed}）"
            ));
        }
    }
    violations
}
