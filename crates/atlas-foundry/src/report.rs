//! `atlas.foundry_report/1`：回收报告与判定。
//!
//! 报告把每条种植真值对上一次测量：`measured` 是 Atlas 读数，`expected` 是
//! 种植真值，`tolerance` 与 `tolerance_source` 来自 `atlas.planted_truth/1`。
//! 判定是数据驱动的：状态由三者的关系唯一决定，规则重算后与报告声明比对。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// schema id。
///
/// 实施修正：设计文档写的 `atlas.calibration_report/1` 已被 prescribe 的
/// 预测校准产物占用（形状完全不同），此处改用独立 id，不注册同 id 第二份契约。
pub const SCHEMA_FOUNDRY_REPORT: &str = "atlas.foundry_report/1";

/// 种植用例（带真值）。
pub const MODE_PLANTED: &str = "planted";
/// null 对照（不种植任何结构）。
pub const MODE_NULL: &str = "null";

/// 测量值落在容差内，真值被回收。
pub const STATUS_RECOVERED: &str = "recovered";
/// 测量值落在容差外，真值被反驳。
pub const STATUS_MISMATCH: &str = "mismatch";
/// 缺少测量值 / 参照 / 容差，不能判定。
pub const STATUS_UNDETERMINED: &str = "undetermined";
/// 需要后端才能测量（携带缺口），不是失败。
pub const STATUS_NEEDS_BACKEND: &str = "needs_backend";
/// 关系断言被测量反驳（变形测试）。
pub const STATUS_REFUTED: &str = "refuted";

/// 一个回收用例。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FoundryCase {
    /// 用例 id（causal_head / task_vector / known_spectrum / merge …）。
    pub case_id: String,
    /// `planted` 或 `null`。
    pub mode: String,
    /// null 对照对应的种植用例 id。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub null_of: Option<String>,
    /// 被检验的关系（自由串，如 `ablation_zero` / `function_vector_norm`）。
    pub relationship: String,
    /// 参与该用例的 session / 工件指针。
    #[serde(default)]
    pub sessions: Vec<String>,
    /// 用例级 `envelope.assess` 判定（种植用例必需；null 对照没有回收断言）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assessment: Option<CaseAssessment>,
    /// 逐量回收行。
    pub rows: Vec<RecoveryRow>,
}

/// 用例级判定：由既有 `envelope.assess` 对「回收 margin ≤ 容差」谓词求值。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CaseAssessment {
    /// `envelope.assess` 请求 id。
    pub request_id: String,
    /// envelope id。
    pub envelope: String,
    /// 判定产物 id。
    pub id: String,
    /// `answerable` / `insufficient` / `undetermined` / `invalid`。
    pub status: String,
    /// 满足的 requirement id。
    #[serde(default)]
    pub satisfied: Vec<String>,
    /// 缺失的 requirement id。
    #[serde(default)]
    pub missing: Vec<String>,
    /// 存在但不满足的 requirement id。
    #[serde(default)]
    pub blocked: Vec<String>,
}

/// 判定状态的白名单。
pub const ASSESSMENT_STATUSES: [&str; 4] = [
    "answerable",
    "insufficient",
    "undetermined",
    "invalid",
];

/// 一条回收行。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RecoveryRow {
    /// 量的名字（与真值行一致）。
    pub quantity: String,
    /// 位置（与真值行一致）。
    pub location: String,
    /// Atlas 测量值（缺 = 没测到）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured: Option<f64>,
    /// 种植真值（缺 = 真值没有声明这个量）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected: Option<f64>,
    /// 容差（缺 = 没有可声明来源）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance: Option<f64>,
    /// 容差来源。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance_source: Option<String>,
    /// 判定状态。
    pub status: String,
    /// 真值 artifact 指针（`<path>#/<row>`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub truth_ref: Option<String>,
    /// 测量出处（session id / artifact 路径 / 组件调用）。
    pub provenance: String,
    /// 读数来自哪个证据面，由生产者声明（词表开放：`worker_capture` 表示一次真实前向，
    /// `static_tensor` 表示静态张量分量，`declared_index` 表示容器索引面……）。
    /// 规则不能验声明是否说谎（那是 provenance 的责任），但要求声明存在、
    /// 且与 session 指针一致：**带 session 的读数才来自一次真实执行**。
    pub evidence_surface: String,
    /// 测量所用的 session（可选）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session: Option<String>,
}

/// 报告计数（必须与逐行重算一致）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ReportCounts {
    /// 种植用例数。
    pub planted_cases: usize,
    /// null 对照用例数。
    pub null_cases: usize,
    /// 总行数。
    pub rows: usize,
    /// `recovered` 行数。
    pub recovered: usize,
    /// `mismatch` 行数。
    pub mismatch: usize,
    /// `undetermined` 行数。
    pub undetermined: usize,
    /// `needs_backend` 行数。
    pub needs_backend: usize,
    /// `refuted` 行数。
    pub refuted: usize,
    /// 带执行 session 的行数：读数来自一次真实执行（前向 / 抽头）。
    pub session_backed_rows: usize,
    /// 不带 session 的行数：静态张量面或声明面的读数。
    pub no_session_rows: usize,
}

/// `atlas.foundry_report/1` 根对象。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FoundryReport {
    /// 格式版本。
    pub schema: String,
    /// 生产者名。
    pub generator: String,
    /// 生产者版本。
    pub generator_version: String,
    /// 生成时间（可选，仅作记录）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_at: Option<String>,
    /// 规格文件摘要。
    pub spec_digest: String,
    /// 真值文件摘要。
    pub truth_digest: String,
    /// 用例列表。
    pub cases: Vec<FoundryCase>,
    /// 计数。
    pub counts: ReportCounts,
    /// 说明（可选）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// 由三要素判定状态：缺任一或容差非正 ⇒ `undetermined`；否则按容差比较。
pub fn recovery_status(measured: Option<f64>, expected: Option<f64>, tolerance: Option<f64>) -> &'static str {
    let (Some(measured), Some(expected), Some(tolerance)) = (measured, expected, tolerance) else {
        return STATUS_UNDETERMINED;
    };
    if !measured.is_finite() || !expected.is_finite() || !tolerance.is_finite() || tolerance <= 0.0 {
        return STATUS_UNDETERMINED;
    }
    if (measured - expected).abs() <= tolerance {
        STATUS_RECOVERED
    } else {
        STATUS_MISMATCH
    }
}

/// 逐行重算计数。
pub fn report_counts(cases: &[FoundryCase]) -> ReportCounts {
    let mut counts = ReportCounts {
        planted_cases: 0,
        null_cases: 0,
        rows: 0,
        recovered: 0,
        mismatch: 0,
        undetermined: 0,
        needs_backend: 0,
        refuted: 0,
        session_backed_rows: 0,
        no_session_rows: 0,
    };
    for case in cases {
        match case.mode.as_str() {
            MODE_PLANTED => counts.planted_cases += 1,
            MODE_NULL => counts.null_cases += 1,
            _ => {}
        }
        for row in &case.rows {
            counts.rows += 1;
            if row.session.is_some() {
                counts.session_backed_rows += 1;
            } else {
                counts.no_session_rows += 1;
            }
            match row.status.as_str() {
                STATUS_RECOVERED => counts.recovered += 1,
                STATUS_MISMATCH => counts.mismatch += 1,
                STATUS_UNDETERMINED => counts.undetermined += 1,
                STATUS_NEEDS_BACKEND => counts.needs_backend += 1,
                STATUS_REFUTED => counts.refuted += 1,
                _ => {}
            }
        }
    }
    counts
}

fn status_known(status: &str) -> bool {
    matches!(
        status,
        STATUS_RECOVERED | STATUS_MISMATCH | STATUS_UNDETERMINED | STATUS_NEEDS_BACKEND | STATUS_REFUTED
    )
}

fn check_row(case: &FoundryCase, row: &RecoveryRow, violations: &mut Vec<String>) {
    let path = format!("cases[{}].rows[{}]", case.case_id, row.quantity);
    if !status_known(&row.status) {
        violations.push(format!("{path}: 未知回收状态 `{}`", row.status));
        return;
    }
    if row.provenance.trim().is_empty() {
        violations.push(format!("{path}: provenance 为空，测量无法追溯"));
    }
    if row.evidence_surface.trim().is_empty() {
        violations.push(format!("{path}: 必须声明 evidence_surface（读数来自哪个证据面）"));
    }
    match &row.session {
        Some(session) => {
            if !case.sessions.iter().any(|declared| declared == session) {
                violations.push(format!(
                    "{path}: session `{session}` 没登记在用例 sessions 里"
                ));
            }
        }
        // 没有 session 指针的行不能声称来自一次执行：`session_backed_rows` 与
        // `no_session_rows` 的划分因此是结构性的、可重算的，不依赖任何名字判断。
        None => {}
    }
    for (name, value) in [("measured", row.measured), ("expected", row.expected), ("tolerance", row.tolerance)] {
        if let Some(value) = value {
            if !value.is_finite() {
                violations.push(format!("{path}: {name} 不是有限数"));
            }
        }
    }
    let claimed = recovery_status(row.measured, row.expected, row.tolerance);
    match row.status.as_str() {
        STATUS_RECOVERED | STATUS_MISMATCH | STATUS_REFUTED => {
            if row.measured.is_none() || row.expected.is_none() || row.tolerance.is_none() {
                violations.push(format!("{path}: `{}` 必须同时给出 measured / expected / tolerance", row.status));
            }
            if row.tolerance.is_some_and(|t| t <= 0.0) {
                violations.push(format!("{path}: `{}` 的容差必须为正", row.status));
            }
            if row.tolerance_source.as_deref().unwrap_or("").trim().is_empty() {
                violations.push(format!("{path}: `{}` 必须声明容差来源", row.status));
            }
            if row.truth_ref.as_deref().unwrap_or("").trim().is_empty() {
                violations.push(format!("{path}: `{}` 必须附真值 artifact 指针", row.status));
            }
            if row.status != claimed {
                violations.push(format!("{path}: 声明 `{}` 与三要素重算 `{claimed}` 不一致", row.status));
            }
        }
        STATUS_UNDETERMINED => {
            if claimed == STATUS_RECOVERED {
                violations.push(format!("{path}: 满足容差却报 undetermined（静默放过）"));
            }
            if case.mode == MODE_NULL && row.measured.is_some() {
                // null 对照的唯一合法结论是「没有可识别效应」；带读数也必须是 undetermined，
                // 但读数本身不能与任何 effect 结论绑定（由下面的 null 规则统一约束）。
            }
        }
        STATUS_NEEDS_BACKEND => {}
        _ => {}
    }
}

/// 回收报告的违例（规则 `foundry.truth_recovery` 的判定核）。
pub fn recovery_violations(report: &FoundryReport) -> Vec<String> {
    let mut violations = Vec::new();
    if report.schema != SCHEMA_FOUNDRY_REPORT {
        violations.push(format!("schema 必须是 `{SCHEMA_FOUNDRY_REPORT}`"));
    }
    if report.generator.trim().is_empty() || report.generator_version.trim().is_empty() {
        violations.push("generator / generator_version 不能为空".into());
    }
    if report.spec_digest.trim().is_empty() || report.truth_digest.trim().is_empty() {
        violations.push("spec_digest / truth_digest 不能为空（报告必须锁定规格与真值）".into());
    }
    if report.cases.is_empty() {
        violations.push("报告没有任何用例".into());
    }
    let mut case_ids = std::collections::BTreeSet::new();
    for case in &report.cases {
        if !case_ids.insert(case.case_id.clone()) {
            violations.push(format!("用例 id `{}` 重复", case.case_id));
        }
        if case.mode != MODE_PLANTED && case.mode != MODE_NULL {
            violations.push(format!("用例 `{}` 的 mode 必须是 planted 或 null", case.case_id));
        }
        if case.rows.is_empty() {
            violations.push(format!("用例 `{}` 没有回收行", case.case_id));
        }
        let mut seen = std::collections::BTreeSet::new();
        for row in &case.rows {
            if !seen.insert((row.quantity.clone(), row.location.clone())) {
                violations.push(format!(
                    "用例 `{}` 的 (quantity, location) 重复：`{}` @ `{}`",
                    case.case_id, row.quantity, row.location
                ));
            }
            check_row(case, row, &mut violations);
        }
        match case.mode.as_str() {
            MODE_PLANTED => match &case.assessment {
                None => violations.push(format!(
                    "种植用例 `{}` 必须携带 envelope.assess 判定（校准报告走既有判定组合）",
                    case.case_id
                )),
                Some(assessment) => {
                    if !ASSESSMENT_STATUSES.contains(&assessment.status.as_str()) {
                        violations.push(format!(
                            "用例 `{}` 的 assessment 状态 `{}` 不在白名单",
                            case.case_id, assessment.status
                        ));
                    }
                    if assessment.request_id.trim().is_empty()
                        || assessment.envelope.trim().is_empty()
                        || assessment.id.trim().is_empty()
                    {
                        violations.push(format!("用例 `{}` 的 assessment 缺 request/envelope/id", case.case_id));
                    }
                    let evaluable: Vec<&RecoveryRow> = case
                        .rows
                        .iter()
                        .filter(|row| row.expected.is_some() && row.status != STATUS_NEEDS_BACKEND)
                        .collect();
                    let all_recovered =
                        !evaluable.is_empty() && evaluable.iter().all(|row| row.status == STATUS_RECOVERED);
                    if assessment.status == "answerable" && !all_recovered {
                        violations.push(format!(
                            "用例 `{}` 的 assessment 判 answerable，但存在未回收的可判定行",
                            case.case_id
                        ));
                    }
                    if assessment.status != "answerable" && all_recovered {
                        violations.push(format!(
                            "用例 `{}` 的 assessment 未判 answerable，但全部可判定行都 recovered",
                            case.case_id
                        ));
                    }
                }
            },
            MODE_NULL => {
                if case.assessment.is_some() {
                    violations.push(format!(
                        "null 用例 `{}` 不得携带回收判定（null 没有效应断言）",
                        case.case_id
                    ));
                }
            }
            _ => {}
        }
    }
    let planted: std::collections::BTreeSet<&str> = report
        .cases
        .iter()
        .filter(|case| case.mode == MODE_PLANTED)
        .map(|case| case.case_id.as_str())
        .collect();
    for case in &report.cases {
        if case.mode == MODE_NULL {
            match case.null_of.as_deref() {
                Some(target) if planted.contains(target) => {}
                Some(target) => violations.push(format!(
                    "null 用例 `{}` 的 null_of `{target}` 不是种植用例",
                    case.case_id
                )),
                None => violations.push(format!("null 用例 `{}` 缺 null_of", case.case_id)),
            }
            for row in &case.rows {
                if row.status != STATUS_UNDETERMINED {
                    violations.push(format!(
                        "null 用例 `{}` 的 `{}` 报 `{}`：null 对照不得产生效应结论",
                        case.case_id, row.quantity, row.status
                    ));
                }
            }
        }
    }
    let recomputed = report_counts(&report.cases);
    if recomputed != report.counts {
        violations.push(format!(
            "counts 与逐行重算不一致：声明 {:?}，重算 {:?}",
            report.counts, recomputed
        ));
    }
    violations
}
