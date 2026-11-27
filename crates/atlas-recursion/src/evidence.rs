//! 从已有产物计算改进提案所需的证据。
//!
//! [`crate::gate_proposal`] 只消费调用方**手填**的逐条证据判定；谁从上游产物算出这些判定，
//! 此前没有归属。本模块就是那个生产者：给定一份改进提案 + 若干条上游产物
//! （foundry 单轴孪生 / equivalence 前向分歧 / envelope.assess 判定），逐条算出
//! [`GateEvidence`]（satisfied / refuted / missing），再按提案的需求顺序聚合。
//!
//! 项目约束：
//! - **收集证据不是执行、不是批准**：`authority` 恒 [`IMPROVEMENT_AUTHORITY`]（proposal）。
//!   本模块不铸造、不测量、不跑两条实现路径，只读调用方内嵌的上游产物本体。
//! - **不信任被篡改的产物**：每条 source 先过上游 crate 自己的判定核（自证），
//!   不自证一律降级 `missing` 并具名，绝不因为产物写着「满足」就采信。
//! - **未知不冒充等价**：未知 kind / 未知 requirement 是**输入违例**（具名拒绝），
//!   未知 verdict / 非 ready 状态是 `missing`，不补 0、不猜。
//! - **envelope 永不产 refuted**：它只回答「证据够不够」，不反驳主张。
//! - `verdict_preview` 由既有 [`crate::recompute_verdict_value`] 复算，不写第二份三态逻辑；
//!   它只是预览，真正的裁定仍由 `recursion.gate_proposal` 产出。
//!
//! 产物内嵌请求（含每条 source 的产物本体），规则 [`gate_evidence_collection_violations`]
//! 从同一份请求重跑 [`compute`]，逐字段具名比对——手改任何一条判定、原因、计数或预览即违例。
//!
//! # 三类上游产物的自证口径（复用 owning crate，不抄第二份判据）
//!
//! - `foundry.axis_twins`：[`atlas_foundry::axis_twin_violations`] + [`atlas_foundry::AxisTwin::recomputed_realized`]。
//!   上游核是**正向闸**（`foundry.axis_realized`）：它把「该轴未进入计算图」也记为违例。
//!   对本生产者而言那是**诚实的负结果**（⇒ refuted），不是产物造假。因此把上游违例分成两类：
//!   先逐对复核 `realized == recomputed_realized()`（不等即篡改 ⇒ missing），再把「未实现对」
//!   剔除后重跑上游核，两次违例的**交集**就是与「未实现」无关的那部分（元数据口径 +
//!   已实现对的结构问题）；交集非空 ⇒ missing。投影为空时核只追加 axes/pairs 两条空集违例，
//!   它们不出现在原报告违例里，因此交集恰好只剩元数据口径违例。
//! - `equivalence.divergence`：atlas-equivalence 未暴露 `*_violations` 核，产物也不内嵌声明
//!   （[`atlas_equivalence::DivergenceMeasurement`] 只有读数），所以自证只能复核该 crate
//!   公开的不变量：schema id、status 词表、`verdict=undetermined ⇒ status 同步降级`
//!   （`evaluate_divergence` 自己的规则）、非 ready 必带 reasons、读数有限、
//!   `fd_mean` 落在逐条分歧的 min..max 之间，边界计入上游顺序求和与除法的舍入误差。**verdict 本身无法由产物独立复算**
//!   （缺 `eps_eq` 与输入集）——这是上游契约的缺口，此处具名保留，不假装复算过。
//! - `envelope.assess`：[`atlas_envelope::assess_answerability`] 对产物内嵌的 `request` 重放，
//!   status 与五个分区清单、谓词轨迹逐字段比对（与 `envelope.assessment_consistency` 同口径）。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use atlas_envelope::{assess_answerability, EvidenceAssessment, EvidenceStatus};
use atlas_equivalence::{
    divergence_verdict_violations, DivergenceMeasurement, SCHEMA_DIVERGENCE_MEASUREMENT,
};
use atlas_foundry::{axis_twin_violations, AxisTwin, AxisTwins};

use crate::{
    improvement_proposal_violations, recompute_verdict_value, GateEvidence, ImprovementProposal,
    EVIDENCE_MISSING, EVIDENCE_REFUTED, EVIDENCE_SATISFIED, EVIDENCE_STATUSES,
    IMPROVEMENT_AUTHORITY,
};

/// 门控证据收集产物契约 id。
pub const SCHEMA_GATE_EVIDENCE_COLLECTION: &str = "atlas.gate_evidence_collection/1";
/// 门控证据收集请求契约 id（装配端口契约；请求体即 [`GateEvidenceRequest`]）。
pub const SCHEMA_GATE_EVIDENCE_REQUEST: &str = "atlas.gate_evidence_request/1";

/// source 种类：foundry 单轴孪生指纹报告（`atlas.foundry_axis_twins/1`）。
pub const SOURCE_FOUNDRY_AXIS_TWINS: &str = "foundry.axis_twins";
/// source 种类：equivalence 前向分歧测量（`atlas.divergence_measurement/1`）。
pub const SOURCE_EQUIVALENCE_DIVERGENCE: &str = "equivalence.divergence";
/// source 种类：envelope 声明级可答性判定（`atlas.evidence_assessment/1`）。
pub const SOURCE_ENVELOPE_ASSESS: &str = "envelope.assess";
/// source 种类白名单（内置种类；未知 kind 是输入违例，不是静默 missing）。
pub const EVIDENCE_SOURCE_KINDS: [&str; 3] = [
    SOURCE_FOUNDRY_AXIS_TWINS,
    SOURCE_EQUIVALENCE_DIVERGENCE,
    SOURCE_ENVELOPE_ASSESS,
];

/// 上游分歧测量的等价判定：经验等价被支持（`evaluate_divergence` 的词表）。
pub const DIVERGENCE_EQUIVALENT: &str = "empirical_equivalence_supported";
/// 上游分歧测量的等价判定：不等价。
pub const DIVERGENCE_NON_EQUIVALENT: &str = "non_equivalent";
/// 上游分歧测量的等价判定：未判定（缺等价界 / CI 横跨界）。
pub const DIVERGENCE_UNDETERMINED: &str = "undetermined";
/// 上游分歧测量的就绪状态（`DivergenceMeasurement.status` 文档词表之一）。
pub const DIVERGENCE_READY: &str = "ready";
/// 上游分歧测量的 status 词表（`ready` / `missing` / `undetermined` / `needs_backend`）。
pub const DIVERGENCE_STATUSES: [&str; 4] =
    [DIVERGENCE_READY, "missing", "undetermined", "needs_backend"];

/// 证据收集错误。
#[derive(Debug, Clone, PartialEq)]
pub enum EvidenceError {
    /// 输入非法。
    Invalid(String),
}

impl EvidenceError {
    /// 人话原因。
    pub fn reason(&self) -> &str {
        match self {
            Self::Invalid(message) => message,
        }
    }
}

/// 一条上游证据：为哪条需求作证、哪类产物、指针、以及**产物本体**。
///
/// `artifact` 内嵌上游产物原文（不是路径），使规则能脱离外部文件独立复算；
/// `axis` 只在 `kind = foundry.axis_twins` 时被消费（声明这份孪生报告为哪个轴作证）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EvidenceSource {
    /// 对应的证据需求（必须出现在提案的 `evidence_requirements` 里）。
    pub requirement: String,
    /// 产物种类（[`EVIDENCE_SOURCE_KINDS`] 之一）。
    pub kind: String,
    /// 证据指针（session / artifact / 组件调用），非空。
    pub reference: String,
    /// 孪生报告为哪个轴作证；`kind = foundry.axis_twins` 时必须非空。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub axis: Option<String>,
    /// 上游产物本体（按 kind 反序列化后跑该 crate 自己的判定核）。
    pub artifact: Value,
}

/// `atlas.gate_evidence_request/1` 根对象：提案 + 逐条上游产物。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GateEvidenceRequest {
    /// 格式版本。
    pub schema: String,
    /// 待收集证据的改进提案（提供需求清单与顺序）。
    pub proposal: ImprovementProposal,
    /// 上游证据（同一需求可以有多条；聚合规则见 [`collect_gate_evidence`]）。
    #[serde(default)]
    pub sources: Vec<EvidenceSource>,
    /// 出处。
    pub provenance: String,
}

/// 一条未收集到满足证据的需求（非 satisfied 逐条具名）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct UncollectedRequirement {
    /// 需求名。
    pub requirement: String,
    /// 为什么不是 satisfied（上游不自证 / 缺上游证据 / 被反驳 / 未判定）。
    pub reason: String,
}

/// 证据分区计数（必须与 `evidence` 一致且守恒）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct EvidenceCounts {
    /// 需求条数（等于提案的 `evidence_requirements` 长度）。
    pub requirements: usize,
    /// 满足的需求数。
    pub satisfied: usize,
    /// 被反驳的需求数。
    pub refuted: usize,
    /// 缺失的需求数。
    pub missing: usize,
}

/// `atlas.gate_evidence_collection/1` 根对象：内嵌请求，使规则可独立复算。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GateEvidenceCollection {
    /// 格式版本。
    pub schema: String,
    /// 内嵌请求（复算依据，含每条 source 的产物本体）。
    pub request: GateEvidenceRequest,
    /// 逐需求判定（按提案 `evidence_requirements` 的顺序，一条需求一条）。
    pub evidence: Vec<GateEvidence>,
    /// 所有非 satisfied 的需求与原因（按提案顺序）。
    pub uncollected: Vec<UncollectedRequirement>,
    /// 分区计数（与 evidence 一致且守恒）。
    pub counts: EvidenceCounts,
    /// 裁定预览：由 [`crate::recompute_verdict_value`] 复算（不是裁定本身）。
    pub verdict_preview: String,
    /// 权威：恒 `proposal`（收集证据不是执行、不是批准）。
    pub authority: String,
    /// 出处（等于内嵌请求的出处）。
    pub provenance: String,
}

/// 一条 source 的三态判定与具名原因（satisfied 时原因为空）。
struct Judgement {
    status: &'static str,
    reason: String,
}

fn satisfied() -> Judgement {
    Judgement {
        status: EVIDENCE_SATISFIED,
        reason: String::new(),
    }
}

fn missing(reason: impl Into<String>) -> Judgement {
    Judgement {
        status: EVIDENCE_MISSING,
        reason: reason.into(),
    }
}

fn refuted(reason: impl Into<String>) -> Judgement {
    Judgement {
        status: EVIDENCE_REFUTED,
        reason: reason.into(),
    }
}

/// 上游违例的首条（自证失败时具名引用 owning crate 自己的话）。
fn first_violation(violations: &[String]) -> String {
    match violations.first() {
        Some(message) => message.clone(),
        None => "上游核判定不自证但未给出明细".into(),
    }
}

/// 输入违例（生产者与规则共用，单一实现）。
fn evidence_input_violations(request: &GateEvidenceRequest) -> Vec<String> {
    let mut out = Vec::new();
    if request.schema != SCHEMA_GATE_EVIDENCE_REQUEST {
        out.push(format!(
            "schema 必须是 `{SCHEMA_GATE_EVIDENCE_REQUEST}`，得到 `{}`",
            request.schema
        ));
    }
    out.extend(improvement_proposal_violations(&request.proposal));
    if request.provenance.trim().is_empty() {
        out.push("provenance 不能为空".into());
    }
    for (index, source) in request.sources.iter().enumerate() {
        let path = format!("sources[{index}]");
        if !request
            .proposal
            .evidence_requirements
            .contains(&source.requirement)
        {
            out.push(format!(
                "{path}: requirement `{}` 不在提案的 evidence_requirements 里（不许为没声明的需求造证据）",
                source.requirement
            ));
        }
        if !EVIDENCE_SOURCE_KINDS.contains(&source.kind.as_str()) {
            out.push(format!(
                "{path}: 未知 kind `{}`（只允许 {}）",
                source.kind,
                EVIDENCE_SOURCE_KINDS.join(" / ")
            ));
        }
        if source.reference.trim().is_empty() {
            out.push(format!("{path}: reference 不能为空（证据指针）"));
        }
        if source.kind == SOURCE_FOUNDRY_AXIS_TWINS
            && source
                .axis
                .as_deref()
                .map(str::trim)
                .filter(|axis| !axis.is_empty())
                .is_none()
        {
            out.push(format!(
                "{path}: kind=`{SOURCE_FOUNDRY_AXIS_TWINS}` 必须声明 axis（这份孪生报告为哪个轴作证）"
            ));
        }
        if source.artifact.is_null() {
            out.push(format!(
                "{path}: artifact 不能为空（必须内嵌上游产物本体，规则才能独立复算）"
            ));
        }
    }
    out
}

/// 把「未实现对」剔除后的投影：只保留指纹重算已实现的对，轴声明随之收窄（保留原顺序与重数）。
///
/// 投影只删「未实现」这一事实及其后果，不改任何指纹、规格或元数据；
/// 因此原报告违例 ∩ 投影违例 = 与「未实现」无关的口径/结构违例。
fn realized_projection(twins: &AxisTwins) -> AxisTwins {
    let mut projection = twins.clone();
    projection.pairs.retain(|pair| pair.recomputed_realized());
    let witnessed: Vec<&str> = projection
        .pairs
        .iter()
        .map(|pair| pair.axis.as_str())
        .collect();
    projection
        .axes
        .retain(|axis| witnessed.contains(&axis.as_str()));
    projection
}

/// `foundry.axis_twins`：声明轴是否真的进入计算图（复用上游判定核）。
fn judge_axis_twins(source: &EvidenceSource) -> Judgement {
    let twins: AxisTwins = match serde_json::from_value(source.artifact.clone()) {
        Ok(twins) => twins,
        Err(error) => {
            return missing(format!(
                "上游产物不自证：无法按 {} 解析：{error}",
                atlas_foundry::SCHEMA_FOUNDRY_AXIS_TWINS
            ))
        }
    };
    let Some(axis) = source
        .axis
        .as_deref()
        .map(str::trim)
        .filter(|axis| !axis.is_empty())
    else {
        return missing(format!(
            "kind=`{SOURCE_FOUNDRY_AXIS_TWINS}` 缺 axis 声明，不知道这份报告为哪个轴作证"
        ));
    };
    let upstream = axis_twin_violations(&twins);
    // 篡改检测：声明的 realized 必须等于上游指纹重算（不等即产物不自证）。
    if twins
        .pairs
        .iter()
        .any(|pair| pair.realized != pair.recomputed_realized())
    {
        return missing(format!("上游产物不自证：{}", first_violation(&upstream)));
    }
    // 口径/结构自证：与「未实现」无关的违例（见模块文档的交集口径）。
    let projected = axis_twin_violations(&realized_projection(&twins));
    if let Some(message) = upstream.iter().find(|item| projected.contains(*item)) {
        return missing(format!("上游产物不自证：{message}"));
    }
    let pairs: Vec<&AxisTwin> = twins
        .pairs
        .iter()
        .filter(|pair| pair.axis == axis)
        .collect();
    if pairs.is_empty() {
        return missing(format!("孪生报告没有轴 {axis} 的对"));
    }
    if pairs.iter().any(|pair| pair.realized) {
        return satisfied();
    }
    refuted(format!(
        "轴 {axis} 的孪生指纹相同 ⇒ 该轴未进入计算图（声明的机制被反驳）"
    ))
}

/// 分歧测量的公开不变量（atlas-equivalence 未暴露 violations 核，见模块文档）。
fn divergence_self_violations(measurement: &DivergenceMeasurement) -> Vec<String> {
    let mut out = Vec::new();
    if measurement.schema != SCHEMA_DIVERGENCE_MEASUREMENT {
        out.push(format!(
            "schema 必须是 `{SCHEMA_DIVERGENCE_MEASUREMENT}`，得到 `{}`",
            measurement.schema
        ));
    }
    if !DIVERGENCE_STATUSES.contains(&measurement.status.as_str()) {
        out.push(format!(
            "未知 status `{}`（只允许 {}）",
            measurement.status,
            DIVERGENCE_STATUSES.join(" / ")
        ));
    }
    if measurement.equivalence_verdict == DIVERGENCE_UNDETERMINED
        && measurement.status == DIVERGENCE_READY
    {
        out.push(
            "equivalence_verdict=undetermined 时 status 不得为 ready（上游核把结论不成立同步降级）"
                .into(),
        );
    }
    if measurement.status != DIVERGENCE_READY && measurement.reasons.is_empty() {
        out.push("非 ready 的分歧测量必须带 reasons（降级原因不能缺席）".into());
    }
    if !measurement.fd_mean.is_finite() {
        out.push("fd_mean 必须是有限读数".into());
    }
    if measurement.fd_sequence.is_empty() {
        out.push("fd_sequence 为空：没有逐条分歧就没有 fd_mean".into());
    } else {
        let mut lower = f64::INFINITY;
        let mut upper = f64::NEG_INFINITY;
        for fd in &measurement.fd_sequence {
            if !fd.is_finite() {
                out.push("fd_sequence 含非有限读数".into());
            }
            lower = lower.min(*fd);
            upper = upper.max(*fd);
        }
        // The producer sums non-negative f64 distances in order, then divides.
        // gamma_n bounds the relative error of those n rounded operations.
        let n_u = measurement.fd_sequence.len() as f64 * (f64::EPSILON / 2.0);
        let rounding_bound = upper.abs().max(lower.abs()) * (n_u / (1.0 - n_u));
        if measurement.fd_mean < lower - rounding_bound
            || measurement.fd_mean > upper + rounding_bound
        {
            out.push(format!(
                "fd_mean={} 不在逐条分歧的 min..max（{lower}..{upper}）之间",
                measurement.fd_mean
            ));
        }
    }
    for (name, sequence) in [
        ("fe_sequence_a", &measurement.fe_sequence_a),
        ("fe_sequence_b", &measurement.fe_sequence_b),
        ("eta_sequence_a", &measurement.eta_sequence_a),
        ("eta_sequence_b", &measurement.eta_sequence_b),
    ] {
        if sequence.iter().any(|value| !value.is_finite()) {
            out.push(format!("{name} 含非有限读数"));
        }
    }
    out
}

/// `equivalence.divergence`：ready 时按上游 verdict 词表映射三态。
fn judge_divergence(source: &EvidenceSource) -> Judgement {
    let measurement: DivergenceMeasurement = match serde_json::from_value(source.artifact.clone()) {
        Ok(measurement) => measurement,
        Err(error) => {
            return missing(format!(
                "上游产物不自证：无法按 {SCHEMA_DIVERGENCE_MEASUREMENT} 解析：{error}"
            ))
        }
    };
    let violations = divergence_self_violations(&measurement);
    if !violations.is_empty() {
        return missing(format!("上游产物不自证：{}", first_violation(&violations)));
    }
    // verdict 独立复算：eps_eq 在场时 verdict 由 (fd_mean, eps_eq, bootstrap_ci)
    // 完整决定（单一实现 = atlas-equivalence 的复算核）；缺省 ⇒ 无法复算，
    // 如实降级 missing，不把声明式判定冒充已复算。
    let verdict_violations = divergence_verdict_violations(&measurement);
    if !verdict_violations.is_empty() {
        return missing(format!(
            "上游产物不自证：verdict 复算不一致 —— {}",
            first_violation(&verdict_violations)
        ));
    }
    if measurement.eps_eq.is_none() {
        return missing(String::from(
            "上游分歧测量缺 eps_eq：等价判定无法由 (fd_mean, eps_eq, bootstrap_ci) 独立复算；\
             请在 equivalence 声明里给出 eps_eq 后重跑 divergence",
        ));
    }
    if measurement.status != DIVERGENCE_READY {
        return missing(format!(
            "上游分歧测量 status=`{}` 非 ready：{}",
            measurement.status,
            measurement.reasons.join("; ")
        ));
    }
    match measurement.equivalence_verdict.as_str() {
        DIVERGENCE_EQUIVALENT => satisfied(),
        DIVERGENCE_NON_EQUIVALENT => refuted(format!(
            "分歧测量判定 `{DIVERGENCE_NON_EQUIVALENT}`：两条实现路径不等价，声明的等价性被反驳"
        )),
        DIVERGENCE_UNDETERMINED => missing(format!(
            "分歧测量判定 `{DIVERGENCE_UNDETERMINED}`：等价性未判定，不冒充等价"
        )),
        other => missing(format!(
            "分歧测量给出未知 equivalence_verdict `{other}`：未知判定不得冒充等价"
        )),
    }
}

/// envelope 的 status 词表 → 三态（**永不 refuted**：它只说证据够不够，不反驳主张）。
///
/// 直接对上游枚举穷尽匹配：上游新增状态时这里编译期报错，不会静默落进某一态。
fn envelope_three_state(status: EvidenceStatus) -> (&'static str, &'static str) {
    match status {
        EvidenceStatus::Answerable => (EVIDENCE_SATISFIED, "answerable"),
        EvidenceStatus::Insufficient => (EVIDENCE_MISSING, "insufficient"),
        EvidenceStatus::Undetermined => (EVIDENCE_MISSING, "undetermined"),
        EvidenceStatus::Invalid => (EVIDENCE_MISSING, "invalid"),
    }
}

/// 记录产物与按内嵌 request 重放结果的逐字段差异（首条具名）。
fn assessment_drift(
    recorded: &EvidenceAssessment,
    recomputed: &EvidenceAssessment,
) -> Option<String> {
    if recorded.status != recomputed.status {
        return Some(format!(
            "status 记录为 `{}`，按内嵌 request 复算为 `{}`",
            envelope_three_state(recorded.status).1,
            envelope_three_state(recomputed.status).1
        ));
    }
    for (field, got, want) in [
        ("satisfied", &recorded.satisfied, &recomputed.satisfied),
        ("missing", &recorded.missing, &recomputed.missing),
        ("blocked", &recorded.blocked, &recomputed.blocked),
        (
            "optional_missing",
            &recorded.optional_missing,
            &recomputed.optional_missing,
        ),
        (
            "optional_blocked",
            &recorded.optional_blocked,
            &recomputed.optional_blocked,
        ),
    ] {
        if got != want {
            return Some(format!(
                "{field} 记录为 {got:?}，按内嵌 request 复算为 {want:?}"
            ));
        }
    }
    if recorded.predicate_trace != recomputed.predicate_trace {
        return Some("predicate_trace 与按内嵌 request 复算不一致".into());
    }
    None
}

/// `envelope.assess`：用 owning crate 的判定入口重放内嵌请求，再按 status 词表映射。
fn judge_assessment(source: &EvidenceSource) -> Judgement {
    let recorded: EvidenceAssessment = match serde_json::from_value(source.artifact.clone()) {
        Ok(recorded) => recorded,
        Err(error) => {
            return missing(format!(
                "上游产物不自证：无法按 {} 解析：{error}",
                atlas_envelope::schema::SCHEMA_EVIDENCE_ASSESSMENT
            ))
        }
    };
    let recomputed = match assess_answerability(&recorded.request) {
        Ok(recomputed) => recomputed,
        Err(problem) => {
            return missing(format!(
                "上游产物不自证：按内嵌 request 重放 envelope.assess 失败：{problem}"
            ))
        }
    };
    if let Some(drift) = assessment_drift(&recorded, &recomputed) {
        return missing(format!("上游产物不自证：{drift}"));
    }
    let (status, label) = envelope_three_state(recorded.status);
    if status == EVIDENCE_SATISFIED {
        return satisfied();
    }
    missing(format!(
        "证据信封判定 `{label}`：它只说证据够不够，不反驳主张（missing={:?}、blocked={:?}）",
        recorded.missing, recorded.blocked
    ))
}

/// 逐 source 判定（未知 kind 在输入违例里已被拒；这里仍 fail-closed 到 missing）。
fn judge_source(source: &EvidenceSource) -> Judgement {
    match source.kind.as_str() {
        SOURCE_FOUNDRY_AXIS_TWINS => judge_axis_twins(source),
        SOURCE_EQUIVALENCE_DIVERGENCE => judge_divergence(source),
        SOURCE_ENVELOPE_ASSESS => judge_assessment(source),
        other => missing(format!("未知 kind `{other}`：不得冒充证据")),
    }
}

/// 一条需求的多条 source 聚合：任一 refuted ⇒ refuted；否则全 satisfied ⇒ satisfied；否则 missing。
fn aggregate(contributions: &[&Judgement]) -> (&'static str, String) {
    if contributions.is_empty() {
        return (EVIDENCE_MISSING, "缺上游证据".into());
    }
    let reasons: Vec<&str> = contributions
        .iter()
        .filter(|judgement| judgement.status == EVIDENCE_REFUTED)
        .map(|judgement| judgement.reason.as_str())
        .collect();
    if !reasons.is_empty() {
        return (EVIDENCE_REFUTED, reasons.join("; "));
    }
    if contributions
        .iter()
        .all(|judgement| judgement.status == EVIDENCE_SATISFIED)
    {
        return (EVIDENCE_SATISFIED, String::new());
    }
    let reasons: Vec<&str> = contributions
        .iter()
        .filter(|judgement| judgement.status != EVIDENCE_SATISFIED)
        .map(|judgement| judgement.reason.as_str())
        .collect();
    (EVIDENCE_MISSING, reasons.join("; "))
}

/// 复算结果（生产者与规则共用）。
struct Computed {
    evidence: Vec<GateEvidence>,
    uncollected: Vec<UncollectedRequirement>,
    counts: EvidenceCounts,
    verdict_preview: String,
}

/// 收集复算：逐 source 判定 + 逐需求聚合（单一实现）。
fn compute(request: &GateEvidenceRequest) -> Computed {
    let judgements: Vec<Judgement> = request.sources.iter().map(judge_source).collect();
    let mut evidence = Vec::new();
    let mut uncollected = Vec::new();
    let mut satisfied = Vec::new();
    let mut refuted = Vec::new();
    let mut missing = Vec::new();
    for requirement in &request.proposal.evidence_requirements {
        let mut contributions = Vec::new();
        let mut references: Vec<&str> = Vec::new();
        for (source, judgement) in request.sources.iter().zip(&judgements) {
            if &source.requirement == requirement {
                contributions.push(judgement);
                references.push(source.reference.as_str());
            }
        }
        let (status, reason) = aggregate(&contributions);
        references.sort_unstable();
        references.dedup();
        evidence.push(GateEvidence {
            requirement: requirement.clone(),
            status: status.into(),
            reference: references.join(";"),
        });
        match status {
            EVIDENCE_SATISFIED => satisfied.push(requirement.clone()),
            EVIDENCE_REFUTED => refuted.push(requirement.clone()),
            _ => missing.push(requirement.clone()),
        }
        if status != EVIDENCE_SATISFIED {
            uncollected.push(UncollectedRequirement {
                requirement: requirement.clone(),
                reason,
            });
        }
    }
    let counts = EvidenceCounts {
        requirements: request.proposal.evidence_requirements.len(),
        satisfied: satisfied.len(),
        refuted: refuted.len(),
        missing: missing.len(),
    };
    Computed {
        evidence,
        uncollected,
        counts,
        verdict_preview: recompute_verdict_value(&satisfied, &refuted, &missing).into(),
    }
}

/// 门控证据收集纯生产者：提案 + 上游产物 → 逐需求三态判定（authority 恒 proposal）。
///
/// 返回前跑自己的违例核自检；输入违例（未知 kind / 未知 requirement / 空指针 /
/// 孪生报告缺 axis）具名拒绝，不降级成静默 missing。
pub fn collect_gate_evidence(
    req: GateEvidenceRequest,
) -> Result<GateEvidenceCollection, EvidenceError> {
    let violations = evidence_input_violations(&req);
    if !violations.is_empty() {
        return Err(EvidenceError::Invalid(violations.join("; ")));
    }
    let computed = compute(&req);
    let provenance = req.provenance.clone();
    let collection = GateEvidenceCollection {
        schema: SCHEMA_GATE_EVIDENCE_COLLECTION.into(),
        request: req,
        evidence: computed.evidence,
        uncollected: computed.uncollected,
        counts: computed.counts,
        verdict_preview: computed.verdict_preview,
        authority: IMPROVEMENT_AUTHORITY.into(),
        provenance,
    };
    let violations = gate_evidence_collection_violations(&collection);
    if violations.is_empty() {
        Ok(collection)
    } else {
        Err(EvidenceError::Invalid(violations.join("; ")))
    }
}

/// 证据收集违例核（规则 `recursion.gate_evidence_collection_sound`）：
/// 全部结论必须能由内嵌请求复算，逐字段具名比对。
pub fn gate_evidence_collection_violations(c: &GateEvidenceCollection) -> Vec<String> {
    let mut out = Vec::new();
    if c.schema != SCHEMA_GATE_EVIDENCE_COLLECTION {
        out.push(format!(
            "schema 必须是 `{SCHEMA_GATE_EVIDENCE_COLLECTION}`，得到 `{}`",
            c.schema
        ));
    }
    out.extend(evidence_input_violations(&c.request));
    if c.authority != IMPROVEMENT_AUTHORITY {
        out.push(format!(
            "authority 必须是 `{IMPROVEMENT_AUTHORITY}`（收集证据不是执行、不是批准），得到 `{}`",
            c.authority
        ));
    }
    if c.provenance != c.request.provenance {
        out.push("provenance 必须等于内嵌请求的出处".into());
    }
    let computed = compute(&c.request);
    if c.evidence.len() != computed.evidence.len() {
        out.push(format!(
            "evidence 条数 {} 与提案需求数 {} 不一致（每条需求恰好一条判定）",
            c.evidence.len(),
            computed.evidence.len()
        ));
    }
    for (index, (got, want)) in c.evidence.iter().zip(&computed.evidence).enumerate() {
        for (field, recorded, recomputed) in [
            ("requirement", &got.requirement, &want.requirement),
            ("status", &got.status, &want.status),
            ("reference", &got.reference, &want.reference),
        ] {
            if recorded != recomputed {
                out.push(format!(
                    "evidence[{index}].{field} 记录为 `{recorded}`，按内嵌请求复算为 `{recomputed}`"
                ));
            }
        }
        if !EVIDENCE_STATUSES.contains(&got.status.as_str()) {
            out.push(format!(
                "evidence[{index}].status `{}` 未知（只允许 satisfied/refuted/missing）",
                got.status
            ));
        }
    }
    if c.uncollected.len() != computed.uncollected.len() {
        out.push(format!(
            "uncollected 条数 {} 与非 satisfied 需求数 {} 不一致",
            c.uncollected.len(),
            computed.uncollected.len()
        ));
    }
    for (index, (got, want)) in c.uncollected.iter().zip(&computed.uncollected).enumerate() {
        for (field, recorded, recomputed) in [
            ("requirement", &got.requirement, &want.requirement),
            ("reason", &got.reason, &want.reason),
        ] {
            if recorded != recomputed {
                out.push(format!(
                    "uncollected[{index}].{field} 记录为 `{recorded}`，按内嵌请求复算为 `{recomputed}`"
                ));
            }
        }
    }
    for (field, recorded, recomputed) in [
        (
            "requirements",
            c.counts.requirements,
            computed.counts.requirements,
        ),
        ("satisfied", c.counts.satisfied, computed.counts.satisfied),
        ("refuted", c.counts.refuted, computed.counts.refuted),
        ("missing", c.counts.missing, computed.counts.missing),
    ] {
        if recorded != recomputed {
            out.push(format!(
                "counts.{field} 记录为 {recorded}，按 evidence 分区复算为 {recomputed}"
            ));
        }
    }
    if c.counts.satisfied + c.counts.refuted + c.counts.missing != c.counts.requirements {
        out.push(format!(
            "counts 不守恒：satisfied({}) + refuted({}) + missing({}) ≠ requirements({})",
            c.counts.satisfied, c.counts.refuted, c.counts.missing, c.counts.requirements
        ));
    }
    if c.counts.requirements != c.evidence.len() {
        out.push(format!(
            "counts.requirements={} 与 evidence 条数 {} 不一致",
            c.counts.requirements,
            c.evidence.len()
        ));
    }
    if c.verdict_preview != computed.verdict_preview {
        out.push(format!(
            "verdict_preview `{}` 与证据三态复算 `{}` 不一致（有反驳 ⇒ rejected，缺证据 ⇒ undetermined）",
            c.verdict_preview, computed.verdict_preview
        ));
    }
    out
}

#[cfg(test)]
mod tests;
