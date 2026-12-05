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

mod judgements;
use judgements::{compute, evidence_input_violations};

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
