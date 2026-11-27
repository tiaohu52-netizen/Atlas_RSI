//! 检查 Atlas 源码改进各阶段的证据。
//!
//! 报告列出八个阶段、证据提供方及当前可继续的阶段。缺前置证据会阻止后续阶段，
//! 版本未变化会单独记录。提案、批准与发布由调用方提供。
//! `kernel_improvement_plan_violations` 从报告内的原始请求复算这些结论。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{
    improvement_proposal_violations, instrument_state_violations, ImprovementProposal,
    InstrumentState, EVIDENCE_MISSING, EVIDENCE_REFUTED, EVIDENCE_SATISFIED, EVIDENCE_STATUSES,
    IMPROVEMENT_AUTHORITY, TARGET_KERNEL,
};

/// 内核改进回路计划契约 id。
pub const SCHEMA_KERNEL_IMPROVEMENT_PLAN: &str = "atlas.kernel_improvement_plan/1";
/// 内核改进回路请求契约 id。
pub const SCHEMA_KERNEL_IMPROVE_REQUEST: &str = "atlas.kernel_improve_request/1";

/// 阶段：提案（外部/内核提出）。
pub const STAGE_PROPOSAL: &str = "proposal";
/// 阶段：两条实现路径的前向差分。
pub const STAGE_DIVERGENCE: &str = "divergence";
/// 阶段：裁判误收/漏收率校准。
pub const STAGE_CALIBRATION: &str = "calibration";
/// 阶段：门控四元组裁定。
pub const STAGE_GATE: &str = "gate";
/// 阶段：用户裁定（外部执行）。
pub const STAGE_RATIFICATION: &str = "ratification";
/// 阶段：发布新 code_version（外部执行）。
pub const STAGE_CODE_VERSION: &str = "code_version";
/// 阶段：仪器失效级联。
pub const STAGE_INVALIDATION: &str = "invalidation";
/// 阶段：重验后重新自述仪器。
pub const STAGE_REVALIDATION: &str = "revalidation";
/// 回路阶段顺序（编排脊柱，不是开放动作词表；开放词表在 action_registry）。
pub const KERNEL_IMPROVEMENT_STAGES: [&str; 8] = [
    STAGE_PROPOSAL,
    STAGE_DIVERGENCE,
    STAGE_CALIBRATION,
    STAGE_GATE,
    STAGE_RATIFICATION,
    STAGE_CODE_VERSION,
    STAGE_INVALIDATION,
    STAGE_REVALIDATION,
];

/// 生效状态：被前序阶段挡住（不是缺证据，也不是被反驳）。
pub const STAGE_BLOCKED: &str = "blocked";
/// 执行者：Atlas 证据检查。
pub const EXECUTOR_ATLAS: &str = "atlas";
/// 执行者：用户裁定。
pub const EXECUTOR_USER: &str = "user";
/// 执行者：外部执行器。
pub const EXECUTOR_EXTERNAL: &str = "external";

/// 回路错误。
#[derive(Debug, Clone, PartialEq)]
pub enum ImproveError {
    /// 输入非法。
    Invalid(String),
}

impl ImproveError {
    /// 人话原因。
    pub fn reason(&self) -> &str {
        match self {
            Self::Invalid(message) => message,
        }
    }
}

/// 调用方供给的一条阶段证据（证据检查的产物指针）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StageEvidence {
    /// 阶段名（[`KERNEL_IMPROVEMENT_STAGES`] 中由 Atlas 执行的那些）。
    pub stage: String,
    /// 证据状态（[`EVIDENCE_STATUSES`] 之一）。
    pub status: String,
    /// 证据指针（session / artifact / 组件调用产物）；satisfied/refuted 必须非空。
    #[serde(default)]
    pub reference: String,
}

/// 用户裁定（外部执行的输入，不是 Atlas 的判定）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Ratification {
    /// 是否批准。
    pub approved: bool,
    /// 裁定者（人/角色，不得为空）。
    pub adjudicator: String,
    /// 批准后发布的新 code_version（必须不同于当前仪器自述）。
    pub code_version: String,
    /// 裁定记录指针。
    pub reference: String,
}

/// 内核改进回路请求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct KernelImproveRequest {
    /// 格式版本。
    pub schema: String,
    /// 内核改进提案（target_kind 必须是 kernel）。
    pub proposal: ImprovementProposal,
    /// 当前仪器自述（七面摘要 + kernel_version/code_version）。
    pub instrument: InstrumentState,
    /// 逐阶段证据（调用方供给；核不发明证据）。
    #[serde(default)]
    pub evidence: Vec<StageEvidence>,
    /// 用户裁定（缺 = 尚未裁定）。
    #[serde(default)]
    pub ratification: Option<Ratification>,
    /// 出处。
    pub provenance: String,
}

/// 一个阶段的编排读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StageLine {
    /// 阶段名。
    pub stage: String,
    /// 处理者：真实 operation id，或 `user:` / `external:` 边界。
    pub handler: String,
    /// 执行者（atlas / user / external）。
    pub executor: String,
    /// 调用方声明的状态（缺证据 = missing）。
    pub declared_status: String,
    /// 生效状态（前序未满足 ⇒ blocked）。
    pub status: String,
    /// 证据指针。
    pub reference: String,
    /// 非 satisfied 时的具名原因；satisfied 时为空。
    pub reason: String,
}

/// `atlas.kernel_improvement_plan/1` 根对象：内嵌请求，使规则可独立复算。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct KernelImprovementPlan {
    /// 格式版本。
    pub schema: String,
    /// 内嵌请求（复算依据）。
    pub request: KernelImproveRequest,
    /// 八个阶段的编排读数（按回路顺序）。
    pub stages: Vec<StageLine>,
    /// 下一个未满足的阶段；全满足时为空串。
    pub next_stage: String,
    /// 是否全部阶段满足（仍不是执行）。
    pub complete: bool,
    /// 权威：恒 `proposal`。
    pub authority: String,
    /// 外部执行：executor 不是 atlas 的阶段名。
    pub action_boundary: Vec<String>,
    /// 出处。
    pub provenance: String,
}

/// 阶段的处理者与执行者（编排脊柱的固定声明）。
fn stage_handler(stage: &str) -> (&'static str, &'static str) {
    match stage {
        STAGE_PROPOSAL => ("external:kernel.improve", EXECUTOR_EXTERNAL),
        STAGE_DIVERGENCE => ("equivalence.divergence", EXECUTOR_ATLAS),
        STAGE_CALIBRATION => ("foundry.calibrate_judge", EXECUTOR_ATLAS),
        STAGE_GATE => ("recursion.gate_proposal", EXECUTOR_ATLAS),
        STAGE_RATIFICATION => ("user:adjudicate", EXECUTOR_USER),
        STAGE_CODE_VERSION => ("user:publish_code_version", EXECUTOR_USER),
        STAGE_INVALIDATION => ("recursion.invalidate_instrument", EXECUTOR_ATLAS),
        STAGE_REVALIDATION => ("selfmeasure.instrument", EXECUTOR_ATLAS),
        _ => ("unknown", EXECUTOR_ATLAS),
    }
}

/// 输入违例（生产者与规则共用，单一实现）。
fn improve_input_violations(request: &KernelImproveRequest) -> Vec<String> {
    let mut out = Vec::new();
    if request.schema != SCHEMA_KERNEL_IMPROVE_REQUEST {
        out.push(format!(
            "schema 必须是 `{SCHEMA_KERNEL_IMPROVE_REQUEST}`，得到 `{}`",
            request.schema
        ));
    }
    out.extend(improvement_proposal_violations(&request.proposal));
    out.extend(instrument_state_violations(&request.instrument));
    if request.provenance.trim().is_empty() {
        out.push("provenance 不能为空".into());
    }
    let mut seen: Vec<&str> = Vec::new();
    for evidence in &request.evidence {
        if !KERNEL_IMPROVEMENT_STAGES.contains(&evidence.stage.as_str()) {
            out.push(format!("未知阶段 `{}`", evidence.stage));
            continue;
        }
        if evidence.stage == STAGE_RATIFICATION || evidence.stage == STAGE_CODE_VERSION {
            out.push(format!(
                "阶段 `{}` 由 ratification 字段声明，不接受 evidence 条目（不许两个事实源）",
                evidence.stage
            ));
        }
        if !EVIDENCE_STATUSES.contains(&evidence.status.as_str()) {
            out.push(format!(
                "阶段 `{}` 的证据状态 `{}` 未知（只允许 satisfied/refuted/missing）",
                evidence.stage, evidence.status
            ));
        }
        if seen.contains(&evidence.stage.as_str()) {
            out.push(format!("阶段 `{}` 的证据重复", evidence.stage));
        }
        seen.push(evidence.stage.as_str());
    }
    out
}

/// 单阶段的声明状态与原因（不看前序，前序约束在 compute 里统一施加）。
fn declared_stage(request: &KernelImproveRequest, stage: &str) -> (String, String, String) {
    match stage {
        STAGE_PROPOSAL => {
            let violations = improvement_proposal_violations(&request.proposal);
            if !violations.is_empty() {
                return (
                    EVIDENCE_REFUTED.into(),
                    request.proposal.id.clone(),
                    violations.join("; "),
                );
            }
            if request.proposal.target_kind != TARGET_KERNEL {
                return (
                    EVIDENCE_REFUTED.into(),
                    request.proposal.id.clone(),
                    format!(
                        "target_kind 必须是 `{TARGET_KERNEL}`（内核自改进），得到 `{}`",
                        request.proposal.target_kind
                    ),
                );
            }
            (
                EVIDENCE_SATISFIED.into(),
                request.proposal.id.clone(),
                String::new(),
            )
        }
        STAGE_RATIFICATION => match &request.ratification {
            None => (
                EVIDENCE_MISSING.into(),
                String::new(),
                "缺用户裁定（动作半环未闭合）".into(),
            ),
            Some(ratification) => {
                if !ratification.approved {
                    return (
                        EVIDENCE_REFUTED.into(),
                        ratification.reference.clone(),
                        format!("用户 `{}` 否决了提案", ratification.adjudicator),
                    );
                }
                if ratification.adjudicator.trim().is_empty()
                    || ratification.reference.trim().is_empty()
                {
                    return (
                        EVIDENCE_MISSING.into(),
                        ratification.reference.clone(),
                        "裁定缺裁定者或记录指针，不算已批准".into(),
                    );
                }
                (
                    EVIDENCE_SATISFIED.into(),
                    ratification.reference.clone(),
                    String::new(),
                )
            }
        },
        STAGE_CODE_VERSION => match &request.ratification {
            None => (
                EVIDENCE_MISSING.into(),
                String::new(),
                "缺用户裁定，尚无新 code_version".into(),
            ),
            Some(ratification) => {
                if !ratification.approved {
                    return (
                        EVIDENCE_MISSING.into(),
                        ratification.reference.clone(),
                        "用户未批准，不发布新 code_version".into(),
                    );
                }
                if ratification.code_version.trim().is_empty() {
                    return (
                        EVIDENCE_MISSING.into(),
                        ratification.reference.clone(),
                        "裁定未给出新 code_version".into(),
                    );
                }
                if ratification.code_version == request.instrument.code_version {
                    return (
                        EVIDENCE_REFUTED.into(),
                        ratification.reference.clone(),
                        format!(
                            "code_version `{}` 与当前仪器自述相同，不是新版本",
                            ratification.code_version
                        ),
                    );
                }
                (
                    EVIDENCE_SATISFIED.into(),
                    ratification.reference.clone(),
                    String::new(),
                )
            }
        },
        _ => match request
            .evidence
            .iter()
            .find(|evidence| evidence.stage == stage)
        {
            None => (
                EVIDENCE_MISSING.into(),
                String::new(),
                format!("缺阶段 `{stage}` 的证据"),
            ),
            Some(evidence) => {
                if evidence.status == EVIDENCE_MISSING {
                    return (
                        EVIDENCE_MISSING.into(),
                        evidence.reference.clone(),
                        format!("阶段 `{stage}` 的证据声明为 missing"),
                    );
                }
                if evidence.reference.trim().is_empty() {
                    return (
                        EVIDENCE_MISSING.into(),
                        String::new(),
                        format!(
                            "阶段 `{stage}` 声明 {} 但没有证据指针，降级为 missing",
                            evidence.status
                        ),
                    );
                }
                (
                    evidence.status.clone(),
                    evidence.reference.clone(),
                    if evidence.status == EVIDENCE_REFUTED {
                        format!("阶段 `{stage}` 的证据反驳了提案")
                    } else {
                        String::new()
                    },
                )
            }
        },
    }
}

/// 复算结果（生产者与规则共用）。
struct Computed {
    stages: Vec<StageLine>,
    next_stage: String,
    complete: bool,
    action_boundary: Vec<String>,
}

/// 编排复算：逐阶段声明状态 + 前序约束（单一实现）。
fn compute(request: &KernelImproveRequest) -> Computed {
    let mut stages = Vec::new();
    let mut blocked_by = "";
    for stage in KERNEL_IMPROVEMENT_STAGES {
        let (handler, executor) = stage_handler(stage);
        let (declared_status, reference, reason) = declared_stage(request, stage);
        let (status, reason) = if !blocked_by.is_empty() {
            (
                STAGE_BLOCKED.to_string(),
                format!("前序阶段 `{blocked_by}` 未满足，不许跳步"),
            )
        } else if declared_status == EVIDENCE_SATISFIED {
            (EVIDENCE_SATISFIED.to_string(), String::new())
        } else {
            (declared_status.clone(), reason)
        };
        if status != EVIDENCE_SATISFIED && blocked_by.is_empty() {
            blocked_by = stage;
        }
        stages.push(StageLine {
            stage: stage.to_string(),
            handler: handler.to_string(),
            executor: executor.to_string(),
            declared_status,
            status,
            reference,
            reason,
        });
    }
    let next_stage = match stages.iter().find(|line| line.status != EVIDENCE_SATISFIED) {
        Some(line) => line.stage.clone(),
        None => String::new(),
    };
    let complete = next_stage.is_empty();
    let action_boundary = stages
        .iter()
        .filter(|line| line.executor != EXECUTOR_ATLAS)
        .map(|line| line.stage.clone())
        .collect();
    Computed {
        stages,
        next_stage,
        complete,
        action_boundary,
    }
}

/// 内核改进回路纯生产者：提案 + 仪器自述 + 证据 → 编排计划（authority 恒 proposal）。
pub fn improve_kernel(req: KernelImproveRequest) -> Result<KernelImprovementPlan, ImproveError> {
    let violations = improve_input_violations(&req);
    if !violations.is_empty() {
        return Err(ImproveError::Invalid(violations.join("; ")));
    }
    let computed = compute(&req);
    let provenance = req.provenance.clone();
    let report = KernelImprovementPlan {
        schema: SCHEMA_KERNEL_IMPROVEMENT_PLAN.into(),
        request: req,
        stages: computed.stages,
        next_stage: computed.next_stage,
        complete: computed.complete,
        authority: IMPROVEMENT_AUTHORITY.into(),
        action_boundary: computed.action_boundary,
        provenance,
    };
    let violations = kernel_improvement_plan_violations(&report);
    if violations.is_empty() {
        Ok(report)
    } else {
        Err(ImproveError::Invalid(violations.join("; ")))
    }
}

/// 回路计划违例核（规则 `recursion.kernel_improvement_plan_sound`）：
/// 阶段状态 / 下一步 / 完成 / 动作边界必须全部由内嵌请求复算。
pub fn kernel_improvement_plan_violations(r: &KernelImprovementPlan) -> Vec<String> {
    let mut out = Vec::new();
    if r.schema != SCHEMA_KERNEL_IMPROVEMENT_PLAN {
        out.push(format!(
            "schema 必须是 `{SCHEMA_KERNEL_IMPROVEMENT_PLAN}`，得到 `{}`",
            r.schema
        ));
    }
    out.extend(improve_input_violations(&r.request));
    if r.authority != IMPROVEMENT_AUTHORITY {
        out.push(format!(
            "authority 必须是 `{IMPROVEMENT_AUTHORITY}`（动作半环断开），得到 `{}`",
            r.authority
        ));
    }
    if r.provenance != r.request.provenance {
        out.push("provenance 必须等于内嵌请求的出处".into());
    }
    let computed = compute(&r.request);
    if r.stages != computed.stages {
        out.push(
            "stages 与逐阶段证据+前序约束复算不一致（声明状态/生效状态/原因/指针任一被改）".into(),
        );
    }
    if r.next_stage != computed.next_stage {
        out.push(format!(
            "next_stage `{}` 与复算 `{}` 不一致",
            r.next_stage, computed.next_stage
        ));
    }
    if r.complete != computed.complete {
        out.push(format!(
            "complete={} 与阶段复算 {} 不一致",
            r.complete, computed.complete
        ));
    }
    if r.action_boundary != computed.action_boundary {
        out.push(format!(
            "action_boundary {:?} 与执行者复算 {:?} 不一致",
            r.action_boundary, computed.action_boundary
        ));
    }
    out
}

#[cfg(test)]
mod tests;
