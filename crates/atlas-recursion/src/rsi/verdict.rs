//! 记录候选改动在开发集与封存集上的比较。
//!
//! 开发集按 `dev_accepts` 核对命中数及 Wilson 下界。封存集要求命中数严格增加。
//! 两份读数一起构成该轮的 `ImprovementVerdict`。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::proposal::{
    gate_proposal, GateEvidence, GateProposalRequest, ImprovementProposal, ImprovementVerdict,
    EVIDENCE_REFUTED, EVIDENCE_SATISFIED, IMPROVEMENT_AUTHORITY, SCHEMA_IMPROVEMENT_PROPOSAL,
    TARGET_KERNEL,
};
use crate::rsi::env::{dev_accepts, RsiEdit, RsiError};
use crate::rsi::tasks::RsiScore;

/// 证据需求：改动在开发集上真的变强（含噪声门槛）。
pub const EVIDENCE_DEV_GATE: &str = "dev_gate";
/// 证据需求：改动在封存集上真的变强（封存集比较）。
pub const EVIDENCE_SEALED_RATCHET: &str = "sealed_ratchet";

/// 一轮的完整提案记录：提案、逐条证据与证据裁定。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiRoundVerdict {
    /// 本轮提案（改动对象 = 轮首冠军仪器）。
    pub proposal: ImprovementProposal,
    /// 逐条证据（dev 闸 / 封存集比较）。
    pub evidence: Vec<GateEvidence>,
    /// 由证据三态算出的裁定。
    pub verdict: ImprovementVerdict,
}

fn status(established: bool) -> &'static str {
    if established {
        EVIDENCE_SATISFIED
    } else {
        EVIDENCE_REFUTED
    }
}

/// 为一轮胜出的改动构建提案与证据裁定。
///
/// `dev_after` 是候选在开发集上的读数，`sealed_measured` 是候选在封存集上的读数；
/// 两个读数都在本轮内已经取到，不存在缺证据的第三态。
pub fn build_round_verdict(
    round: u64,
    edit: &RsiEdit,
    champion_before_digest: &str,
    dev_before: &RsiScore,
    dev_after: &RsiScore,
    sealed_before: &RsiScore,
    sealed_measured: &RsiScore,
) -> Result<RsiRoundVerdict, RsiError> {
    let dev_ok = dev_accepts(dev_before, dev_after);
    let sealed_ok = sealed_measured.correct > sealed_before.correct;
    let evidence = vec![
        GateEvidence {
            requirement: EVIDENCE_DEV_GATE.into(),
            status: status(dev_ok).into(),
            reference: format!(
                "dev:{} correct={}/{}",
                dev_after.digest, dev_after.correct, dev_after.total
            ),
        },
        GateEvidence {
            requirement: EVIDENCE_SEALED_RATCHET.into(),
            status: status(sealed_ok).into(),
            reference: format!(
                "sealed:{} correct={}/{}",
                sealed_measured.digest, sealed_measured.correct, sealed_measured.total
            ),
        },
    ];
    let provenance = format!("rsi.round.{round}");
    let proposal = ImprovementProposal {
        schema: SCHEMA_IMPROVEMENT_PROPOSAL.into(),
        id: format!("rsi.round.{round}"),
        target: champion_before_digest.into(),
        target_kind: TARGET_KERNEL.into(),
        claimed_effect: format!(
            "启用改动 `{}` 后 dev 与 sealed 的通过率同时上升",
            edit.key()
        ),
        equivalence_risk: "冠军仪器换代后，依赖仪器面的读数与缓存必须重验".into(),
        evidence_requirements: vec![EVIDENCE_DEV_GATE.into(), EVIDENCE_SEALED_RATCHET.into()],
        authority: IMPROVEMENT_AUTHORITY.into(),
        provenance: provenance.clone(),
    };
    let verdict = gate_proposal(GateProposalRequest {
        proposal: proposal.clone(),
        evidence: evidence.clone(),
        judge_false_accept: None,
        provenance: format!("{provenance}.evidence"),
    })
    .map_err(|error| {
        RsiError::Invalid(format!("第 {round} 轮证据裁定构建失败：{}", error.reason()))
    })?;
    Ok(RsiRoundVerdict {
        proposal,
        evidence,
        verdict,
    })
}
