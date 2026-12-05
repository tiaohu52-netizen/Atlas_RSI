use std::collections::BTreeMap;

use atlas_capability::ArtifactRef;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::contract::{canonical, sha256_text};
use crate::improve::StageEvidence;
use crate::rsi::coevolution::{coevolution_capture_placebo_violations, CoevolutionReport};
use crate::rsi::factor::{FactorPoolSummary, FactorProbe};
use crate::rsi::jump::RsiJump;
use crate::rsi::proposals::PROPOSAL_AUTHORITY;
use crate::rsi::specimen_round::feedback::RoundFeedback;
use crate::rsi::specimen_round::SpecimenRound;
use crate::rsi::tasks::RsiInstrument;
use crate::rsi::virtual_model::{ChallengeProposal, VirtualModelSpec};

use super::orchestrator::run_closed_loop;
use super::request::{RsiClosedLoopRequest, SCHEMA_RSI_CLOSED_LOOP};

/// 闭环 RSI 单轮完整回执：连接债务、虚构模型挑战、预算筛选、共进化、跳跃与反馈。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ClosedLoopRound {
    /// 轮次编号（从 1 开始）。
    pub round: u32,
    /// 本轮活体 catalog 开放债务工单数。
    pub debts_open: usize,
    /// 排序首条提案描述（`<target_schema>:<remedy_action>`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_proposal: Option<String>,
    /// 由当轮因子引擎从被选载体实测读数派生的挑战提案。
    pub challenge: ChallengeProposal,
    /// 当轮因子选择摘要（含审计轨迹与多因子信号）。
    #[serde(default = "empty_factor_summary")]
    pub factor: FactorPoolSummary,
    /// 当轮执行的上下文研究动作（含实测 outcomes）；无上下文探针时为 `None`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_probe: Option<FactorProbe>,
    /// 本轮并入活体 `available` 的契约 id（排序去重；未合并时为空）。
    #[serde(default)]
    pub merged_schemas: Vec<String>,
    /// 本轮合并后活体债务台账的 open 债务数。
    #[serde(default)]
    pub debts_open_after_merge: usize,
    /// 事前预算筛选提案（`specimen_round/1`）。
    pub specimen_proposal: SpecimenRound,
    /// 双向共进化与 MH/SFT 投影实证报告（`coevolution_report/1`）。
    pub coevolution: CoevolutionReport,
    /// 扩展公式库发现与 C6 任务面债务燃烧（`atlas.rsi_jump/1`）。
    pub jump: RsiJump,
    /// 配对观测回馈并更新下一轮策略权重（`specimen_round_feedback/1`）。
    pub specimen_feedback: RoundFeedback,
    /// 认识论精度分层 P0–P4；P3/P4 仅用于提议或验证，不能独立定罪。
    pub epistemic_level: String,
    /// 认识论判定依据。
    pub epistemic_reason: String,
    /// 本轮主动派单到实验室并回收的合规工件引用。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dispatched_lab_artifacts: Vec<ArtifactRef>,
    /// 本轮自检产出的可绑定阶段证据（供 `improve_kernel` 消费）。
    pub stage_evidence: Vec<StageEvidence>,
}

/// 旧报告缺少 `factor` 字段时的中性缺省摘要：不声称任何选择或实测读数。
fn empty_factor_summary() -> FactorPoolSummary {
    FactorPoolSummary {
        probes_considered: 0,
        selected_factor_id: String::new(),
        context_factor_id: None,
        selection_rule: "旧报告缺省：没有因子选择摘要".into(),
        information_gain: 0.0,
        debt_leverage: 0.0,
        proxy_harm_penalty: 0.0,
        calibration_contribution: 0.0,
        blind_spot_evidence: "none".into(),
        challenge_scope: "declaration_edit".into(),
        challenge_evidence: "旧报告缺省：没有挑战证据".into(),
        probes_steered: 0,
        multi_factor_signals: BTreeMap::new(),
        audit_trail: Vec::new(),
    }
}

/// 端到端闭环 RSI 报告。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiClosedLoop {
    /// 契约 id（`atlas.rsi_closed_loop/1`）。
    pub schema: String,
    /// 内嵌完整请求（纯重放依据）。
    pub request: RsiClosedLoopRequest,
    /// 初始活体 catalog 债务工单总数（调用入口注入 available 后的真余债）。
    pub initial_catalog_debt_tickets: usize,
    /// 识别并注入 available 的调用入口数。
    #[serde(default)]
    pub caller_roots_seeded: usize,
    /// 识别出的调用入口总数。
    #[serde(default)]
    pub catalog_entry_ports: usize,
    /// 结束时仍开放的目录债务工单数。
    #[serde(default)]
    pub catalog_debts_final: usize,
    /// 各轮闭环回执。
    pub rounds: Vec<ClosedLoopRound>,
    /// 跨轮累计通过双盲门控的有效虚构模型挑战数。
    pub total_accepted_challenges: usize,
    /// 跨轮累计被双门采纳的 Atlas 改进数。
    pub total_accepted_atlas_improvements: usize,
    /// 跨轮累计在 held-out 任务面燃烧的 C6 债务数。
    pub total_debt_burned: usize,
    /// 结束时仍开放的虚构模型缺口数。
    pub open_atlas_gaps: usize,
    /// 末轮认识论精度分层。
    pub latest_epistemic_level: String,
    /// 汇聚后的最新可绑定阶段证据。
    pub stage_evidence: Vec<StageEvidence>,
    /// 演化后的虚构模型最终声明。
    pub final_model: VirtualModelSpec,
    /// 最终保留的 Atlas 冠军仪器。
    pub final_champion: RsiInstrument,
    /// 末轮配对反馈（可直接续跑下一轮）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latest_round_feedback: Option<RoundFeedback>,
    /// 本次闭环挂载的外部实验室工件引用。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lab_artifacts: Vec<ArtifactRef>,
    /// 动作权威边界：恒 `proposal`。
    pub authority: String,
    /// 全报告规范摘要（篡改任意字段均会与重算失配）。
    pub loop_digest: String,
}

impl RsiClosedLoop {
    /// 收集闭环各轮 `jump.discovery` 中通过 sealed 验证且去重后的新公式。
    pub fn discovered_formulas(&self) -> Vec<crate::rsi::discovery::DiscoveredFormula> {
        let mut seen = std::collections::BTreeSet::new();
        let mut out = Vec::new();
        for round in &self.rounds {
            for f in &round.jump.discovery.discovered {
                if seen.insert(f.name.clone()) {
                    out.push(f.clone());
                }
            }
        }
        out
    }
}

/// 纯重放自检：从内嵌请求完整重算闭环报告并逐字段比对。
pub fn closed_loop_violations(report: &RsiClosedLoop) -> Vec<String> {
    let mut out = Vec::new();
    if report.schema != SCHEMA_RSI_CLOSED_LOOP {
        out.push(format!("schema 不是 `{SCHEMA_RSI_CLOSED_LOOP}`"));
    }
    if report.authority != PROPOSAL_AUTHORITY {
        out.push(format!("authority 必须为 `{PROPOSAL_AUTHORITY}`"));
    }
    for (index, artifact) in report.lab_artifacts.iter().enumerate() {
        for err in artifact.violations() {
            out.push(format!("lab_artifacts[{index}] 不合约：{err}"));
        }
    }
    for round in &report.rounds {
        // 闭环消费的捕获必须真的携带声明的安慰剂轴（否则闭环研究的对象里没有死通路）。
        out.extend(coevolution_capture_placebo_violations(&round.coevolution.request));
        for (index, artifact) in round.dispatched_lab_artifacts.iter().enumerate() {
            for err in artifact.violations() {
                out.push(format!(
                    "rounds[{}].dispatched_lab_artifacts[{index}] 不合约：{err}",
                    round.round
                ));
            }
        }
    }
    match run_closed_loop(&report.request) {
        Ok(expected) => {
            let mut actual = report.clone();
            let digest = std::mem::take(&mut actual.loop_digest);
            let mut expected_clean = expected;
            std::mem::take(&mut expected_clean.loop_digest);
            if report.request.auto_dispatch_lab {
                for seed_ref in &expected_clean.lab_artifacts {
                    if !actual.lab_artifacts.contains(seed_ref) {
                        out.push(format!("缺少请求自带的 lab_artifact `{}`", seed_ref.id));
                    }
                }
                expected_clean.lab_artifacts = actual.lab_artifacts.clone();
                for (exp_round, act_round) in expected_clean.rounds.iter_mut().zip(&actual.rounds) {
                    exp_round.dispatched_lab_artifacts = act_round.dispatched_lab_artifacts.clone();
                    if let Some(lab_stage) = act_round
                        .stage_evidence
                        .iter()
                        .find(|item| item.stage == "lab_dispatch")
                    {
                        exp_round.stage_evidence.push(lab_stage.clone());
                    }
                }
                expected_clean.stage_evidence = expected_clean
                    .rounds
                    .last()
                    .map_or_else(Vec::new, |r| r.stage_evidence.clone());
            }
            if actual != expected_clean {
                out.push("闭环 RSI 报告字段与从内嵌请求重算不一致".into());
            }
            if sha256_text(&canonical(&actual)) != digest {
                out.push("loop_digest 与闭环 RSI 报告内容不一致".into());
            }
        }
        Err(error) => out.push(format!("闭环 RSI 重算失败：{}", error.reason())),
    }
    out
}
