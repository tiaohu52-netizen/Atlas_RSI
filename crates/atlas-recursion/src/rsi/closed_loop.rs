//! 端到端闭环 RSI 编排：能力债务盘点 → 虚构模型自适应出题 → 预算窗筛选 →
//! 共进化与逆回归验证 → 公式发现与 C6 债务燃烧 → 配对观测反馈 → P0–P4 认识论分层与阶段证据。
//!
//! 本模块把 `debt`/`proposals`、`specimen_round`、`coevolution`、`discovery`/`jump` 与
//! `improve` 阶段的证据链条真正串成单一可重放闭环，彻底告别各子命令彼此孤立的状态。
//! 权威边界严格保持为 `proposal`（仅实验内冠军演化，不自改源码或外部模型权重）。

use std::collections::BTreeMap;
use std::sync::Arc;

use atlas_capability::{ArtifactRef, CapabilityClosureRequest};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::contract::{canonical, sha256_text};
use crate::improve::{
    StageEvidence, STAGE_CALIBRATION, STAGE_DIVERGENCE, STAGE_GATE, STAGE_PROPOSAL,
    STAGE_REVALIDATION,
};
use crate::proposal::{EVIDENCE_REFUTED, EVIDENCE_SATISFIED};
use crate::rsi::coevolution::{
    run_coevolution, CoevolutionReport, CoevolutionRequest, ProjectionConfig,
};
use crate::rsi::debt::{inventory_debts, seed_caller_roots, DebtLedger};
use crate::rsi::env::{RsiError, RsiSplitSizes};
use crate::rsi::events::{emit, RsiEvent, RsiEventKind, RsiObserver};
use crate::rsi::factor::{
    gather_factor_probes, select_research_round, FactorPoolSummary, FactorProbe, ResearchSelection,
};
use crate::rsi::jump::{run_jump, RsiJump, RsiJumpRequest};
use crate::rsi::policy::{POLICY_GREEDY, POLICY_RANDOM};
use crate::rsi::proposals::{run_proposals, RsiProposals, RsiProposalsRequest, PROPOSAL_AUTHORITY};
use crate::rsi::specimen_round::feedback::{
    observe as observe_round, Branch, LogMass, RoundFeedback, RoundObservation,
    SCHEMA_ROUND_OBSERVATION,
};
use crate::rsi::specimen_round::{
    propose as propose_round, Caliber, Candidate, Policy, RoundFrame, RoundRequest, SpecimenRound,
    Stage, Strategy, Window, SCHEMA_ROUND_REQUEST,
};
use crate::rsi::tasks::RsiInstrument;
use crate::rsi::virtual_model::{ChallengeProposal, VirtualModelSpec};

/// 闭环 RSI 请求契约 id。
pub const SCHEMA_RSI_CLOSED_LOOP_REQUEST: &str = "atlas.rsi_closed_loop_request/1";
/// 闭环 RSI 报告契约 id。
pub const SCHEMA_RSI_CLOSED_LOOP: &str = "atlas.rsi_closed_loop/1";

/// 一次多轮闭环 RSI 实验的完整请求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiClosedLoopRequest {
    /// 契约 id（必须为 `atlas.rsi_closed_loop_request/1`）。
    pub schema: String,
    /// 全局随机种子。
    pub seed: u64,
    /// 闭环迭代轮数（1..=16）。
    pub rounds: u32,
    /// 公式发现与跳跃难度（0..=16）。
    pub difficulty: u32,
    /// 数据划分规模（train / dev / sealed）。
    pub split: RsiSplitSizes,
    /// 每轮内嵌 RSI 进化轮数（1..=16）。
    pub rsi_rounds: u32,
    /// 每轮候选程序预算（1..=16）。
    pub candidates_per_round: u32,
    /// 活体 catalog 能力闭包请求（连接全目录债务台账与排序提案）。
    pub closure: CapabilityClosureRequest,
    /// 初始虚构模型声明。
    pub initial_model: VirtualModelSpec,
    /// 轨迹投影与 bigram SFT 配置。
    pub projection: ProjectionConfig,
    /// specimen_round 的口径与保留误差界。
    pub calibration_budget: Caliber,
    /// 可选挂载的外部实验室（符号/连续等价）类型化工件引用。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lab_artifacts: Vec<ArtifactRef>,
    /// 当注入了 `LabDispatcher` 时，是否每轮主动向实验室派单验证并收集 `ArtifactRef`。
    #[serde(default)]
    pub auto_dispatch_lab: bool,
}

/// 闭环向外部连续/标本实验室派发的单轮验证请求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LabDispatchRequest {
    /// 当前闭环轮次（1-based）。
    pub round: u32,
    /// 本轮派发确定性种子。
    pub seed: u64,
    /// 当前挑战 ID。
    pub challenge_id: String,
    /// 本轮主载体 ID。
    pub carrier_id: String,
    /// 本轮主载体种类（`declaration_edit` / `specimen_lab` 等）。
    pub carrier_kind: String,
    /// 当前轮次认识论层级（`P0`..`P4`）。
    pub epistemic_level: String,
    /// 本轮共进化未闭合缺口计数。
    pub open_atlas_gaps: usize,
    /// 本轮结束时的虚构模型声明。
    pub model: VirtualModelSpec,
}

/// 由入口层注入的实验室派单回调（经持久 Worker/Check 验证后返回合规 `ArtifactRef`）。
pub type LabDispatcher =
    Arc<dyn Fn(&LabDispatchRequest) -> Result<Vec<ArtifactRef>, String> + Send + Sync>;

impl RsiClosedLoopRequest {
    /// 构造标准的可复验闭环 RSI 请求。
    pub fn standard(seed: u64, rounds: u32, closure: CapabilityClosureRequest) -> Self {
        Self {
            schema: SCHEMA_RSI_CLOSED_LOOP_REQUEST.into(),
            seed,
            rounds: rounds.clamp(1, 16),
            difficulty: 2,
            split: RsiSplitSizes {
                train: 6,
                dev: 6,
                sealed: 6,
            },
            rsi_rounds: 2,
            candidates_per_round: 4,
            closure,
            initial_model: VirtualModelSpec::calibration_standard(seed),
            projection: ProjectionConfig {
                mcmc_steps: 64,
                sft_steps: 10,
                learning_rate: 0.2,
                smoothing: 0.1,
            },
            calibration_budget: Caliber {
                minimum_old_parent_mass: 0.5,
                retention_band_nats: 0.25,
                retention_cost: 1.0,
                counterexample_weight: 0.5,
                log_mass_error_nats: 0.01,
            },
            lab_artifacts: Vec::new(),
            auto_dispatch_lab: false,
        }
    }

    fn validate(&self) -> Result<(), RsiError> {
        if self.schema != SCHEMA_RSI_CLOSED_LOOP_REQUEST {
            return Err(RsiError::Invalid(format!(
                "schema 必须是 `{SCHEMA_RSI_CLOSED_LOOP_REQUEST}`"
            )));
        }
        if self.rounds == 0 || self.rounds > 16 {
            return Err(RsiError::Invalid("rounds 必须在 1..=16".into()));
        }
        if self.difficulty > 16 {
            return Err(RsiError::Invalid("difficulty 必须在 0..=16".into()));
        }
        if self.rsi_rounds == 0 || self.rsi_rounds > 16 {
            return Err(RsiError::Invalid("rsi_rounds 必须在 1..=16".into()));
        }
        if self.candidates_per_round == 0 || self.candidates_per_round > 16 {
            return Err(RsiError::Invalid(
                "candidates_per_round 必须在 1..=16".into(),
            ));
        }
        if self.split.train == 0 || self.split.dev == 0 || self.split.sealed == 0 {
            return Err(RsiError::Invalid("train / dev / sealed 均必须非零".into()));
        }
        Ok(())
    }
}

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

fn rate_to_log_mass(rate: f64) -> f64 {
    rate.clamp(1e-6, 1.0).ln()
}

/// 为当轮挑战选择 `specimen_round` 的布局键。
///
/// 布局必须落在当轮 `policy.layout_weights` 声明的键集合内（`specimen_round` 会拒绝
/// 未声明的布局）。因此优先使用被选载体自己的 `layout_key`；该键不在当轮策略里时，
/// 按 `BTreeMap` 序取策略的第一个键，保证出题动作仍处于已声明的能力面。
fn challenge_layout(selection: &ResearchSelection, policy: &Policy) -> Result<String, RsiError> {
    if !selection.carrier.layout_key.is_empty()
        && policy
            .layout_weights
            .contains_key(&selection.carrier.layout_key)
    {
        return Ok(selection.carrier.layout_key.clone());
    }
    policy
        .layout_weights
        .keys()
        .next()
        .cloned()
        .ok_or_else(|| RsiError::Invalid("当轮策略未声明任何布局键，挑战无处安放".into()))
}

fn classify_epistemic(coevolve: &CoevolutionReport, jump: &RsiJump) -> (String, String) {
    let accepted_atlas = coevolve.accepted_atlas_improvements > 0;
    let c6_ok = jump.c6.established;
    let perfect_sealed = coevolve
        .rounds
        .iter()
        .filter_map(|r| r.atlas.as_ref())
        .any(|a| a.accepted && a.final_sealed >= 0.999 && a.regression_retained);
    if perfect_sealed && c6_ok {
        (
            "P0".into(),
            "双门采纳改进、初始回归集零退化、sealed 全覆盖且 C6 债务燃烧成立（定理级闭式证据）"
                .into(),
        )
    } else if accepted_atlas || c6_ok {
        (
            "P1".into(),
            format!(
                "实证可复算界成立（accepted_atlas={}, c6_established={}, debt_burned={}）",
                coevolve.accepted_atlas_improvements, c6_ok, jump.debt_burned
            ),
        )
    } else if coevolve.accepted_challenges > 0 {
        (
            "P2".into(),
            "虚构模型挑战通过结构性门控，但 Atlas 尚待收敛出严格正增益（结构级提案）".into(),
        )
    } else if coevolve.rounds.iter().any(|round| round.atlas.is_some()) {
        (
            "P3".into(),
            "已获得浮点实测轨迹但未形成结构证书，仅用于提出下一项研究".into(),
        )
    } else {
        (
            "P4".into(),
            "本轮仅有统计或提议性证据，不可作定罪依据".into(),
        )
    }
}

/// 运行多轮闭环虚构模型-RSI 协同进化与校验。
pub fn run_closed_loop(request: &RsiClosedLoopRequest) -> Result<RsiClosedLoop, RsiError> {
    run_closed_loop_with_lab(request, &[], None)
}

/// 运行闭环并向只读观察器发布生命周期事件。
pub fn run_closed_loop_observed(
    request: &RsiClosedLoopRequest,
    observers: &[Arc<dyn RsiObserver>],
) -> Result<RsiClosedLoop, RsiError> {
    run_closed_loop_with_lab(request, observers, None)
}

/// 运行闭环、发布生命周期事件，并可选接入实验室派单回调收集 `ArtifactRef`。
pub fn run_closed_loop_with_lab(
    request: &RsiClosedLoopRequest,
    observers: &[Arc<dyn RsiObserver>],
    lab_dispatcher: Option<&LabDispatcher>,
) -> Result<RsiClosedLoop, RsiError> {
    request.validate()?;
    let request_digest = sha256_text(&canonical(request));
    let run_digest = format!("rsi:{request_digest}");
    emit(
        observers,
        RsiEvent::new(
            RsiEventKind::DebtsInventoried,
            &run_digest,
            None,
            &request.closure,
        ),
    );

    let mut working_closure = request.closure.clone();
    let caller_roots_seeded = seed_caller_roots(&mut working_closure);
    let initial_ledger = inventory_debts(&working_closure);
    let initial_proposals = run_proposals(&RsiProposalsRequest {
        closure: working_closure.clone(),
    });
    let initial_catalog_debt_tickets = initial_ledger.counts.total;
    let top_proposal = initial_proposals
        .proposals
        .first()
        .map(|p| format!("{}:{}", p.target_schema, p.remedy_action));

    let strategies = vec![
        Strategy {
            id: POLICY_GREEDY.into(),
            score: Some("predicted_gain".into()),
        },
        Strategy {
            id: POLICY_RANDOM.into(),
            score: Some("baseline_score".into()),
        },
    ];
    let mut current_policy = Policy {
        layout_weights: BTreeMap::from([
            ("semantic_median".into(), 1.0),
            ("spectral_structure".into(), 1.0),
            ("nonlinear_representation".into(), 1.0),
        ]),
        instrument_utility: BTreeMap::from([
            (POLICY_GREEDY.into(), 1.0),
            (POLICY_RANDOM.into(), 0.5),
        ]),
    };

    let mut current_model = request.initial_model.clone();
    let mut current_champion = RsiInstrument::starting();
    let mut checkpoint = "loop-r0".to_string();
    let mut prior_feedback: Option<RoundFeedback> = None;
    let mut current_closure = working_closure;
    let mut ledger: DebtLedger = initial_ledger.clone();
    let mut proposals: RsiProposals = initial_proposals.clone();
    let mut history: Vec<crate::rsi::factor::FactorAuditRecord> = Vec::new();

    let mut rounds_out = Vec::new();
    let mut total_accepted_challenges = 0usize;
    let mut total_accepted_atlas_improvements = 0usize;
    let mut total_debt_burned = 0usize;
    let mut open_atlas_gaps = 0usize;
    let mut collected_lab_artifacts = request.lab_artifacts.clone();

    for r in 1..=request.rounds {
        let round_seed = request.seed ^ ((r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let (probes, _signals) = gather_factor_probes(
            round_seed,
            &current_model,
            &ledger,
            &proposals,
            &current_policy,
            &history,
        )?;
        emit(
            observers,
            RsiEvent::new(RsiEventKind::FactorsGathered, &run_digest, Some(r), &probes),
        );
        let selection = select_research_round(
            &probes,
            &ledger,
            &proposals,
            &current_policy,
            &history,
            &current_model,
            r,
        )?;
        let layout = challenge_layout(&selection, &current_policy)?;
        let ResearchSelection {
            carrier: _carrier,
            challenge,
            context,
            summary,
        } = selection;
        emit(
            observers,
            RsiEvent::new(RsiEventKind::FactorsScored, &run_digest, Some(r), &summary),
        );
        emit(
            observers,
            RsiEvent::new(
                RsiEventKind::VirtualEditProposed,
                &run_digest,
                Some(r),
                &challenge,
            ),
        );

        let round_req = RoundRequest {
            schema: SCHEMA_ROUND_REQUEST.into(),
            frame: RoundFrame {
                study: format!("atlas-closed-loop-{}", request.seed),
                lineage: "main".into(),
                checkpoint: checkpoint.clone(),
                round: r as u64,
                stage: Stage::Development,
            },
            policy: current_policy.clone(),
            prior_feedback: prior_feedback.as_ref().map(|fb| fb.report_digest.clone()),
            strategies: strategies.clone(),
            challenge_score: Some("expected_gap".into()),
            calibration: Window {
                budget: 2,
                candidates: vec![
                    Candidate {
                        id: format!("probe-r{r}-greedy"),
                        layout: "semantic_median".into(),
                        scores: BTreeMap::from([
                            ("predicted_gain".into(), 0.9),
                            ("baseline_score".into(), 0.4),
                        ]),
                    },
                    Candidate {
                        id: format!("probe-r{r}-explore"),
                        layout: "spectral_structure".into(),
                        scores: BTreeMap::from([
                            ("predicted_gain".into(), 0.5),
                            ("baseline_score".into(), 0.8),
                        ]),
                    },
                ],
            },
            challenges: Window {
                budget: 1,
                candidates: vec![Candidate {
                    id: challenge.id.clone(),
                    layout,
                    scores: BTreeMap::from([("expected_gap".into(), 1.0)]),
                }],
            },
            caliber: request.calibration_budget.clone(),
            provenance: format!("closed_loop:round={r}"),
        };

        let specimen_proposal =
            propose_round(&round_req, prior_feedback.as_ref()).map_err(RsiError::Invalid)?;

        let coevolve_req = CoevolutionRequest {
            schema: crate::rsi::coevolution::SCHEMA_COEVOLUTION_REQUEST.into(),
            seed: round_seed,
            initial_model: current_model.clone(),
            challenges: vec![challenge.clone()],
            split: request.split,
            rsi_rounds: request.rsi_rounds,
            candidates_per_round: request.candidates_per_round,
            projection: request.projection.clone(),
        };
        let coevolution = run_coevolution(&coevolve_req)?;
        emit(
            observers,
            RsiEvent::new(
                RsiEventKind::CoevolutionCompleted,
                &run_digest,
                Some(r),
                &coevolution,
            ),
        );

        let jump_req = RsiJumpRequest {
            seed: round_seed ^ 0x4A55_4D50,
            difficulty: request.difficulty,
            split: RsiSplitSizes {
                train: request.split.train,
                dev: request.split.dev,
                sealed: request.split.sealed,
            },
            discovery_seed: request.seed ^ ((r as u64) * 131 + 17),
        };
        let jump = run_jump(&jump_req)?;
        emit(
            observers,
            RsiEvent::new(RsiEventKind::JumpEvaluated, &run_digest, Some(r), &jump),
        );

        let atlas_progress = coevolution
            .rounds
            .iter()
            .find_map(|item| item.atlas.as_ref());
        let parent_old_rate = atlas_progress.map_or(0.75, |a| a.regression_before);
        let parent_new_rate = atlas_progress.map_or(0.50, |a| a.starting_sealed);
        let after_old_rate = atlas_progress.map_or(parent_old_rate, |a| a.regression_after);
        let after_new_rate = atlas_progress.map_or(jump.sealed_after, |a| a.final_sealed);

        let greedy_probe = specimen_proposal.value.probes[POLICY_GREEDY].clone();
        let random_probe = specimen_proposal.value.probes[POLICY_RANDOM].clone();
        let next_ckpt = format!("loop-r{r}");
        let observation = RoundObservation {
            schema: SCHEMA_ROUND_OBSERVATION.into(),
            proposal: specimen_proposal.report_digest.clone(),
            parent_checkpoint: checkpoint.clone(),
            challenge: challenge.id.clone(),
            parent_log_mass: LogMass {
                old: rate_to_log_mass(parent_old_rate),
                new: rate_to_log_mass(parent_new_rate),
            },
            baseline: Some(Branch {
                probe: None,
                checkpoint: format!("{next_ckpt}-baseline"),
                log_mass: LogMass {
                    old: rate_to_log_mass(parent_old_rate),
                    new: rate_to_log_mass(parent_new_rate),
                },
            }),
            trials: BTreeMap::from([
                (
                    POLICY_GREEDY.into(),
                    Branch {
                        probe: greedy_probe,
                        checkpoint: next_ckpt.clone(),
                        log_mass: LogMass {
                            old: rate_to_log_mass(after_old_rate),
                            new: rate_to_log_mass(after_new_rate),
                        },
                    },
                ),
                (
                    POLICY_RANDOM.into(),
                    Branch {
                        probe: random_probe,
                        checkpoint: format!("{next_ckpt}-random"),
                        log_mass: LogMass {
                            old: rate_to_log_mass(parent_old_rate),
                            new: rate_to_log_mass(jump.sealed_before),
                        },
                    },
                ),
            ]),
            repair: Some(Branch {
                probe: Some(challenge.id.clone()),
                checkpoint: format!("{next_ckpt}-repair"),
                log_mass: LogMass {
                    old: rate_to_log_mass(after_old_rate.max(parent_old_rate)),
                    new: rate_to_log_mass(after_new_rate),
                },
            }),
            provenance: format!("closed_loop:round={r}:coevolution+jump"),
        };

        let specimen_feedback =
            observe_round(&specimen_proposal, &observation).map_err(RsiError::Invalid)?;
        emit(
            observers,
            RsiEvent::new(
                RsiEventKind::RoundFeedback,
                &run_digest,
                Some(r),
                &specimen_feedback,
            ),
        );

        if let Some(updated_policy) = specimen_feedback.value.next_policy.clone() {
            current_policy = updated_policy;
        }
        if let Some(updated_ckpt) = specimen_feedback.value.next_checkpoint.clone() {
            checkpoint = updated_ckpt;
        }

        total_accepted_challenges += coevolution.accepted_challenges;
        total_accepted_atlas_improvements += coevolution.accepted_atlas_improvements;
        total_debt_burned += jump.debt_burned;
        open_atlas_gaps += coevolution.open_atlas_gaps;
        current_model = coevolution.final_certificate.spec.clone();
        if let Some(progress) = atlas_progress {
            current_champion = progress.retained_champion.clone();
        }

        let (epistemic_level, epistemic_reason) = classify_epistemic(&coevolution, &jump);
        let mut stage_evidence = vec![
            StageEvidence {
                stage: STAGE_PROPOSAL.into(),
                status: EVIDENCE_SATISFIED.into(),
                reference: format!(
                    "specimen_round:{}:debts={}",
                    specimen_proposal.report_digest, initial_ledger.counts.open
                ),
            },
            StageEvidence {
                stage: STAGE_DIVERGENCE.into(),
                status: if coevolution.accepted_challenges > 0 {
                    EVIDENCE_SATISFIED.into()
                } else {
                    EVIDENCE_REFUTED.into()
                },
                reference: format!("coevolution:{}", coevolution.coevolution_digest),
            },
            StageEvidence {
                stage: STAGE_CALIBRATION.into(),
                status: EVIDENCE_SATISFIED.into(),
                reference: format!("specimen_feedback:{}", specimen_feedback.report_digest),
            },
            StageEvidence {
                stage: STAGE_GATE.into(),
                status: if matches!(epistemic_level.as_str(), "P0" | "P1") {
                    EVIDENCE_SATISFIED.into()
                } else {
                    EVIDENCE_REFUTED.into()
                },
                reference: format!("jump:{}:stratum={epistemic_level}", jump.jump_digest),
            },
            StageEvidence {
                stage: STAGE_REVALIDATION.into(),
                status: if atlas_progress.is_none_or(|a| a.regression_retained) {
                    EVIDENCE_SATISFIED.into()
                } else {
                    EVIDENCE_REFUTED.into()
                },
                reference: format!(
                    "virtual_model:{}",
                    coevolution.final_certificate.spec_digest
                ),
            },
        ];

        let mut dispatched_lab_artifacts = Vec::new();
        if let Some(dispatcher) = lab_dispatcher {
            let needs_lab = request.auto_dispatch_lab
                || matches!(epistemic_level.as_str(), "P2" | "P3" | "P4")
                || coevolution.open_atlas_gaps > 0
                || context.as_ref().is_some_and(|c| c.factor_id.contains("specimen"));
            if needs_lab {
                let dispatch_req = LabDispatchRequest {
                    round: r,
                    seed: round_seed,
                    challenge_id: challenge.id.clone(),
                    carrier_id: summary.selected_factor_id.clone(),
                    carrier_kind: summary.challenge_scope.clone(),
                    epistemic_level: epistemic_level.clone(),
                    open_atlas_gaps: coevolution.open_atlas_gaps,
                    model: current_model.clone(),
                };
                emit(
                    observers,
                    RsiEvent::new(
                        RsiEventKind::LabDispatchRequested,
                        &run_digest,
                        Some(r),
                        &dispatch_req,
                    ),
                );
                let produced = dispatcher(&dispatch_req).map_err(|err| {
                    RsiError::Invalid(format!("第 {r} 轮实验室派单失败：{err}"))
                })?;
                for artifact in &produced {
                    let errs = artifact.violations();
                    if !errs.is_empty() {
                        return Err(RsiError::Invalid(format!(
                            "第 {r} 轮实验室返回不合约 ArtifactRef：{}",
                            errs.join("；")
                        )));
                    }
                    if !collected_lab_artifacts
                        .iter()
                        .any(|seen| seen.digest == artifact.digest && seen.id == artifact.id)
                    {
                        collected_lab_artifacts.push(artifact.clone());
                    }
                }
                if !produced.is_empty() {
                    emit(
                        observers,
                        RsiEvent::new(
                            RsiEventKind::LabArtifactsObserved,
                            &run_digest,
                            Some(r),
                            &produced,
                        ),
                    );
                    stage_evidence.push(StageEvidence {
                        stage: "lab_dispatch".into(),
                        status: EVIDENCE_SATISFIED.into(),
                        reference: format!("lab_artifacts:{}", produced[0].digest),
                    });
                    dispatched_lab_artifacts = produced;
                }
            }
        }

        // 活体债务台账：把本轮实际执行并保留的上下文探针真实产出的契约 id
        // 并入 current_closure.available；只做去重与排序，不引入任何别的 id。
        // 没有上下文探针或没有产出时，本轮台账按原样保留（合并记为空）。
        let mut merged_schemas: Vec<String> = Vec::new();
        let mut next_ledger = ledger.clone();
        let mut next_proposals = proposals.clone();
        if let Some(context_probe) = &context {
            if !context_probe.produced_schemas.is_empty() {
                merged_schemas = context_probe.produced_schemas.clone();
                merged_schemas.sort();
                merged_schemas.dedup();
                current_closure
                    .available
                    .extend(merged_schemas.iter().cloned());
                current_closure.available.sort();
                current_closure.available.dedup();
                next_ledger = inventory_debts(&current_closure);
                next_proposals = run_proposals(&RsiProposalsRequest {
                    closure: current_closure.clone(),
                });
            }
        }
        let debts_open_after_merge = next_ledger.counts.open;

        // 记录自带 round 与 selected_as，直接作为下一轮的近因 / 盲点历史。
        history.extend(summary.audit_trail.iter().cloned());

        prior_feedback = Some(specimen_feedback.clone());
        rounds_out.push(ClosedLoopRound {
            round: r,
            debts_open: initial_ledger.counts.open,
            top_proposal: top_proposal.clone(),
            challenge,
            factor: summary,
            context_probe: context,
            merged_schemas,
            debts_open_after_merge,
            specimen_proposal,
            coevolution,
            jump,
            specimen_feedback,
            epistemic_level,
            epistemic_reason,
            dispatched_lab_artifacts,
            stage_evidence,
        });

        ledger = next_ledger;
        proposals = next_proposals;
    }

    let latest_epistemic_level = rounds_out
        .last()
        .map_or_else(|| "P4".into(), |r| r.epistemic_level.clone());
    let stage_evidence = rounds_out
        .last()
        .map_or_else(Vec::new, |r| r.stage_evidence.clone());

    let mut report = RsiClosedLoop {
        schema: SCHEMA_RSI_CLOSED_LOOP.into(),
        request: request.clone(),
        initial_catalog_debt_tickets,
        caller_roots_seeded,
        catalog_entry_ports: initial_ledger.entry_ports,
        catalog_debts_final: ledger.counts.open,
        rounds: rounds_out,
        total_accepted_challenges,
        total_accepted_atlas_improvements,
        total_debt_burned,
        open_atlas_gaps,
        latest_epistemic_level,
        stage_evidence,
        final_model: current_model,
        final_champion: current_champion,
        latest_round_feedback: prior_feedback,
        lab_artifacts: collected_lab_artifacts,
        authority: PROPOSAL_AUTHORITY.into(),
        loop_digest: String::new(),
    };
    report.loop_digest = sha256_text(&canonical(&report));
    emit(
        observers,
        RsiEvent::new(RsiEventKind::LoopCompleted, &run_digest, None, &report),
    );
    Ok(report)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ROLE_F3_CALIBRATION;
    use atlas_capability::{OperationPort, OperationSpec, SCHEMA_CLOSURE_REQUEST};

    fn sample_closure() -> CapabilityClosureRequest {
        CapabilityClosureRequest {
            schema: SCHEMA_CLOSURE_REQUEST.into(),
            available: vec!["atlas.input/1".into()],
            operations: vec![OperationSpec {
                id: "demo.derive".into(),
                component: "demo".into(),
                inputs: vec![OperationPort {
                    role: "source".into(),
                    schema: "atlas.missing/1".into(),
                    required: true,
                    value: None,
                }],
                constraints: vec![],
                output_schema: "atlas.derived/1".into(),
                read_only: true,
                deterministic: true,
            }],
            max_depth: 16,
            max_nodes: 256,
        }
    }

    #[test]
    fn closed_loop_emits_ordered_lifecycle_events() {
        let observer = Arc::new(crate::rsi::events::EventLogObserver::default());
        let observers: Vec<Arc<dyn RsiObserver>> = vec![observer.clone()];
        let request = RsiClosedLoopRequest::standard(7, 1, sample_closure());
        let report = run_closed_loop_observed(&request, &observers).expect("observed loop");
        let events = observer.events();
        assert_eq!(events.first().unwrap().kind, RsiEventKind::DebtsInventoried);
        assert_eq!(events.last().unwrap().kind, RsiEventKind::LoopCompleted);
        assert!(events.iter().any(|event| event.kind == RsiEventKind::FactorsGathered));
        assert!(events.iter().any(|event| event.kind == RsiEventKind::FactorsScored));
        assert!(events.iter().all(|event| event.authority == PROPOSAL_AUTHORITY));
        assert!(closed_loop_violations(&report).is_empty());
    }

    #[test]
    fn closed_loop_runs_multiple_rounds_and_passes_replay() {
        let req = RsiClosedLoopRequest::standard(7, 2, sample_closure());
        let report = run_closed_loop(&req).expect("closed loop succeeds");
        assert_eq!(report.rounds.len(), 2);
        assert!(report.total_accepted_challenges >= 1);
        assert!(report.total_debt_burned >= 1);
        assert!(closed_loop_violations(&report).is_empty());

        // Feedback policy must advance from round 1 to round 2
        assert!(report.rounds[1]
            .specimen_proposal
            .request
            .prior_feedback
            .is_some());
    }

    #[test]
    fn closed_loop_seeds_caller_roots_so_request_ports_are_not_debts() {
        let mut closure = sample_closure();
        closure.operations.push(OperationSpec {
            id: "demo.entry".into(),
            component: "demo".into(),
            inputs: vec![OperationPort {
                role: "request".into(),
                schema: "atlas.demo_request/1".into(),
                required: true,
                value: None,
            }],
            constraints: vec![],
            output_schema: "atlas.demo/1".into(),
            read_only: true,
            deterministic: true,
        });
        let req = RsiClosedLoopRequest::standard(7, 1, closure);
        let report = run_closed_loop(&req).expect("closed loop succeeds");
        assert!(report.catalog_entry_ports >= 1);
        assert!(report.caller_roots_seeded >= 1);
        // 内部缺口 atlas.missing/1 仍是工单；请求入口不是。
        assert_eq!(report.initial_catalog_debt_tickets, 1);
        assert!(closed_loop_violations(&report).is_empty());
    }

    #[test]
    fn closed_loop_participates_as_f3_calibration_standard() {
        let req = RsiClosedLoopRequest::standard(7, 1, sample_closure());
        assert_eq!(req.initial_model.role, ROLE_F3_CALIBRATION);
        assert!(!req.initial_model.placebo_axes.is_empty());
        let report = run_closed_loop(&req).expect("closed loop succeeds");
        assert_eq!(report.final_model.role, ROLE_F3_CALIBRATION);
        assert!(!report.final_model.placebo_axes.is_empty());
        assert!(closed_loop_violations(&report).is_empty());
    }

    #[test]
    fn closed_loop_replay_catches_tampering() {
        let req = RsiClosedLoopRequest::standard(11, 2, sample_closure());
        let mut report = run_closed_loop(&req).expect("closed loop succeeds");
        report.total_debt_burned += 99;
        let v = closed_loop_violations(&report);
        assert!(!v.is_empty());
    }

    #[test]
    fn closed_loop_factor_engine_drives_challenges_and_rotates_carriers() {
        let req = RsiClosedLoopRequest::standard(7, 4, sample_closure());
        let report = run_closed_loop(&req).expect("closed loop succeeds");
        assert_eq!(report.rounds.len(), 4);

        let mut carriers = Vec::new();
        for round in &report.rounds {
            assert!(round.challenge.id.starts_with("factor."));
            let factor_name = round
                .challenge
                .id
                .strip_prefix("factor.")
                .and_then(|rest| rest.strip_suffix(&format!(".round{}", round.round)))
                .expect("挑战 id 必须形如 factor.<factor_id>.round<r>");
            assert_eq!(factor_name, round.factor.selected_factor_id);
            carriers.push(round.factor.selected_factor_id.clone());
        }

        carriers.sort();
        carriers.dedup();
        assert!(carriers.len() >= 2, "四轮里至少应出现两种不同的载体因子");
        assert_ne!(
            report.rounds[0].factor.selected_factor_id, report.rounds[1].factor.selected_factor_id,
            "第二轮不得复用第一轮的近因载体"
        );
    }

    #[test]
    fn closed_loop_replay_catches_factor_audit_tampering() {
        let req = RsiClosedLoopRequest::standard(7, 2, sample_closure());
        let mut report = run_closed_loop(&req).expect("closed loop succeeds");
        report.rounds[0]
            .factor
            .audit_trail
            .first_mut()
            .expect("因子审计轨迹非空")
            .total_score += 1.0;
        let v = closed_loop_violations(&report);
        assert!(!v.is_empty());
    }

    #[test]
    fn closed_loop_dispatches_lab_artifacts_when_enabled() {
        let mut req = RsiClosedLoopRequest::standard(7, 1, sample_closure());
        req.auto_dispatch_lab = true;
        let observer = Arc::new(crate::rsi::events::EventLogObserver::default());
        let observers: Vec<Arc<dyn RsiObserver>> = vec![observer.clone()];
        let dispatcher: LabDispatcher = Arc::new(|dispatch| {
            assert_eq!(dispatch.round, 1);
            Ok(vec![ArtifactRef {
                schema: "atlas.continuous_equivalence_report/1".into(),
                kind: "continuous_equivalence_report".into(),
                level: "L2".into(),
                precision: Some("P1".into()),
                digest: format!("sha256:{}", "c".repeat(64)),
                id: format!("lab:r{}", dispatch.round),
            }])
        });
        let report = run_closed_loop_with_lab(&req, &observers, Some(&dispatcher))
            .expect("auto lab closed loop");
        assert_eq!(report.lab_artifacts.len(), 1);
        assert_eq!(report.rounds[0].dispatched_lab_artifacts.len(), 1);
        assert!(closed_loop_violations(&report).is_empty());
        let events = observer.events();
        assert!(events.iter().any(|e| e.kind == RsiEventKind::LabDispatchRequested));
        assert!(events.iter().any(|e| e.kind == RsiEventKind::LabArtifactsObserved));
    }
}
