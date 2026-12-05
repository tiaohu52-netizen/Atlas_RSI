use std::sync::Arc;

use atlas_capability::{ArtifactRef, CapabilityClosureRequest};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::rsi::coevolution::ProjectionConfig;
use crate::rsi::env::{RsiError, RsiSplitSizes};
use crate::rsi::specimen_round::Caliber;
use crate::rsi::virtual_model::VirtualModelSpec;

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

    pub(super) fn validate(&self) -> Result<(), RsiError> {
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
