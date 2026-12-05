use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::rsi::env::{RsiCapture, RsiError, RsiSplitSizes};
use crate::rsi::policy::{POLICY_GREEDY, POLICY_RANDOM};
use crate::rsi::tasks::RsiInstrument;

/// 请求契约 id。
pub const SCHEMA_RSI_REQUEST: &str = "atlas.rsi_request/1";

/// 一次 RSI 实验的完整请求；报告只靠它复算。
///
/// `capture` 是**一次取数据**的产物：题面与种植真值都在里面。此后没有
/// 第二次取数，也没有模型加载；`run_rsi` 只用这份捕获起环境。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiRequest {
    /// 一次捕获的题面与真值。
    pub capture: RsiCapture,
    /// 轮数。
    pub rounds: u32,
    /// 每轮候选预算。
    pub candidates_per_round: u32,
    /// 主链策略（`greedy` / `random`）。
    pub main_policy: String,
    /// 起始冠军：缺省是从一个程序都没有的起点开始；多阶段课程把上一阶段冠军带过来。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub starting: Option<RsiInstrument>,
}

impl RsiRequest {
    /// 取一次数据并固定回路参数。
    pub fn capture(seed: u64, difficulty: u32, split: RsiSplitSizes) -> Result<Self, RsiError> {
        Ok(Self {
            capture: RsiCapture::capture(seed, difficulty, split)?,
            rounds: 3,
            candidates_per_round: 6,
            main_policy: POLICY_GREEDY.into(),
            starting: None,
        })
    }

    /// 取一次数据并固定回路参数（合成 BF16 模型训练快照）。
    pub fn capture_sim(
        seed: u64,
        difficulty: u32,
        split: RsiSplitSizes,
    ) -> Result<Self, RsiError> {
        Ok(Self {
            capture: RsiCapture::capture_sim(seed, difficulty, split)?,
            rounds: 3,
            candidates_per_round: 6,
            main_policy: POLICY_GREEDY.into(),
            starting: None,
        })
    }

    /// 结构校验。
    pub fn validate(&self) -> Result<(), RsiError> {
        if self.rounds == 0 || self.rounds > 64 {
            return Err(RsiError::Invalid(format!(
                "轮数 {} 越界（允许 1..=64）",
                self.rounds
            )));
        }
        if self.candidates_per_round == 0 || self.candidates_per_round > 64 {
            return Err(RsiError::Invalid(format!(
                "候选预算 {} 越界（允许 1..=64）",
                self.candidates_per_round
            )));
        }
        if self.main_policy != POLICY_GREEDY && self.main_policy != POLICY_RANDOM {
            return Err(RsiError::Invalid(format!(
                "未知主链策略 `{}`（只允许 {POLICY_GREEDY} / {POLICY_RANDOM}）",
                self.main_policy
            )));
        }
        self.capture.validate()
    }
}
