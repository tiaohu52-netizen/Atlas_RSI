//! 比较同一个测量方案在不同任务难度上的表现。
//!
//! 下一阶段以已采用的方案为起点。`RsiTransfer` 记录它在本阶段尚未调整时的
//! 开发与封存成绩，并与新建的初始方案比较。报告还核对调整后是否保持迁移表现。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::contract::{canonical, sha256_text};
use crate::rsi::env::{RsiCapture, RsiError, RsiSplitSizes};
use crate::rsi::ledger::{rsi_report_violations, run_rsi, RsiReport, RsiRequest};
use crate::rsi::policy::{POLICY_GREEDY, POLICY_RANDOM};
use crate::rsi::tasks::{score_instrument, RsiInstrument};

/// 课程请求契约 id。
pub const SCHEMA_RSI_CURRICULUM_REQUEST: &str = "atlas.rsi_curriculum_request/1";
/// 课程报告契约 id。
pub const SCHEMA_RSI_CURRICULUM: &str = "atlas.rsi_curriculum/1";

/// 捕获来源：合成 BF16 模型训练快照。
pub const CAPTURE_SIM: &str = "sim";
/// 捕获来源：种植模型。
pub const CAPTURE_PLANTED: &str = "planted";
/// 捕获来源白名单。
pub const CAPTURE_KINDS: [&str; 2] = [CAPTURE_SIM, CAPTURE_PLANTED];

/// 一次课程实验的完整请求；课程报告只靠它复算。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiCurriculumRequest {
    /// 捕获种子（每个难度用同一颗种子，难度不同即捕获不同）。
    pub seed: u64,
    /// 难度阶梯，必须严格递增。
    pub difficulties: Vec<u32>,
    /// 每个难度上的三等分规模。
    pub split: RsiSplitSizes,
    /// 每个阶段跑几轮。
    pub rounds: u32,
    /// 每个阶段每轮候选预算。
    pub candidates_per_round: u32,
    /// 每个阶段的主链策略。
    pub main_policy: String,
    /// 捕获来源（`sim` / `planted`）。
    pub capture_kind: String,
}

impl RsiCurriculumRequest {
    /// 合成 BF16 模型上的默认课程：给定难度阶梯，回路参数固定。
    pub fn capture_sim(seed: u64, difficulties: Vec<u32>, split: RsiSplitSizes) -> Self {
        Self {
            seed,
            difficulties,
            split,
            rounds: 3,
            candidates_per_round: 6,
            main_policy: POLICY_GREEDY.into(),
            capture_kind: CAPTURE_SIM.into(),
        }
    }

    /// 结构校验：难度必须严格递增，回路参数与单阶段报告同一套边界。
    pub fn validate(&self) -> Result<(), RsiError> {
        if self.difficulties.is_empty() {
            return Err(RsiError::Invalid("课程至少要有一个难度阶段".into()));
        }
        if self.difficulties.len() > 16 {
            return Err(RsiError::Invalid(format!(
                "课程阶段数 {} 越界（允许 1..=16）",
                self.difficulties.len()
            )));
        }
        if let Some(bad) = self.difficulties.iter().find(|difficulty| **difficulty > 64) {
            return Err(RsiError::Invalid(format!(
                "难度 {bad} 越界（允许 0..=64）"
            )));
        }
        if !self
            .difficulties
            .windows(2)
            .all(|pair| pair[0] < pair[1])
        {
            return Err(RsiError::Invalid(format!(
                "难度阶梯必须严格递增，得到 {:?}",
                self.difficulties
            )));
        }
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
        if !CAPTURE_KINDS.contains(&self.capture_kind.as_str()) {
            return Err(RsiError::Invalid(format!(
                "未知捕获来源 `{}`（只允许 {}）",
                self.capture_kind,
                CAPTURE_KINDS.join(" / ")
            )));
        }
        Ok(())
    }
}

/// 跨阶段迁移读数：全部从「上一阶段冠军 + 本阶段捕获」重算。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiTransfer {
    /// 参照阶段：0 表示空仪器起点（没有任何程序）。
    pub from_stage: u32,
    /// 参照冠军在本阶段 dev 上的通过率。
    pub dev_before: f64,
    /// 本阶段冠军在本阶段 dev 上的通过率。
    pub dev_after: f64,
    /// 参照冠军在本阶段 sealed 上的通过率。
    pub sealed_before: f64,
    /// 本阶段冠军在本阶段 sealed 上的通过率。
    pub sealed_after: f64,
    /// 空仪器在本阶段 sealed 上的通过率（冷启动基线）。
    pub sealed_floor: f64,
    /// 零样本迁移增益 = `sealed_before - sealed_floor`。
    pub transfer_gain: f64,
    /// 人话见证：由上述读数派生。
    pub witness: String,
}

/// 课程的一个阶段：一个难度上的完整 RSI 报告 + 迁移读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiCurriculumStage {
    /// 阶段序号（从 1 连续）。
    pub stage: u32,
    /// 本阶段难度。
    pub difficulty: u32,
    /// 本阶段的完整 RSI 报告。
    pub report: RsiReport,
    /// 上一阶段冠军到本阶段的迁移读数。
    pub transfer: RsiTransfer,
}

/// 一份可复算的课程报告。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiCurriculum {
    /// 契约 id。
    pub schema: String,
    /// 内嵌请求。
    pub request: RsiCurriculumRequest,
    /// 逐阶段报告与迁移读数。
    pub stages: Vec<RsiCurriculumStage>,
    /// 难度是否严格递增（由请求重算）。
    pub monotone_difficulty: bool,
    /// 各后续阶段的迁移增益为正，且最后选用的方案未低于迁移起点。
    pub transfer_established: bool,
    /// 课程级见证。
    pub witness: String,
    /// 课程摘要。
    pub curriculum_digest: String,
}

/// 跑完整课程：逐难度捕获、跑 RSI、把上一阶段冠军带进下一阶段。
pub fn run_curriculum(request: &RsiCurriculumRequest) -> Result<RsiCurriculum, RsiError> {
    request.validate()?;
    let mut stages: Vec<RsiCurriculumStage> = Vec::new();
    let mut carried = RsiInstrument::starting();
    for (index, difficulty) in request.difficulties.iter().copied().enumerate() {
        let stage = index as u32 + 1;
        let captured = match request.capture_kind.as_str() {
            CAPTURE_SIM => RsiCapture::capture_sim(request.seed, difficulty, request.split)?,
            CAPTURE_PLANTED => RsiCapture::capture(request.seed, difficulty, request.split)?,
            other => {
                return Err(RsiError::Invalid(format!(
                    "未知捕获来源 `{other}`（只允许 {}）",
                    CAPTURE_KINDS.join(" / ")
                )))
            }
        };
        let rsi_request = RsiRequest {
            capture: captured.clone(),
            rounds: request.rounds,
            candidates_per_round: request.candidates_per_round,
            main_policy: request.main_policy.clone(),
            starting: if index == 0 {
                None
            } else {
                Some(carried.clone())
            },
        };
        let report = run_rsi(&rsi_request)?;
        let champion = report.main.champion.clone();
        let dev_before = score_instrument(&carried, &captured.dev.tasks).pass_rate;
        let dev_after = score_instrument(&champion, &captured.dev.tasks).pass_rate;
        let sealed_before = score_instrument(&carried, &captured.sealed.tasks).pass_rate;
        let sealed_after = score_instrument(&champion, &captured.sealed.tasks).pass_rate;
        let sealed_floor =
            score_instrument(&RsiInstrument::starting(), &captured.sealed.tasks).pass_rate;
        let transfer_gain = sealed_before - sealed_floor;
        let from_stage = if index == 0 { 0 } else { stage - 1 };
        let witness = format!(
            "阶段 {stage}（难度 {difficulty}）：阶段 {from_stage} 冠军在本阶段 dev {dev_before:.4} → {dev_after:.4}；sealed 冷启动 {sealed_floor:.4}、参照 {sealed_before:.4}、本阶段 {sealed_after:.4}；零样本迁移增益 {transfer_gain:.4}"
        );
        stages.push(RsiCurriculumStage {
            stage,
            difficulty,
            transfer: RsiTransfer {
                from_stage,
                dev_before,
                dev_after,
                sealed_before,
                sealed_after,
                sealed_floor,
                transfer_gain,
                witness,
            },
            report,
        });
        carried = champion;
    }
    let monotone_difficulty = request
        .difficulties
        .windows(2)
        .all(|pair| pair[0] < pair[1]);
    let transfer_established = stages.len() >= 2
        && stages.iter().skip(1).all(|stage| {
            stage.transfer.transfer_gain > 0.0
                && stage.transfer.sealed_after + 1e-12 >= stage.transfer.sealed_before
        });
    let witness = format!(
        "{} 个难度阶段，难度 {:?}；单调递增={monotone_difficulty}；跨阶段迁移成立={transfer_established}；末端 sealed {:.4}",
        stages.len(),
        request.difficulties,
        // 显式结构默认（discipline 裁定）：尚无阶段 ⇒ 尚无 sealed_best，记 0.0 并由
        // transfer_established=false 声明未确立。
        match stages.last() {
            Some(stage) => stage.report.main.sealed_best,
            None => 0.0,
        },
    );
    let mut curriculum = RsiCurriculum {
        schema: SCHEMA_RSI_CURRICULUM.into(),
        request: request.clone(),
        stages,
        monotone_difficulty,
        transfer_established,
        witness,
        curriculum_digest: String::new(),
    };
    curriculum.curriculum_digest = sha256_text(&canonical(&curriculum));
    Ok(curriculum)
}

/// 复算课程并逐字段比对；返回所有违规项。
pub fn curriculum_violations(curriculum: &RsiCurriculum) -> Vec<String> {
    let mut violations = Vec::new();
    if curriculum.schema != SCHEMA_RSI_CURRICULUM {
        violations.push(format!(
            "契约 id 不是 {SCHEMA_RSI_CURRICULUM}：{}",
            curriculum.schema
        ));
    }
    if let Err(error) = curriculum.request.validate() {
        violations.push(format!("内嵌请求无效：{}", error.reason()));
    }
    if curriculum.stages.len() != curriculum.request.difficulties.len() {
        violations.push(format!(
            "阶段数 {} 与难度阶梯长度 {} 不一致",
            curriculum.stages.len(),
            curriculum.request.difficulties.len()
        ));
    }
    for (index, stage) in curriculum.stages.iter().enumerate() {
        let label = format!("阶段 {}", stage.stage);
        if stage.stage != index as u32 + 1 {
            violations.push(format!("{label}：阶段序号必须是 {}", index + 1));
        }
        if curriculum.request.difficulties.get(index) != Some(&stage.difficulty) {
            violations.push(format!(
                "{label}：难度 {} 与请求阶梯不一致",
                stage.difficulty
            ));
        }
        violations.extend(
            rsi_report_violations(&stage.report)
                .into_iter()
                .map(|violation| format!("{label}：报告：{violation}")),
        );
        violations.extend(
            transfer_violations(stage)
                .into_iter()
                .map(|violation| format!("{label}：迁移：{violation}")),
        );
    }
    let recomputed = match run_curriculum(&curriculum.request) {
        Ok(recomputed) => recomputed,
        Err(error) => {
            violations.push(format!("重算失败：{}", error.reason()));
            return violations;
        }
    };
    if curriculum.request != recomputed.request {
        violations.push("内嵌请求与复算请求不一致".into());
    }
    if curriculum.stages != recomputed.stages {
        violations.push("阶段账本与复算结果不一致".into());
    }
    if curriculum.monotone_difficulty != recomputed.monotone_difficulty {
        violations.push("单调难度读数与复算结果不一致".into());
    }
    if curriculum.transfer_established != recomputed.transfer_established {
        violations.push("迁移成立读数与复算结果不一致".into());
    }
    if curriculum.witness != recomputed.witness {
        violations.push("课程见证不是复算文本".into());
    }
    let mut claimed = curriculum.clone();
    let digest = std::mem::take(&mut claimed.curriculum_digest);
    if sha256_text(&canonical(&claimed)) != digest {
        violations.push("课程摘要与内容不一致".into());
    }
    violations
}

/// 校验一个阶段的迁移读数：每一项都必须能从「起点 + 捕获 + 本阶段冠军」重算。
fn transfer_violations(stage: &RsiCurriculumStage) -> Vec<String> {
    let capture = &stage.report.request.capture;
    let carried = stage
        .report
        .request
        .starting
        .clone()
        .unwrap_or_else(RsiInstrument::starting);
    let champion = &stage.report.main.champion;
    let from_stage = if stage.stage == 1 { 0 } else { stage.stage - 1 };
    let dev_before = score_instrument(&carried, &capture.dev.tasks).pass_rate;
    let dev_after = score_instrument(champion, &capture.dev.tasks).pass_rate;
    let sealed_before = score_instrument(&carried, &capture.sealed.tasks).pass_rate;
    let sealed_after = score_instrument(champion, &capture.sealed.tasks).pass_rate;
    let sealed_floor =
        score_instrument(&RsiInstrument::starting(), &capture.sealed.tasks).pass_rate;
    let transfer_gain = sealed_before - sealed_floor;
    let witness = format!(
        "阶段 {}（难度 {}）：阶段 {from_stage} 冠军在本阶段 dev {dev_before:.4} → {dev_after:.4}；sealed 冷启动 {sealed_floor:.4}、参照 {sealed_before:.4}、本阶段 {sealed_after:.4}；零样本迁移增益 {transfer_gain:.4}",
        stage.stage, stage.difficulty,
    );
    let mut out = Vec::new();
    if stage.transfer.from_stage != from_stage {
        out.push(format!(
            "from_stage 声明 {} 与阶段位置 {from_stage} 不一致",
            stage.transfer.from_stage
        ));
    }
    for (label, claimed, truth) in [
        ("dev_before", stage.transfer.dev_before, dev_before),
        ("dev_after", stage.transfer.dev_after, dev_after),
        ("sealed_before", stage.transfer.sealed_before, sealed_before),
        ("sealed_after", stage.transfer.sealed_after, sealed_after),
        ("sealed_floor", stage.transfer.sealed_floor, sealed_floor),
        ("transfer_gain", stage.transfer.transfer_gain, transfer_gain),
    ] {
        if (claimed - truth).abs() > 1e-12 {
            out.push(format!("{label} 声明 {claimed} 与重算 {truth} 不一致"));
        }
    }
    if stage.transfer.sealed_after + 1e-12 < stage.transfer.sealed_before {
        out.push("本阶段棘轮低于带过来的冠军".into());
    }
    if stage.transfer.witness != witness {
        out.push("迁移见证不是重算文本".into());
    }
    out
}
