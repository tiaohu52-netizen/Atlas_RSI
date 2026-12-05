//! RSI 回路的端到端测试。
//!
//! 测试只断言协议性质（真值回收、隔离、棘轮、复算），不硬编码具体公式名：
//! 公式库扩充后候选空间会变大，但回路语义不变。
//!
//! 按被测职责拆成若干子模块：共享夹具在根部，捕获与候选空间在 capture_and_programs，
//! dev / sealed 闸门在 dev_and_sealed_gates，报告复算在 report_replay，
//! 冠军换代与棘轮在 champion_and_ratchet，谱任务在 spectral_tasks，
//! 判定面校准在 judge，合成模型训练在 sim_training，
//! 环境与元效用在 env_and_meta，难度课程在 curriculum。

use std::collections::BTreeMap;

use crate::proposal::{
    EVIDENCE_REFUTED, EVIDENCE_SATISFIED, VERDICT_ACCEPTED_FOR_REVIEW, VERDICT_REJECTED,
};

use crate::rsi::curriculum::{
    curriculum_violations, run_curriculum, RsiCurriculumRequest, CAPTURE_SIM, SCHEMA_RSI_CURRICULUM,
};

use crate::rsi::env::{
    dev_accepts, RsiCapture, RsiEdit, RsiEnv, RsiSplitSizes, EDIT_ENABLE_PROGRAM,
};

use crate::rsi::judge::{
    calibrate_judge, judge_calibration_violations, judge_gain_violations, JUDGE_VERSION,
};

use crate::rsi::ledger::{
    meta_utility_violations, rsi_chain_violations, rsi_report_violations, run_rsi, RsiRequest,
    SCHEMA_RSI_META_UTILITY,
};

use crate::rsi::lineage::{ARTIFACT_DEV_READING, ARTIFACT_PROGRAM_CATALOG};

use crate::rsi::policy::POLICY_GREEDY;

use crate::rsi::sim::{
    bf16_quantize, bf16_round, reference_truth, sim_family, synthetic_label, DequantizedParams,
    SimConfig, SimModel, SimSample,
};

use crate::rsi::tasks::{
    atlas_programs, score_instrument, RsiInstrument, RsiProgram, RsiScore, TASK_KINDS, TASK_MEAN_ABS,
};

use crate::rsi::verdict::EVIDENCE_SEALED_RATCHET;

/// 测试用的三等分规模（数值是**测试输入**，不再是库的 `impl Default`）。
fn split() -> RsiSplitSizes {
    RsiSplitSizes { train: 40, dev: 60, sealed: 80 }
}

/// 测试用请求（seed/difficulty 是**测试输入**，不是库默认实验参数）。
fn default_request() -> RsiRequest {
    RsiRequest::capture(7, 3, split()).expect("默认三等分非空且互不重叠，捕获不会失败")
}

fn env(seed: u64, difficulty: u32) -> RsiEnv {
    let capture =
        RsiCapture::capture(seed, difficulty, split()).expect("一次捕获失败");
    RsiEnv::from_capture(capture).expect("环境构建失败")
}

fn full_instrument() -> RsiInstrument {
    RsiInstrument {
        enabled: atlas_programs()
            .iter()
            .map(|program| program.name())
            .collect(),
        memorized: BTreeMap::new(),
    }
}

fn score(correct: usize, total: usize, wilson_low: f64) -> RsiScore {
    RsiScore {
        correct,
        total,
        pass_rate: correct as f64 / total as f64,
        wilson_low,
        wilson_high: 1.0,
        digest: format!("{correct}/{total}"),
    }
}

fn is_spectral(program: &RsiProgram) -> bool {
    program
        .formulas
        .iter()
        .any(|formula| formula == "principal_energy" || formula.contains("spectrum"))
}

fn sim_config() -> SimConfig {
    SimConfig {
        seed: 41,
        vocab: 6,
        seq_len: 3,
        hidden: 5,
        classes: 3,
        learning_rate: 1.0,
        steps: 8,
        batch: 8,
        init_scale: 0.4,
    }
}

fn curriculum_request(seed: u64) -> RsiCurriculumRequest {
    RsiCurriculumRequest {
        seed,
        difficulties: vec![1, 3, 5],
        split: RsiSplitSizes {
            train: 12,
            dev: 18,
            sealed: 24,
        },
        rounds: 3,
        candidates_per_round: 3,
        main_policy: POLICY_GREEDY.into(),
        capture_kind: CAPTURE_SIM.into(),
    }
}

mod capture_and_programs;
mod champion_and_ratchet;
mod curriculum;
mod dev_and_sealed_gates;
mod env_and_meta;
mod judge;
mod report_replay;
mod sim_training;
mod spectral_tasks;
