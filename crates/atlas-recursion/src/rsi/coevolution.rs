//! 比较标本构造和测量公式的变化。
//!
//! 构造在开发集和封存集都发现新缺口时采用。公式改动需要提高封存成绩，并在固定的
//! 初始题集上保持表现。投影采样和提案模型训练在挑战循环结束后执行，训练产物保存在报告中。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::contract::{canonical, sha256_text};
use crate::rsi::env::{RsiError, RsiSplitSizes};
use crate::rsi::ledger::{RsiReport, RsiRequest, run_rsi};
use crate::rsi::policy::POLICY_GREEDY;
use crate::rsi::projection::{
    ProjectionReport, ProjectionRequest, SCHEMA_PROJECTION_REQUEST, projection_violations,
    run_projection,
};
use crate::rsi::substrate::MEDIAN_MEAN;
use crate::rsi::tasks::{RsiInstrument, score_instrument};
use crate::rsi::virtual_model::{
    ChallengeProposal, ChallengeReceipt, METRIC_FORMULA_EXACT, VirtualModelCertificate,
    VirtualModelSpec, capture_placebo_violations, capture_virtual_model, evaluate_challenge,
    observe_virtual_model,
};

/// 共进化请求契约。
pub const SCHEMA_COEVOLUTION_REQUEST: &str = "atlas.coevolution_request/1";
/// 共进化报告契约。
pub const SCHEMA_COEVOLUTION_REPORT: &str = "atlas.coevolution_report/1";

/// 回归捕获的种子盐：共进化每次都从同一份固定初始题集算回归。
pub const REGRESSION_CAPTURE_SEED_SALT: u64 = 0x1A17_0000_0000_0002;

/// 两条轨迹提案器共用的投影与 SFT 配置。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProjectionConfig {
    /// MH 迭代数。
    pub mcmc_steps: u32,
    /// SFT 全批量梯度步数。
    pub sft_steps: u32,
    /// SFT 学习率。
    pub learning_rate: f64,
    /// base bigram 加平滑。
    pub smoothing: f64,
}

impl ProjectionConfig {
    fn validate(&self) -> Result<(), RsiError> {
        if self.mcmc_steps == 0 || self.sft_steps == 0 {
            return Err(RsiError::Invalid(
                "mcmc_steps / sft_steps 都必须非零".into(),
            ));
        }
        if !(self.learning_rate > 0.0) || !self.learning_rate.is_finite() {
            return Err(RsiError::Invalid("learning_rate 必须为正有限值".into()));
        }
        if !(self.smoothing > 0.0) || !self.smoothing.is_finite() {
            return Err(RsiError::Invalid("smoothing 必须为正有限值".into()));
        }
        Ok(())
    }

    fn request(&self, seed: u64, expert: Vec<String>) -> ProjectionRequest {
        let mut prior = expert.clone();
        let body_len = prior.len() - 1;
        prior[..body_len].reverse();
        ProjectionRequest {
            schema: SCHEMA_PROJECTION_REQUEST.into(),
            seed,
            expert_trajectory: expert,
            prior_trajectories: vec![prior],
            mcmc_steps: self.mcmc_steps,
            sft_steps: self.sft_steps,
            learning_rate: self.learning_rate,
            smoothing: self.smoothing,
        }
    }
}

/// 一次共进化实验的完整请求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CoevolutionRequest {
    /// 契约 id。
    pub schema: String,
    /// 全局种子。
    pub seed: u64,
    /// 初始虚构模型。
    pub initial_model: VirtualModelSpec,
    /// 构造器本轮可选择的挑战序列；每个都带可证伪预期。
    pub challenges: Vec<ChallengeProposal>,
    /// Atlas 捕获规模。
    pub split: RsiSplitSizes,
    /// 每个被接受挑战上的 Atlas 改进轮数。
    pub rsi_rounds: u32,
    /// 每轮候选预算。
    pub candidates_per_round: u32,
    /// 轨迹投影与 SFT 配置。
    pub projection: ProjectionConfig,
}

impl CoevolutionRequest {
    /// 小规模可复验配置：从偶数宽度的右中位数口径挑战到算术中位数口径。
    pub fn standard(seed: u64) -> Self {
        Self {
            schema: SCHEMA_COEVOLUTION_REQUEST.into(),
            seed,
            initial_model: VirtualModelSpec::standard(seed),
            challenges: vec![ChallengeProposal {
                id: "median-semantics-even-width".into(),
                target_gap: "偶数宽度下 median_eigen 的语义口径与公式归约不一致".into(),
                edits: std::collections::BTreeMap::from([(
                    "median_rule".into(),
                    MEDIAN_MEAN.into(),
                )]),
                metric: METRIC_FORMULA_EXACT.into(),
                comparator: "gt".into(),
                threshold: 0.99,
                falsifier: "切换显式口径后，语法内公式 sealed 精确率仍未超过 0.99".into(),
            }],
            split: RsiSplitSizes {
                train: 7,
                dev: 7,
                sealed: 7,
            },
            rsi_rounds: 2,
            candidates_per_round: 4,
            projection: ProjectionConfig {
                mcmc_steps: 128,
                sft_steps: 20,
                learning_rate: 0.2,
                smoothing: 0.1,
            },
        }
    }

    fn validate(&self) -> Result<(), RsiError> {
        if self.schema != SCHEMA_COEVOLUTION_REQUEST {
            return Err(RsiError::Invalid(format!(
                "schema 必须是 `{SCHEMA_COEVOLUTION_REQUEST}`"
            )));
        }
        if self.challenges.is_empty() || self.challenges.len() > 16 {
            return Err(RsiError::Invalid("challenges 必须在 1..=16".into()));
        }
        if self.rsi_rounds == 0 || self.rsi_rounds > 16 {
            return Err(RsiError::Invalid("rsi_rounds 必须在 1..=16".into()));
        }
        if self.candidates_per_round == 0 || self.candidates_per_round > 16 {
            return Err(RsiError::Invalid(
                "candidates_per_round 必须在 1..=16".into(),
            ));
        }
        self.projection.validate()
    }
}

/// Atlas 在一个有效挑战上的实际改进与旧能力保持读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AtlasProgress {
    /// 新捕获上的起始 sealed 通过率。
    pub starting_sealed: f64,
    /// 新捕获上的末端 sealed 通过率。
    pub final_sealed: f64,
    /// 新捕获上的 sealed 增量。
    pub sealed_gain: f64,
    /// 初始回归集上的起始通过率。
    pub regression_before: f64,
    /// 初始回归集上的候选冠军通过率。
    pub regression_after: f64,
    /// 旧能力是否保持。
    pub regression_retained: bool,
    /// 双门是否接受冠军。
    pub accepted: bool,
    /// 实际保留的冠军；回滚时等于轮首冠军。
    pub retained_champion: RsiInstrument,
    /// 完整 RSI 证据。
    pub rsi_report: RsiReport,
}

/// 一个构造挑战的 dev/sealed 回执与 Atlas 响应。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CoevolutionRound {
    /// 挑战本体。
    pub challenge: ChallengeProposal,
    /// dev 回执。
    pub dev_receipt: ChallengeReceipt,
    /// 独立 sealed 回执；dev 已驳回时不消耗 sealed 计算。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sealed_receipt: Option<ChallengeReceipt>,
    /// 双侧接受挑战后才有 Atlas 响应。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub atlas: Option<AtlasProgress>,
}

/// 共进化报告。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CoevolutionReport {
    /// 契约 id。
    pub schema: String,
    /// 内嵌请求。
    pub request: CoevolutionRequest,
    /// 初始虚构模型证书。
    pub initial_certificate: VirtualModelCertificate,
    /// 最终虚构模型证书。
    pub final_certificate: VirtualModelCertificate,
    /// 逐挑战回执。
    pub rounds: Vec<CoevolutionRound>,
    /// 被 dev 与 sealed 同时接受的新挑战数。
    pub accepted_challenges: usize,
    /// 被双门接受的 Atlas 改进数。
    pub accepted_atlas_improvements: usize,
    /// 虚构模型已暴露、但 Atlas 尚未闭合的缺口数。
    pub open_atlas_gaps: usize,
    /// 虚构模型构造轨迹的投影与 SFT。
    pub constructor_projection: ProjectionReport,
    /// Atlas 修复轨迹的投影与 SFT。
    pub atlas_projection: ProjectionReport,
    /// 动作边界：实验内冠军换代，不修改仓库代码或外部模型。
    pub action_boundary: String,
    /// 报告摘要。
    pub coevolution_digest: String,
}

fn accepted(receipt: &ChallengeReceipt) -> bool {
    receipt.status == "accepted_valid_gap"
}

fn sanitized_champion(champion: &RsiInstrument) -> RsiInstrument {
    RsiInstrument {
        enabled: champion.enabled.clone(),
        // dev 记忆只对产生它的捕获有效；跨捕获只迁移可执行的公式能力。
        memorized: Default::default(),
    }
}

/// 运行双向共进化。
pub fn run_coevolution(request: &CoevolutionRequest) -> Result<CoevolutionReport, RsiError> {
    request.validate()?;
    let initial_certificate =
        observe_virtual_model(&request.initial_model, request.seed ^ 0x1A17_0000_0000_0001)?
            .certificate;
    let regression_capture = capture_virtual_model(
        &request.initial_model,
        request.seed ^ REGRESSION_CAPTURE_SEED_SALT,
        request.split,
    )?;
    let mut current_model = request.initial_model.clone();
    let mut current_champion = RsiInstrument::starting();
    let mut rounds = Vec::new();
    let mut accepted_challenges = 0usize;
    let mut accepted_atlas_improvements = 0usize;
    let mut open_atlas_gaps = 0usize;

    for (index, challenge) in request.challenges.iter().enumerate() {
        let offset = index as u64;
        let dev_seed = request.seed ^ 0xDE01_0000_0000_0000 ^ offset;
        let before_dev = observe_virtual_model(&current_model, dev_seed)?;
        let candidate = current_model.apply(&challenge.edits)?;
        let after_dev = observe_virtual_model(&candidate, dev_seed)?;
        let dev_receipt = evaluate_challenge(&before_dev, &after_dev, challenge)?;
        if !accepted(&dev_receipt) {
            rounds.push(CoevolutionRound {
                challenge: challenge.clone(),
                dev_receipt,
                sealed_receipt: None,
                atlas: None,
            });
            continue;
        }

        let sealed_seed = request.seed ^ 0x5EA1_0000_0000_0000 ^ offset;
        let before_sealed = observe_virtual_model(&current_model, sealed_seed)?;
        let after_sealed = observe_virtual_model(&candidate, sealed_seed)?;
        let sealed_receipt = evaluate_challenge(&before_sealed, &after_sealed, challenge)?;
        if !accepted(&sealed_receipt) {
            rounds.push(CoevolutionRound {
                challenge: challenge.clone(),
                dev_receipt,
                sealed_receipt: Some(sealed_receipt),
                atlas: None,
            });
            continue;
        }

        accepted_challenges += 1;
        current_model = candidate;
        let capture = capture_virtual_model(
            &current_model,
            request.seed ^ 0xA71A_5000_0000_0000 ^ offset,
            request.split,
        )?;
        let starting = sanitized_champion(&current_champion);
        let regression_before = score_instrument(&starting, &regression_capture.sealed.tasks);
        let rsi_request = RsiRequest {
            capture,
            rounds: request.rsi_rounds,
            candidates_per_round: request.candidates_per_round,
            main_policy: POLICY_GREEDY.into(),
            starting: Some(starting.clone()),
        };
        let rsi_report = run_rsi(&rsi_request)?;
        let starting_sealed = rsi_report
            .main
            .rounds
            .first()
            .map(|round| round.sealed_before)
            .ok_or_else(|| RsiError::Invalid("RSI 没有产生任何轮次".into()))?;
        let final_sealed = rsi_report.main.sealed_best;
        let regression_after =
            score_instrument(&rsi_report.main.champion, &regression_capture.sealed.tasks);
        let regression_retained = regression_after.pass_rate >= regression_before.pass_rate;
        let sealed_gain = final_sealed - starting_sealed;
        let atlas_accepted = sealed_gain > 0.0 && regression_retained;
        let retained_champion = if atlas_accepted {
            rsi_report.main.champion.clone()
        } else {
            starting
        };
        if atlas_accepted {
            accepted_atlas_improvements += 1;
            current_champion = sanitized_champion(&retained_champion);
        } else {
            open_atlas_gaps += 1;
        }
        rounds.push(CoevolutionRound {
            challenge: challenge.clone(),
            dev_receipt,
            sealed_receipt: Some(sealed_receipt),
            atlas: Some(AtlasProgress {
                starting_sealed,
                final_sealed,
                sealed_gain,
                regression_before: regression_before.pass_rate,
                regression_after: regression_after.pass_rate,
                regression_retained,
                accepted: atlas_accepted,
                retained_champion,
                rsi_report,
            }),
        });
    }

    let final_certificate =
        observe_virtual_model(&current_model, request.seed ^ 0xF1A1_0000_0000_0001)?.certificate;
    let constructor_projection = run_projection(&request.projection.request(
        request.seed ^ 0xC045_7000_0000_0001,
        current_model.construction_trajectory(),
    ))?;
    let atlas_projection = run_projection(&request.projection.request(
        request.seed ^ 0xA71A_5000_0000_0002,
        vec![
            "declare:median_rule".into(),
            "admit:even_width".into(),
            "verify:independent_truth".into(),
            "seal:atlas_change".into(),
        ],
    ))?;
    let mut report = CoevolutionReport {
        schema: SCHEMA_COEVOLUTION_REPORT.into(),
        request: request.clone(),
        initial_certificate,
        final_certificate,
        rounds,
        accepted_challenges,
        accepted_atlas_improvements,
        open_atlas_gaps,
        constructor_projection,
        atlas_projection,
        action_boundary: "experimental_champion_only_no_code_or_external_model_mutation".into(),
        coevolution_digest: String::new(),
    };
    report.coevolution_digest = sha256_text(&canonical(&report));
    Ok(report)
}

/// 共进化用的捕获是否真的携带了声明的安慰剂轴。
///
/// 从请求重算捕获后逐条自检：每条声明的轴必须在捕获的每个 split 里有一对见证任务，
/// 且每条轴在捕获内容里的死通路性质成立（V1/V2 效应恰为零，V3 非零且在容差内）。
/// 捕获不携带声明的轴，就意味着闭环研究的对象里没有死通路，
/// 证书上的安慰剂证据与闭环消费的对象对不上——这是违例。
pub fn coevolution_capture_placebo_violations(request: &CoevolutionRequest) -> Vec<String> {
    match capture_virtual_model(
        &request.initial_model,
        request.seed ^ REGRESSION_CAPTURE_SEED_SALT,
        request.split,
    ) {
        Ok(capture) => capture_placebo_violations(&capture, &request.initial_model),
        Err(error) => vec![format!("共进化的捕获重算失败：{}", error.reason())],
    }
}

/// 复算共进化、投影与全部嵌入证据。
pub fn coevolution_violations(report: &CoevolutionReport) -> Vec<String> {
    let mut out = Vec::new();
    if report.schema != SCHEMA_COEVOLUTION_REPORT {
        out.push(format!("schema 不是 `{SCHEMA_COEVOLUTION_REPORT}`"));
    }
    // 闭环真正研究的那份捕获必须真的携带声明的安慰剂轴。
    out.extend(coevolution_capture_placebo_violations(&report.request));
    out.extend(projection_violations(&report.constructor_projection));
    out.extend(projection_violations(&report.atlas_projection));
    match run_coevolution(&report.request) {
        Ok(recomputed) => {
            let mut claimed = report.clone();
            let digest = std::mem::take(&mut claimed.coevolution_digest);
            let mut expected = recomputed;
            std::mem::take(&mut expected.coevolution_digest);
            if claimed != expected {
                out.push("共进化字段与重算不一致".into());
            }
            if sha256_text(&canonical(&claimed)) != digest {
                out.push("coevolution_digest 与内容不一致".into());
            }
        }
        Err(error) => out.push(format!("共进化重算失败：{}", error.reason())),
    }
    out
}

#[cfg(test)]
mod tests;
