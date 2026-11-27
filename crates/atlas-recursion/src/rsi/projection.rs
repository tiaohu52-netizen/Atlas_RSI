//! 在 bigram 上做投影采样和监督训练。
//!
//! 合格轨迹保留专家序列中的动作多重集和终止动作。Metropolis–Hastings 在终止动作之前
//! 作对称交换。采样所得轨迹为 bigram logits 的全批量交叉熵更新提供目标。

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::contract::{canonical, sha256_text};
use crate::rsi::env::RsiError;
use crate::rsi::tasks::Rng;

/// 投影采样请求契约。
pub const SCHEMA_PROJECTION_REQUEST: &str = "atlas.projection_request/1";
/// 投影采样报告契约。
pub const SCHEMA_PROJECTION_REPORT: &str = "atlas.projection_report/1";
/// 当前注册的语义等价契约：动作多重集不变，终止动作不变。
pub const EQUIVALENCE_MULTISET_TERMINAL: &str = "multiset_and_terminal";
const BOS: &str = "\u{1}";

/// 一次轨迹投影与 SFT 请求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProjectionRequest {
    /// 契约 id。
    pub schema: String,
    /// MCMC 种子。
    pub seed: u64,
    /// 离策略专家轨迹。
    pub expert_trajectory: Vec<String>,
    /// base 提案器的已有轨迹，用于估计初始转移分布与能力保持读数。
    pub prior_trajectories: Vec<Vec<String>>,
    /// 对称 MH 的迭代数。
    pub mcmc_steps: u32,
    /// 投影后轨迹上的全批量 SFT 步数。
    pub sft_steps: u32,
    /// SFT 学习率。
    pub learning_rate: f64,
    /// base bigram 的加平滑量（必须为正，不许用零概率屏蔽专家动作）。
    pub smoothing: f64,
}

impl ProjectionRequest {
    /// 校验请求与全部轨迹。
    pub fn validate(&self) -> Result<(), RsiError> {
        if self.schema != SCHEMA_PROJECTION_REQUEST {
            return Err(RsiError::Invalid(format!(
                "schema 必须是 `{SCHEMA_PROJECTION_REQUEST}`"
            )));
        }
        if self.mcmc_steps == 0 || self.mcmc_steps > 100_000 {
            return Err(RsiError::Invalid("mcmc_steps 必须在 1..=100000".into()));
        }
        if self.sft_steps == 0 || self.sft_steps > 10_000 {
            return Err(RsiError::Invalid("sft_steps 必须在 1..=10000".into()));
        }
        if !(self.learning_rate > 0.0)
            || !self.learning_rate.is_finite()
            || self.learning_rate > 10.0
        {
            return Err(RsiError::Invalid(
                "learning_rate 必须是 (0, 10] 内的有限值".into(),
            ));
        }
        if !(self.smoothing > 0.0) || !self.smoothing.is_finite() || self.smoothing > 1.0 {
            return Err(RsiError::Invalid(
                "smoothing 必须是 (0, 1] 内的有限值".into(),
            ));
        }
        if self.prior_trajectories.is_empty() {
            return Err(RsiError::Invalid("prior_trajectories 不能为空".into()));
        }
        validate_trajectory(&self.expert_trajectory)?;
        for trajectory in &self.prior_trajectories {
            validate_trajectory(trajectory)?;
            if semantic_key(trajectory) != semantic_key(&self.expert_trajectory) {
                return Err(RsiError::Invalid(
                    "prior 与 expert 必须满足同一 multiset_and_terminal 契约".into(),
                ));
            }
        }
        Ok(())
    }
}

fn validate_trajectory(trajectory: &[String]) -> Result<(), RsiError> {
    if trajectory.len() < 3 || trajectory.len() > 64 {
        return Err(RsiError::Invalid(
            "轨迹长度必须在 3..=64（至少两个可变动作与一个终止动作）".into(),
        ));
    }
    if trajectory
        .iter()
        .any(|token| token.is_empty() || token == BOS)
    {
        return Err(RsiError::Invalid("轨迹动作不能为空或保留 BOS".into()));
    }
    Ok(())
}

fn semantic_key(trajectory: &[String]) -> (Vec<String>, String) {
    let mut body = trajectory[..trajectory.len() - 1].to_vec();
    body.sort();
    (body, trajectory[trajectory.len() - 1].clone())
}

/// 一个固定词表的 bigram 序列提案器；logits 是可训练参数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BigramPolicy {
    /// 动作词表，顺序与每个 logits 向量一致。
    pub vocabulary: Vec<String>,
    /// 上一动作 → 下一动作 logits；包含特殊的序列起点。
    pub logits: BTreeMap<String, Vec<f64>>,
}

impl BigramPolicy {
    fn from_data(request: &ProjectionRequest) -> Result<Self, RsiError> {
        let vocabulary: Vec<String> = request
            .prior_trajectories
            .iter()
            .chain(std::iter::once(&request.expert_trajectory))
            .flatten()
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let mut counts: BTreeMap<String, Vec<f64>> = std::iter::once(BOS.to_string())
            .chain(vocabulary.iter().cloned())
            .map(|context| (context, vec![request.smoothing; vocabulary.len()]))
            .collect();
        for trajectory in &request.prior_trajectories {
            let mut context = BOS.to_string();
            for token in trajectory {
                let index = vocabulary
                    .binary_search(token)
                    .map_err(|_| RsiError::Invalid(format!("动作 `{token}` 不在声明词表")))?;
                let row = counts
                    .get_mut(&context)
                    .ok_or_else(|| RsiError::Invalid("bigram 上文未注册".into()))?;
                row[index] += 1.0;
                context = token.clone();
            }
        }
        let logits = counts
            .into_iter()
            .map(|(context, row)| {
                (
                    context,
                    row.into_iter().map(|value| value.ln()).collect::<Vec<_>>(),
                )
            })
            .collect();
        Ok(Self { vocabulary, logits })
    }

    fn probabilities(&self, context: &str) -> Result<Vec<f64>, RsiError> {
        let logits = self
            .logits
            .get(context)
            .ok_or_else(|| RsiError::Invalid(format!("未知 bigram 上文 `{context}`")))?;
        if logits.len() != self.vocabulary.len() || logits.iter().any(|x| !x.is_finite()) {
            return Err(RsiError::Invalid("bigram logits 形状或数值非法".into()));
        }
        let maximum = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut probabilities: Vec<f64> = logits.iter().map(|x| (x - maximum).exp()).collect();
        let total: f64 = probabilities.iter().sum();
        if !(total > 0.0) || !total.is_finite() {
            return Err(RsiError::Invalid("bigram softmax 归一化失败".into()));
        }
        for value in &mut probabilities {
            *value /= total;
        }
        Ok(probabilities)
    }

    /// 一条固定长度轨迹的 bigram 对数似然。
    pub fn log_likelihood(&self, trajectory: &[String]) -> Result<f64, RsiError> {
        validate_trajectory(trajectory)?;
        let mut context = BOS.to_string();
        let mut total = 0.0;
        for token in trajectory {
            let index = self
                .vocabulary
                .binary_search(token)
                .map_err(|_| RsiError::Invalid(format!("动作 `{token}` 不在 bigram 词表")))?;
            let probabilities = self.probabilities(&context)?;
            total += probabilities[index].ln();
            context = token.clone();
        }
        Ok(total)
    }

    /// 在投影轨迹上做全批量交叉熵梯度下降，返回新的可执行提案器。
    pub fn sft(&self, trajectory: &[String], steps: u32, rate: f64) -> Result<Self, RsiError> {
        validate_trajectory(trajectory)?;
        let mut trained = self.clone();
        for _ in 0..steps {
            let mut gradient: BTreeMap<String, Vec<f64>> = trained
                .logits
                .iter()
                .map(|(context, row)| (context.clone(), vec![0.0; row.len()]))
                .collect();
            let mut context = BOS.to_string();
            for token in trajectory {
                let index = trained
                    .vocabulary
                    .binary_search(token)
                    .map_err(|_| RsiError::Invalid(format!("动作 `{token}` 不在 bigram 词表")))?;
                let probabilities = trained.probabilities(&context)?;
                let row = gradient
                    .get_mut(&context)
                    .ok_or_else(|| RsiError::Invalid("SFT 上文未注册".into()))?;
                for (slot, probability) in row.iter_mut().zip(probabilities) {
                    *slot -= probability;
                }
                row[index] += 1.0;
                context = token.clone();
            }
            for (context, row) in &mut trained.logits {
                let grad = gradient
                    .get(context)
                    .ok_or_else(|| RsiError::Invalid("SFT 梯度缺失".into()))?;
                for (logit, value) in row.iter_mut().zip(grad) {
                    *logit += rate * value / trajectory.len() as f64;
                }
            }
        }
        Ok(trained)
    }
}

/// 投影与 SFT 的完整读数。似然增益不自动等价为能力增益。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProjectionReport {
    /// 契约 id。
    pub schema: String,
    /// 内嵌请求。
    pub request: ProjectionRequest,
    /// 实际使用的语义等价契约。
    pub equivalence: String,
    /// 训练前 base。
    pub base_policy: BigramPolicy,
    /// 投影轨迹 SFT 后的提案器。
    pub trained_policy: BigramPolicy,
    /// MH 链的末态轨迹。
    pub projected_trajectory: Vec<String>,
    /// 专家轨迹在 base 下的对数似然。
    pub expert_base_log_likelihood: f64,
    /// 投影轨迹在 base 下的对数似然。
    pub projected_base_log_likelihood: f64,
    /// 投影轨迹在 SFT 后提案器下的对数似然。
    pub projected_trained_log_likelihood: f64,
    /// 既有轨迹在 base 下的总对数似然。
    pub prior_base_log_likelihood: f64,
    /// 既有轨迹在 SFT 后提案器下的总对数似然。
    pub prior_trained_log_likelihood: f64,
    /// MH 接受次数（包括对称自环）。
    pub accepted_transitions: u32,
    /// MH 迭代次数。
    pub attempted_transitions: u32,
    /// 语义闸拒绝次数；对称换位下应为零。
    pub semantic_rejections: u32,
    /// 实际轨迹似然求值次数。
    pub likelihood_evaluations: usize,
    /// 报告摘要。
    pub projection_digest: String,
}

/// 运行对称 MH 投影采样，并对投影轨迹做真实 SFT 更新。
pub fn run_projection(request: &ProjectionRequest) -> Result<ProjectionReport, RsiError> {
    request.validate()?;
    let base = BigramPolicy::from_data(request)?;
    let expert_ll = base.log_likelihood(&request.expert_trajectory)?;
    let mut current = request.expert_trajectory.clone();
    let mut current_ll = expert_ll;
    let mut rng = Rng::new(request.seed);
    let mut accepted = 0u32;
    let mut semantic_rejections = 0u32;
    let body_len = current.len() - 1;
    for _ in 0..request.mcmc_steps {
        let left = rng.below(body_len as u64) as usize;
        let right = rng.below(body_len as u64) as usize;
        let mut candidate = current.clone();
        candidate.swap(left, right);
        if semantic_key(&candidate) != semantic_key(&request.expert_trajectory) {
            semantic_rejections += 1;
            continue;
        }
        let candidate_ll = base.log_likelihood(&candidate)?;
        let log_ratio = candidate_ll - current_ll;
        let draw = (rng.next() >> 11) as f64 / (1u64 << 53) as f64;
        if log_ratio >= 0.0 || draw < log_ratio.exp() {
            current = candidate;
            current_ll = candidate_ll;
            accepted += 1;
        }
    }
    let trained = base.sft(&current, request.sft_steps, request.learning_rate)?;
    let prior_base = request
        .prior_trajectories
        .iter()
        .map(|trajectory| base.log_likelihood(trajectory))
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .sum();
    let prior_trained = request
        .prior_trajectories
        .iter()
        .map(|trajectory| trained.log_likelihood(trajectory))
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .sum();
    let mut report = ProjectionReport {
        schema: SCHEMA_PROJECTION_REPORT.into(),
        request: request.clone(),
        equivalence: EQUIVALENCE_MULTISET_TERMINAL.into(),
        base_policy: base,
        trained_policy: trained,
        projected_trajectory: current,
        expert_base_log_likelihood: expert_ll,
        projected_base_log_likelihood: current_ll,
        projected_trained_log_likelihood: 0.0,
        prior_base_log_likelihood: prior_base,
        prior_trained_log_likelihood: prior_trained,
        accepted_transitions: accepted,
        attempted_transitions: request.mcmc_steps,
        semantic_rejections,
        likelihood_evaluations: 1 + request.mcmc_steps as usize,
        projection_digest: String::new(),
    };
    report.projected_trained_log_likelihood = report
        .trained_policy
        .log_likelihood(&report.projected_trajectory)?;
    report.projection_digest = sha256_text(&canonical(&report));
    Ok(report)
}

/// 重跑投影与 SFT，逐字段复算报告。
pub fn projection_violations(report: &ProjectionReport) -> Vec<String> {
    let mut out = Vec::new();
    if report.schema != SCHEMA_PROJECTION_REPORT {
        out.push(format!("schema 不是 `{SCHEMA_PROJECTION_REPORT}`"));
    }
    match run_projection(&report.request) {
        Ok(recomputed) => {
            let mut claimed = report.clone();
            let digest = std::mem::take(&mut claimed.projection_digest);
            let mut expected = recomputed;
            std::mem::take(&mut expected.projection_digest);
            if claimed != expected {
                out.push("投影/SFT 字段与重算不一致".into());
            }
            if sha256_text(&canonical(&claimed)) != digest {
                out.push("projection_digest 与内容不一致".into());
            }
        }
        Err(error) => out.push(format!("投影重算失败：{}", error.reason())),
    }
    out
}
