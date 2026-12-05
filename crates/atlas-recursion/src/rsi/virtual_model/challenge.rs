use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::rsi::env::RsiError;

use super::observation::VirtualModelObservation;
use super::spec::{
    METRIC_ACTIVATION_RANK, METRIC_CARRIER_SEPARATION, METRIC_FORMULA_ADVANTAGE,
    METRIC_FORMULA_COST, METRIC_FORMULA_EXACT, METRIC_TRAINING_LOSS_REDUCTION,
};

/// 一份可证伪的构造挑战。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ChallengeProposal {
    /// 挑战 id。
    pub id: String,
    /// 目标能力缺口。
    pub target_gap: String,
    /// 对虚构模型声明的具名编辑。
    pub edits: BTreeMap<String, String>,
    /// 观察指标（[`virtual_metric`] 的已注册名称）。
    pub metric: String,
    /// 比较符：`gt` / `ge` / `lt` / `le`。
    pub comparator: String,
    /// 预期阈值。
    pub threshold: f64,
    /// 人读证伪条件；机器判定由 metric/comparator/threshold 重算。
    pub falsifier: String,
}

/// 构造挑战回执。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ChallengeReceipt {
    /// 挑战 id。
    pub challenge_id: String,
    /// `accepted_valid_gap` / `already_expressed` / `refuted` / `invalid` / `no_op`。
    pub status: String,
    /// 修改前指标。
    pub before_metric: f64,
    /// 修改后指标。
    pub after_metric: f64,
    /// 修改后是否满足声明预期。
    pub expectation_satisfied: bool,
    /// 修改前是否已满足，防止把已有能力冒充新缺口。
    pub already_expressed: bool,
    /// 修改后模型摘要。
    pub candidate_spec_digest: String,
    /// 具名原因。
    pub reason: String,
}

/// 从真实报告重算一个挑战指标；未知指标或未声明表征都是具名拒绝。
pub fn virtual_metric(
    observation: &VirtualModelObservation,
    metric: &str,
) -> Result<f64, RsiError> {
    let arms = &observation.substrate.arms;
    let in_grammar: Vec<_> = arms
        .iter()
        .filter(|arm| arm.family.starts_with("in_grammar:"))
        .collect();
    let mean = |values: Vec<f64>| {
        if values.is_empty() {
            0.0
        } else {
            values.iter().sum::<f64>() / values.len() as f64
        }
    };
    match metric {
        METRIC_FORMULA_EXACT => Ok(mean(
            in_grammar
                .iter()
                .map(|arm| arm.formula.sealed_exact)
                .collect(),
        )),
        METRIC_CARRIER_SEPARATION => Ok(mean(
            arms.iter()
                .map(|arm| {
                    let values = [
                        arm.formula.sealed_exact,
                        arm.parameters.sealed_exact,
                        arm.basis.sealed_exact,
                    ];
                    values.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                        - values.iter().copied().fold(f64::INFINITY, f64::min)
                })
                .collect(),
        )),
        METRIC_FORMULA_ADVANTAGE => Ok(mean(
            in_grammar
                .iter()
                .map(|arm| {
                    arm.formula.sealed_exact
                        - arm.parameters.sealed_exact.max(arm.basis.sealed_exact)
                })
                .collect(),
        )),
        METRIC_FORMULA_COST => Ok(arms.iter().map(|arm| arm.formula.evaluations as f64).sum()),
        METRIC_TRAINING_LOSS_REDUCTION => observation
            .certificate
            .representation
            .as_ref()
            .map(|certificate| certificate.initial_loss - certificate.final_loss)
            .ok_or_else(|| RsiError::Invalid("该指标需要 trained_representation".into())),
        METRIC_ACTIVATION_RANK => observation
            .certificate
            .representation
            .as_ref()
            .and_then(|certificate| certificate.activation_participation_ratio)
            .ok_or_else(|| RsiError::Invalid("激活谱参与比不可计算".into())),
        other => Err(RsiError::Invalid(format!("未知挑战指标 `{other}`"))),
    }
}

fn satisfies(value: f64, comparator: &str, threshold: f64) -> Result<bool, RsiError> {
    match comparator {
        "gt" => Ok(value > threshold),
        "ge" => Ok(value >= threshold),
        "lt" => Ok(value < threshold),
        "le" => Ok(value <= threshold),
        other => Err(RsiError::Invalid(format!("未知比较符 `{other}`"))),
    }
}

/// 用同一指标比较挑战前后，产出接受或驳回回执。
pub fn evaluate_challenge(
    before: &VirtualModelObservation,
    after: &VirtualModelObservation,
    challenge: &ChallengeProposal,
) -> Result<ChallengeReceipt, RsiError> {
    if challenge.id.is_empty() || !challenge.threshold.is_finite() {
        return Err(RsiError::Invalid(
            "挑战 id 不能为空，threshold 必须有限".into(),
        ));
    }
    let before_metric = virtual_metric(before, &challenge.metric)?;
    let after_metric = virtual_metric(after, &challenge.metric)?;
    let before_satisfied = satisfies(before_metric, &challenge.comparator, challenge.threshold)?;
    let after_satisfied = satisfies(after_metric, &challenge.comparator, challenge.threshold)?;
    let valid = before.certificate.substrate_violations.is_empty()
        && after.certificate.substrate_violations.is_empty();
    let no_op = before.certificate.spec_digest == after.certificate.spec_digest;
    let (status, reason) = if !valid {
        ("invalid", "substrate 自检存在违例".to_string())
    } else if no_op {
        ("no_op", "构造编辑没有改变模型声明".into())
    } else if after_satisfied && !before_satisfied {
        (
            "accepted_valid_gap",
            "封存观测满足预期且修改前未满足".into(),
        )
    } else if before_satisfied {
        ("already_expressed", "修改前已经满足，不记为新缺口".into())
    } else {
        ("refuted", challenge.falsifier.clone())
    };
    Ok(ChallengeReceipt {
        challenge_id: challenge.id.clone(),
        status: status.into(),
        before_metric,
        after_metric,
        expectation_satisfied: after_satisfied,
        already_expressed: before_satisfied,
        candidate_spec_digest: after.certificate.spec_digest.clone(),
        reason,
    })
}
