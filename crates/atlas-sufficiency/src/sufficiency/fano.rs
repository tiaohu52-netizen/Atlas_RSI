//! Fano 界与贝叶斯判决代价求值。

use serde_json::json;

use super::dpi::{entropy, joint_mi, validate_channel, validate_distribution};
use super::types::*;
use crate::SCHEMA_SUFFICIENCY_FANO;

/// 由请求产出 Fano 读数。
pub fn evaluate_fano(request: &SufficiencyRequest) -> Result<FanoReading, SufficiencyError> {
    let channel = request
        .channel
        .as_ref()
        .ok_or_else(|| SufficiencyError::missing("channel_missing: Fano 需要显式信道"))?;
    let sum_tol = request
        .sum_tol
        .ok_or_else(|| SufficiencyError::missing("sum_tol_missing: 未声明归一容差"))?;
    let decision = request.decision.clone().unwrap_or(DecisionDecl {
        prior: Vec::new(),
        actions: Vec::new(),
        loss: Vec::new(),
    });
    let (ny, nx) = validate_channel(channel, sum_tol, "channel")?;
    if ny <= 1 {
        return Err(SufficiencyError::undetermined(
            "fano_alphabet_too_small: |𝒴| ≤ 1 ⇒ Fano 界无内容",
        ));
    }
    let prior = decision.prior;
    if prior.len() != ny {
        return Err(SufficiencyError::undetermined(format!(
            "prior_shape: 先验长度 {} 与输入字母表 {} 不一致",
            prior.len(),
            ny
        )));
    }
    validate_distribution(&prior, sum_tol, "prior")?;

    // 判决问题：缺省 0-1 识别损失。
    let actions: Vec<String> = if decision.actions.is_empty() {
        channel.outputs.clone()
    } else {
        decision.actions.clone()
    };
    let loss: Vec<Vec<f64>> = if decision.loss.is_empty() {
        if actions.len() != ny {
            return Err(SufficiencyError::undetermined(
                "loss_default_shape: 缺省 0-1 识别损失要求 |动作| = |𝒴|",
            ));
        }
        (0..ny)
            .map(|y| {
                (0..actions.len())
                    .map(|a| {
                        if channel.outputs.get(y) == actions.get(a) {
                            0.0
                        } else {
                            1.0
                        }
                    })
                    .collect()
            })
            .collect()
    } else {
        if decision.loss.len() != ny || decision.loss.iter().any(|row| row.len() != actions.len()) {
            return Err(SufficiencyError::undetermined(
                "loss_shape: 损失矩阵维度与 |𝒴|×|动作| 不一致",
            ));
        }
        for row in &decision.loss {
            for value in row {
                if !value.is_finite() || *value < 0.0 {
                    return Err(SufficiencyError::undetermined(
                        "loss_invalid: 损失必须是非负有限值",
                    ));
                }
            }
        }
        decision.loss.clone()
    };

    // 联合分布 P(y, x) = prior[y] * P(x|y)。
    let mut joint = vec![0.0f64; ny * nx];
    let mut marginal_x = vec![0.0f64; nx];
    for y in 0..ny {
        for x in 0..nx {
            let p = prior[y] * channel.matrix[y * nx + x];
            joint[y * nx + x] = p;
            marginal_x[x] += p;
        }
    }
    let entropy_y = entropy(&prior);
    let mutual_information = joint_mi(&joint, ny, nx);
    let conditional_entropy = entropy_y - mutual_information;

    // 贝叶斯判决代价：对每个 x 选最小后验期望损失。
    let mut bayes_error = 0.0f64;
    for x in 0..nx {
        if marginal_x[x] <= 0.0 {
            continue;
        }
        let mut best = f64::INFINITY;
        for a in 0..actions.len() {
            let mut expected = 0.0;
            for y in 0..ny {
                let posterior = joint[y * nx + x] / marginal_x[x];
                expected += posterior * loss[y][a];
            }
            if expected < best {
                best = expected;
            }
        }
        bayes_error += marginal_x[x] * best;
    }

    // Fano 下界：(H(Y) − I(Y;X) − ln2) / ln|𝒴|。
    let ln2 = std::f64::consts::LN_2;
    let fano_lower_bound = (entropy_y - mutual_information - ln2) / (ny as f64).ln();
    let fano_vacuous = fano_lower_bound <= 0.0;
    Ok(FanoReading {
        schema: SCHEMA_SUFFICIENCY_FANO.into(),
        status: "ready".into(),
        reason: None,
        alphabet_size: ny,
        mutual_information,
        entropy_y,
        conditional_entropy,
        bayes_error,
        fano_lower_bound: Some(fano_lower_bound),
        fano_vacuous: Some(fano_vacuous),
        gaps: Vec::new(),
        provenance: json!({
            "estimator": "fano_and_bayes",
            "source": "declared_inputs",
            "synthetic_only": true,
            "zero_model": true,
        }),
    })
}
