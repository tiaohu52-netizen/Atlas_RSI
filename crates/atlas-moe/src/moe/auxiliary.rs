//! aux-loss 与 token 级丢弃的组合算术（未登记项：逐 token 概率平均与联合选择
//! 矩阵计数不是闭式数值公式，公式语言未登记，由本模块单一实现）；均匀路由
//! 参照 `α·k` 是闭式，经公式 `moe_aux_uniform_reference` 取值（公式单一实现）。

use super::{capacity, eval_scalar, CapacityConvention, MoeError};

/// Switch 型 aux-loss 精确值 `α·E·Σ_e f_e·P_e`。
///
/// `f_e = L_e/T`，`P_e = (1/T)Σ_i p_{i,e}`。**不报下界**（`α·k` 只是均匀路由参照）。
/// 逐 token 概率平均是矩阵算术，公式语言未登记，本函数是唯一实现。
pub fn aux_loss(
    loads: &[f64],
    probs: &[Vec<f64>],
    n_tokens: f64,
    n_experts: usize,
    alpha: f64,
) -> Result<f64, MoeError> {
    if loads.len() != n_experts {
        return Err(MoeError::undetermined(format!(
            "loads_length_mismatch: loads 长度 {} ≠ n_experts {n_experts}",
            loads.len()
        )));
    }
    if probs.len() as f64 != n_tokens {
        return Err(MoeError::undetermined(format!(
            "probs_rows_mismatch: probs 行数 {} ≠ T {n_tokens}",
            probs.len()
        )));
    }
    let mut mean_prob = vec![0.0f64; n_experts];
    for row in probs {
        if row.len() != n_experts {
            return Err(MoeError::undetermined(format!(
                "probs_width_mismatch: 某行宽度 {} ≠ n_experts {n_experts}",
                row.len()
            )));
        }
        for (e, &value) in row.iter().enumerate() {
            mean_prob[e] += value;
        }
    }
    let mut acc = 0.0f64;
    for e in 0..n_experts {
        let f_e = loads[e] / n_tokens;
        acc += f_e * (mean_prob[e] / n_tokens);
    }
    Ok(alpha * n_experts as f64 * acc)
}

/// 均匀路由参照 `α·k`（**参照值，不是下界**）：数学定义唯一来源是公式
/// `moe_aux_uniform_reference`，生产路径经求值器取值。
pub fn aux_loss_uniform_reference(top_k: f64, alpha: f64) -> Result<f64, MoeError> {
    eval_scalar(
        "moe_aux_uniform_reference",
        &[
            atlas_formula::Value::Scalar(top_k),
            atlas_formula::Value::Scalar(alpha),
        ],
    )
}

/// token 级丢弃率 `#{i : ∃ e ∈ S_i, L_e > C}/T`（需显式 `selections`）。
pub fn token_level_drop_rate(
    selections: &[Vec<u32>],
    loads: &[f64],
    c: f64,
    convention: CapacityConvention,
    n_tokens: f64,
    top_k: f64,
    n_experts: f64,
) -> Result<f64, MoeError> {
    let capacity = capacity(c, convention, n_tokens, top_k, n_experts)?;
    let mut dropped = 0u32;
    for set in selections {
        if set.iter().any(|&e| {
            e < loads.len() as u32 && loads[e as usize] > capacity
        }) {
            dropped += 1;
        }
    }
    Ok(dropped as f64 / n_tokens)
}

/// 校验负载向量：非负、有限、长度与 `n_experts` 一致。
pub(super) fn validate_loads(loads: &[f64], n_experts: u32) -> Result<(), MoeError> {
    if loads.len() != n_experts as usize {
        return Err(MoeError::undetermined(format!(
            "loads_length_mismatch: loads 长度 {} ≠ n_experts {n_experts}",
            loads.len()
        )));
    }
    for value in loads {
        if !value.is_finite() {
            return Err(MoeError::undetermined(format!(
                "invalid_loads: 非有限值 {value}"
            )));
        }
        if *value < 0.0 {
            return Err(MoeError::undetermined(format!(
                "invalid_loads: 负值 {value}"
            )));
        }
    }
    Ok(())
}


/// 逐行 softmax（数值稳定：减行最大值）。
pub(super) fn softmax_rows(logits: &[Vec<f64>]) -> Vec<Vec<f64>> {
    logits
        .iter()
        .map(|row| {
            let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = row.iter().map(|value| (value - max).exp()).collect();
            let sum: f64 = exps.iter().sum();
            if sum == 0.0 {
                vec![1.0 / row.len() as f64; row.len()]
            } else {
                exps.iter().map(|value| value / sum).collect()
            }
        })
        .collect()
}

