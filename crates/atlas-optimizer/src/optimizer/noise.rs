//! Adam 与 SGD 的有效增益、噪声球半径与预条件后的条件数。

use atlas_formula::Value as FormulaValue;

use crate::OptimizerError;

use super::{eval_scalar, require_positive_eta, require_positive_lambda};

/// Adam 有效增益 `g_eff = η λ / (λ |e| + ε)`。
pub fn adam_effective_gain(
    lambda: f64,
    abs_e: f64,
    eta: f64,
    eps: f64,
) -> Result<f64, OptimizerError> {
    let lambda = require_positive_lambda(lambda)?;
    require_positive_eta(eta)?;
    if abs_e < 0.0 || eps < 0.0 {
        return Err(OptimizerError::undetermined(
            "epsilon_degenerate: |e| 或 ε 为负",
        ));
    }
    if lambda * abs_e + eps == 0.0 {
        return Err(OptimizerError::undetermined(
            "epsilon_degenerate: 分母为零",
        ));
    }
    eval_scalar(
        "opt_adam_effective_gain",
        &[
            FormulaValue::Scalar(lambda),
            FormulaValue::Scalar(abs_e),
            FormulaValue::Scalar(eta),
            FormulaValue::Scalar(eps),
        ],
    )
}

/// Adam 噪声球半径 `max(0, (ηλ − 2ε)/(2λ))`。
pub fn adam_noise_ball_radius(
    eta: f64,
    lambda: f64,
    eps: f64,
) -> Result<f64, OptimizerError> {
    let lambda = require_positive_lambda(lambda)?;
    require_positive_eta(eta)?;
    eval_scalar(
        "opt_adam_noise_ball",
        &[
            FormulaValue::Scalar(eta),
            FormulaValue::Scalar(lambda),
            FormulaValue::Scalar(eps),
        ],
    )
}

/// Adam 原点局部稳定条件 `ηλ/ε < 2`。
pub fn adam_origin_stable(eta: f64, lambda: f64, eps: f64) -> Result<bool, OptimizerError> {
    let lambda = require_positive_lambda(lambda)?;
    require_positive_eta(eta)?;
    if eps <= 0.0 {
        return Err(OptimizerError::undetermined(
            "epsilon_degenerate: ε ≤ 0 ⇒ 原点条件不可判",
        ));
    }
    let ratio = eval_scalar(
        "opt_adam_stability_ratio",
        &[
            FormulaValue::Scalar(eta),
            FormulaValue::Scalar(lambda),
            FormulaValue::Scalar(eps),
        ],
    )?;
    Ok(ratio < 2.0)
}

/// 预条件后的有效条件数 `max g_eff / min g_eff`。
pub fn adam_effective_condition_number(
    lambdas: &[f64],
    abs_e: f64,
    eta: f64,
    eps: f64,
) -> Result<f64, OptimizerError> {
    if lambdas.is_empty() {
        return Err(OptimizerError::undetermined(
            "degenerate_polynomial: 谱为空",
        ));
    }
    let mut gmin = f64::INFINITY;
    let mut gmax = f64::NEG_INFINITY;
    for &l in lambdas {
        let g = adam_effective_gain(l, abs_e, eta, eps)?;
        if g < gmin {
            gmin = g;
        }
        if g > gmax {
            gmax = g;
        }
    }
    Ok(gmax / gmin)
}

/// SGD 平稳 RMS `σ·sqrt(η/(λ(2 − ηλ)))`（定义域 `ηλ < 2`）。
pub fn sgd_stationary_rms(lambda: f64, eta: f64, sigma: f64) -> Result<f64, OptimizerError> {
    let lambda = require_positive_lambda(lambda)?;
    require_positive_eta(eta)?;
    if sigma < 0.0 {
        return Err(OptimizerError::undetermined(format!(
            "non_positive_curvature: σ={sigma} < 0"
        )));
    }
    let denom = 2.0 - eta * lambda;
    if denom <= 0.0 {
        return Err(OptimizerError::undetermined(format!(
            "mean_square_unstable: ηλ={} ≥ 2 ⇒ 地板公式发散",
            eta * lambda
        )));
    }
    eval_scalar(
        "opt_sgd_stationary_rms",
        &[
            FormulaValue::Scalar(lambda),
            FormulaValue::Scalar(eta),
            FormulaValue::Scalar(sigma),
        ],
    )
}

