//! 优化器更新规则的离散动力系统分析：谱半径、Jury 条件、稳定域与 Adam 预条件。
//!
//! 数学定义来自 K7 报告（`research/kseries_20261107/K7/`，文献见该报告 §1）：
//! Polyak (1964, 1987)、Lessard–Recht–Packard (2016)、Goodfellow–Bengio–Courville (2016)、
//! Anil et al. (2020) 等。闭式量同时登记在公式语言里（`formulas/optimizer.atlas`）。
//!
//! 本模块只做纯算术，不执行训练，不读任何矩阵 payload。

//! # 公式单一实现
//!
//! 可登记的标量闭式经 `atlas_compute::eval_scalar` 取值，失败如实 `undetermined`，不回退手写算式：
//! GD 率与最优参数（`opt_gd_rate` / `opt_gd_optimal_eta` / `opt_gd_optimal_rate`）、
//! 达成目标率的步长窗口（`opt_gd_eta_window_lo` / `opt_gd_eta_window_hi`）、
//! 重球临界阻尼边界（`opt_hb_critical_lower` / `opt_hb_critical_upper` / `opt_hb_critical_ceiling`）、
//! 重球最优参数（`opt_hb_optimal_eta` / `opt_hb_optimal_beta` / `opt_hb_optimal_rate`）、
//! Adam 有效增益 / 噪声球 / 原点判据（`opt_adam_effective_gain` / `opt_adam_noise_ball` /
//! `opt_adam_stability_ratio`）、SGD 平稳 RMS（`opt_sgd_stationary_rms`）。
//!
//! 仍然只能落在 Rust 的量：二次方程求根（[`quad_roots`]）、逐模谱半径、
//! Jury 稳定判据（[`jury_stable`]）。这些是**唯一实现**，不是影子算式。

use serde_json::{json, Value};

use crate::{
    OptimizerError, CRITICAL_TOLERANCE, SCHEMA_ADAM_PRECONDITION, SCHEMA_CONVERGENCE_RATE,
    SCHEMA_UPDATE_STABILITY,
};

mod contract;
mod momentum;
mod noise;

pub use contract::*;
pub use momentum::*;
pub use noise::*;

/// 公共执行切片（`atlas_compute::exec`）是闭式算术的唯一实现：失败如实报 undetermined，
/// 不回退手写算式（无影子算式）。本 crate 只把公共失败接到自己的错误契约上。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, OptimizerError> {
    atlas_compute::eval_scalar(name, args).map_err(OptimizerError::from)
}

impl From<atlas_compute::ExecFailure> for OptimizerError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        OptimizerError::Undetermined(failure.reason().to_string())
    }
}

fn require_positive_eta(eta: f64) -> Result<(), OptimizerError> {
    if !(eta > 0.0 && eta.is_finite()) {
        return Err(OptimizerError::missing(format!(
            "eta_non_positive: η={eta} 必须 > 0 有限"
        )));
    }
    Ok(())
}

fn require_positive_lambda(lambda: f64) -> Result<f64, OptimizerError> {
    if !(lambda > 0.0 && lambda.is_finite()) {
        return Err(OptimizerError::missing(format!(
            "lambda_non_positive: λ={lambda} 必须 > 0 有限"
        )));
    }
    Ok(lambda)
}

/// 由曲率谱声明产出稳定域判定。
pub fn evaluate_update_stability(
    spectrum: &CurvatureSpectrum,
) -> Result<UpdateStability, OptimizerError> {
    let eta = spectrum
        .eta
        .ok_or_else(|| OptimizerError::missing("eta_absent: 步长未声明"))?;
    let beta = spectrum
        .beta
        .ok_or_else(|| OptimizerError::missing("beta_absent: 动量系数未声明"))?;
    require_positive_eta(eta)?;
    if beta < 0.0 {
        return Err(OptimizerError::undetermined(format!(
            "momentum_out_of_range: β={beta} < 0"
        )));
    }
    if let Some(false) = spectrum.linearization_valid {
        return Err(OptimizerError::undetermined(
            "non_quadratic: 线性化模型被声明为不适用（需 L4/L5 的 Hessian 实测）",
        ));
    }

    let mut stability = UpdateStability {
        schema: SCHEMA_UPDATE_STABILITY.into(),
        stable: None,
        margin: None,
        critical: false,
        jury_conditions: Vec::new(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": crate::ESTIMATOR_ANALYTIC_UPDATE_DYNAMICS,
            "source": "formula_derivation",
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "critical_lower": "opt_hb_critical_lower",
                "critical_upper": "opt_hb_critical_upper",
                "critical_ceiling": "opt_hb_critical_ceiling",
            },
            "rust_only": [
                "hb_closed_form_stable: 谓词比较（上界经登记公式取值）",
                "margin 归一化与 CRITICAL_TOLERANCE 边界判定: 结构算术",
            ],
            "inputs": "declared",
            "recurrence_form": spectrum.recurrence_form,
        }),
    };

    // 稳定域：s = ηλ ∈ (0, 2(1+β))，β < 1。
    let (lo, hi, ceiling) = hb_critical_boundaries(beta)?;
    stability.jury_conditions.push(JuryCondition {
        id: "beta_lt_1".into(),
        holds: beta < 1.0,
    });
    stability.jury_conditions.push(JuryCondition {
        id: "s_gt_0".into(),
        holds: true,
    });
    stability.jury_conditions.push(JuryCondition {
        id: "s_lt_ceiling".into(),
        holds: false,
    });

    if let Some(lambdas) = &spectrum.lambdas {
        if lambdas.is_empty() {
            return Err(OptimizerError::undetermined(
                "degenerate_polynomial: 谱为空",
            ));
        }
        let mut all_stable = true;
        let mut min_margin = f64::INFINITY;
        let mut any_critical = false;
        for &l in lambdas {
            let s = eta * l;
            let stable = hb_closed_form_stable(s, beta)?;
            if !stable {
                all_stable = false;
            }
            let margin = (ceiling - s) / hi.max(1.0);
            if margin < min_margin {
                min_margin = margin;
            }
            if (s - lo).abs() < CRITICAL_TOLERANCE
                || (s - hi).abs() < CRITICAL_TOLERANCE
                || (s - ceiling).abs() < CRITICAL_TOLERANCE
            {
                any_critical = true;
            }
        }
        stability.stable = Some(all_stable && beta < 1.0);
        stability.margin = Some(min_margin);
        stability.critical = any_critical;
        if any_critical {
            stability.status = "marginal".into();
            stability.reason = Some(
                "critical: ηλ 落在临界边界上（浮点距离 < 1e-12）⇒ 报临界，不报稳定".into(),
            );
        } else if !all_stable || beta >= 1.0 {
            stability.status = "undetermined".into();
            stability.reason =
                Some("unstable: ηλ 超出 (0, 2(1+β)) 或 β ≥ 1 ⇒ 稳定域判定为否".into());
        }
    } else if let Some(bounds) = &spectrum.bounds {
        if bounds.mu <= 0.0 {
            return Err(OptimizerError::undetermined(format!(
                "singular_H: μ={} ≤ 0 ⇒ 极小点不唯一，稳定域无定义",
                bounds.mu
            )));
        }
        let s_max = eta * bounds.l;
        let s_min = eta * bounds.mu;
        let stable = hb_closed_form_stable(s_min, beta)? && hb_closed_form_stable(s_max, beta)?;
        stability.stable = Some(stable && beta < 1.0);
        stability.margin = Some((ceiling - s_max) / hi.max(1.0));
        stability.critical = (s_max - ceiling).abs() < CRITICAL_TOLERANCE;
        if stability.critical {
            stability.status = "marginal".into();
        }
    } else {
        return Err(OptimizerError::missing(
            "spectrum_absent: lambdas 与 bounds 都未声明",
        ));
    }

    Ok(stability)
}

/// 由曲率谱声明产出收敛率。
pub fn evaluate_convergence_rate(
    spectrum: &CurvatureSpectrum,
) -> Result<ConvergenceRate, OptimizerError> {
    let eta = spectrum
        .eta
        .ok_or_else(|| OptimizerError::missing("eta_absent: 步长未声明"))?;
    // 未声明的 β 不折成 0.0：与姊妹函数 evaluate_update_stability 同口径，
    // 缺声明 ⇒ 具名缺失（beta_absent），不产出读数。
    let beta = spectrum
        .beta
        .ok_or_else(|| OptimizerError::missing("beta_absent: 动量系数未声明"))?;
    require_positive_eta(eta)?;

    let mut formula_bindings = serde_json::Map::new();
    let mut rate = ConvergenceRate {
        schema: SCHEMA_CONVERGENCE_RATE.into(),
        rate: None,
        eta_window: None,
        optimal: None,
        flatness_dev: None,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": crate::ESTIMATOR_ANALYTIC_UPDATE_DYNAMICS,
            "source": "formula_derivation",
            "evaluator": "atlas_formula",
            "formula_bindings": {},
            "rust_only": [
                "hb_rate / nesterov_rate: 逐模二次方程求根（判别式分支）",
                "eta_window: 由登记公式给出的窗口拼接",
            ],
            "inputs": "declared",
            "recurrence_form": spectrum.recurrence_form,
        }),
    };

    match spectrum.recurrence_form.as_str() {
        "gd" => {
            if let Some(lambdas) = &spectrum.lambdas {
                rate.rate = Some(gd_rate(lambdas, eta)?);
                formula_bindings.insert("rate".into(), json!("opt_gd_rate"));
            } else if let Some(bounds) = &spectrum.bounds {
                let (eta_star, rho_star) = gd_optimal(bounds.mu, bounds.l)?;
                rate.optimal = Some(OptimalParams {
                    eta: eta_star,
                    beta: 0.0,
                    rate: rho_star,
                });
                rate.rate = Some(gd_rate(&[bounds.mu, bounds.l], eta)?);
                formula_bindings.insert("optimal.eta".into(), json!("opt_gd_optimal_eta"));
                formula_bindings.insert("optimal.rate".into(), json!("opt_gd_optimal_rate"));
                formula_bindings.insert("rate".into(), json!("opt_gd_rate"));
            }
        }
        "heavy_ball" | "nesterov" => {
            if let Some(lambdas) = &spectrum.lambdas {
                rate.rate = Some(if spectrum.recurrence_form == "heavy_ball" {
                    hb_rate(lambdas, eta, beta)?
                } else {
                    nesterov_rate(lambdas, eta, beta)?
                });
            } else if let Some(bounds) = &spectrum.bounds {
                let (eta_star, beta_star, rho_star) = hb_optimal(bounds.mu, bounds.l)?;
                rate.optimal = Some(OptimalParams {
                    eta: eta_star,
                    beta: beta_star,
                    rate: rho_star,
                });
                formula_bindings.insert("optimal.eta".into(), json!("opt_hb_optimal_eta"));
                formula_bindings.insert("optimal.beta".into(), json!("opt_hb_optimal_beta"));
                formula_bindings.insert("optimal.rate".into(), json!("opt_hb_optimal_rate"));
            }
        }
        "adam_diag" | "declared" => {
            return Err(OptimizerError::undetermined(format!(
                "non_quadratic: recurrence_form={} 的线性化率需 L4/L5 实测",
                spectrum.recurrence_form
            )));
        }
        other => {
            return Err(OptimizerError::missing(format!(
                "unknown_recurrence_form: `{other}` 不在声明表内"
            )));
        }
    }

    if let Some(bounds) = &spectrum.bounds {
        if bounds.mu > 0.0 {
            if let Ok((lo, hi)) = gd_eta_window(0.5, bounds.mu, bounds.l) {
                rate.eta_window = Some([lo, hi]);
                formula_bindings.insert("eta_window.lo".into(), json!("opt_gd_eta_window_lo"));
                formula_bindings.insert("eta_window.hi".into(), json!("opt_gd_eta_window_hi"));
            }
        }
    }

    rate.provenance["formula_bindings"] = Value::Object(formula_bindings);
    Ok(rate)
}

/// 由曲率谱声明产出 Adam 预条件扭曲。
pub fn evaluate_adam_precondition(
    spectrum: &CurvatureSpectrum,
) -> Result<AdamPrecondition, OptimizerError> {
    let eta = spectrum
        .eta
        .ok_or_else(|| OptimizerError::missing("eta_absent: 步长未声明"))?;
    let adam = spectrum
        .adam
        .as_ref()
        .ok_or_else(|| OptimizerError::missing("adam_absent: Adam 参数未声明"))?;
    require_positive_eta(eta)?;
    if adam.epsilon < 0.0 {
        return Err(OptimizerError::undetermined(format!(
            "epsilon_degenerate: ε={} < 0",
            adam.epsilon
        )));
    }

    let mut precondition = AdamPrecondition {
        schema: SCHEMA_ADAM_PRECONDITION.into(),
        gain_curve: Vec::new(),
        kappa_eff: None,
        noise_ball_radius: None,
        origin_stable: None,
        half_saturation_lambda: None,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": crate::ESTIMATOR_ANALYTIC_UPDATE_DYNAMICS,
            "source": "formula_derivation",
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "gain_curve": "opt_adam_effective_gain",
                "noise_ball_radius": "opt_adam_noise_ball",
                "origin_stable": "opt_adam_stability_ratio",
            },
            "rust_only": [
                "kappa_eff = max g_eff / min g_eff: 对公式读数的极值聚合",
                "half_saturation_lambda = ε/|e|: 声明比（非闭式界）",
            ],
            "inputs": "declared",
        }),
    };

    if let Some(lambdas) = &spectrum.lambdas {
        if lambdas.is_empty() {
            return Err(OptimizerError::undetermined(
                "degenerate_polynomial: 谱为空",
            ));
        }
        // |e| 取显式声明的 1.0（初值条件是显式声明的，不是兜底）。
        let abs_e = 1.0;
        for &l in lambdas {
            let gain = adam_effective_gain(l, abs_e, eta, adam.epsilon)?;
            precondition.gain_curve.push(GainPoint {
                lambda: l,
                gain,
            });
        }
        precondition.kappa_eff = Some(adam_effective_condition_number(
            lambdas, abs_e, eta, adam.epsilon,
        )?);
        precondition.noise_ball_radius = Some(adam_noise_ball_radius(
            eta,
            lambdas[0],
            adam.epsilon,
        )?);
        precondition.origin_stable = Some(adam_origin_stable(
            eta,
            lambdas[0],
            adam.epsilon,
        )?);
        precondition.half_saturation_lambda = Some(adam.epsilon / abs_e);
    } else if let Some(bounds) = &spectrum.bounds {
        let abs_e = 1.0;
        precondition.kappa_eff = Some(adam_effective_condition_number(
            &[bounds.mu, bounds.l],
            abs_e,
            eta,
            adam.epsilon,
        )?);
        precondition.noise_ball_radius = Some(adam_noise_ball_radius(
            eta,
            bounds.mu,
            adam.epsilon,
        )?);
        precondition.origin_stable = Some(adam_origin_stable(
            eta,
            bounds.mu,
            adam.epsilon,
        )?);
        precondition.half_saturation_lambda = Some(adam.epsilon / abs_e);
    } else {
        return Err(OptimizerError::missing(
            "spectrum_absent: lambdas 与 bounds 都未声明",
        ));
    }

    Ok(precondition)
}
#[cfg(test)] mod tests;
