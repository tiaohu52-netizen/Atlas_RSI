use std::collections::BTreeMap;

use crate::rsi::tasks::Rng;

use super::contract::{
    EmergenceRequest, FormulaCandidate, ScalingConclusion, ScaleObservation,
};

fn points(
    observations: &[ScaleObservation],
    family: &str,
    target: &str,
    split: &str,
) -> Vec<(f64, f64)> {
    observations
        .iter()
        .filter(|observation| {
            observation.family == family && observation.split == split
        })
        .filter_map(|observation| {
            observation
                .metrics
                .get(target)
                .copied()
                .flatten()
                .filter(|value| value.is_finite())
                .map(|value| (observation.parameters as f64, value))
        })
        .collect()
}

pub(super) fn linear_fit(samples: &[(f64, f64)]) -> Option<(f64, f64)> {
    if samples.len() < 2 {
        return None;
    }
    let n = samples.len() as f64;
    let mean_x = samples.iter().map(|(x, _)| *x).sum::<f64>() / n;
    let mean_y = samples.iter().map(|(_, y)| *y).sum::<f64>() / n;
    let sxx = samples.iter().map(|(x, _)| (x - mean_x).powi(2)).sum::<f64>();
    if sxx <= 0.0 || !sxx.is_finite() {
        return None;
    }
    let sxy = samples
        .iter()
        .map(|(x, y)| (x - mean_x) * (y - mean_y))
        .sum::<f64>();
    let slope = sxy / sxx;
    let intercept = mean_y - slope * mean_x;
    (slope.is_finite() && intercept.is_finite()).then_some((intercept, slope))
}

fn rmse(model: &dyn Fn(f64) -> Option<f64>, samples: &[(f64, f64)]) -> Option<f64> {
    if samples.is_empty() {
        return None;
    }
    let mut total = 0.0;
    for &(x, y) in samples {
        let prediction = model(x)?;
        if !prediction.is_finite() {
            return None;
        }
        total += (prediction - y).powi(2);
    }
    Some((total / samples.len() as f64).sqrt())
}

/// 由公式 id + 系数直接求值（供 bootstrap 重采样复用，不重建闭包）。
fn evaluate_formula(id: &str, coefficients: &BTreeMap<String, f64>, x: f64) -> Option<f64> {
    match id {
        "constant" => coefficients.get("c").copied(),
        "linear" => Some(coefficients.get("intercept")? + coefficients.get("slope")? * x),
        "log_linear" => Some(coefficients.get("intercept")? + coefficients.get("slope")? * x.ln()),
        "inverse_sqrt" => Some(coefficients.get("intercept")? + coefficients.get("slope")? / x.sqrt()),
        "power_law" => Some(coefficients.get("c")? * x.powf(*coefficients.get("alpha")?)),
        _ => None,
    }
}

fn rmse_points(id: &str, coefficients: &BTreeMap<String, f64>, samples: &[(f64, f64)]) -> Option<f64> {
    if samples.is_empty() {
        return None;
    }
    let mut total = 0.0;
    for &(x, y) in samples {
        let prediction = evaluate_formula(id, coefficients, x)?;
        if !prediction.is_finite() {
            return None;
        }
        total += (prediction - y).powi(2);
    }
    Some((total / samples.len() as f64).sqrt())
}

/// sealed gain 的 bootstrap 95% CI：对 sealed 观测点有放回重采样 B 次，每次重算
/// selected/constant 的 RMSE 与 gain，取 2.5/97.5 百分位（线性插值）。确定性派生种子。
/// CI 低界>0 表示「击败常数零模型」的泛化增益可靠为正，而非单点噪声。
fn bootstrap_gain_ci(
    seed: u64,
    selected_id: &str,
    selected_coef: &BTreeMap<String, f64>,
    constant_coef: &BTreeMap<String, f64>,
    sealed: &[(f64, f64)],
    resamples: u64,
) -> (Option<f64>, Option<f64>) {
    if sealed.len() < 2 {
        return (None, None);
    }
    let mut rng = Rng::new(seed ^ 0xB007_5EED);
    let n = sealed.len();
    let mut gains: Vec<f64> = Vec::with_capacity(resamples as usize);
    let mut sample: Vec<(f64, f64)> = Vec::with_capacity(n);
    for _ in 0..resamples {
        sample.clear();
        for _ in 0..n {
            let idx = (rng.next() % n as u64) as usize;
            sample.push(sealed[idx]);
        }
        if let (Some(sel), Some(nul)) = (
            rmse_points(selected_id, selected_coef, &sample),
            rmse_points("constant", constant_coef, &sample),
        ) {
            if nul > 0.0 {
                let gain = 1.0 - sel / nul;
                if gain.is_finite() {
                    gains.push(gain);
                }
            }
        }
    }
    if gains.len() < 20 {
        return (None, None);
    }
    gains.sort_by(|left, right| left.total_cmp(right));
    let percentile = |q: f64| {
        let pos = q * (gains.len() - 1) as f64;
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let frac = pos - lo as f64;
        gains[lo] * (1.0 - frac) + gains[hi] * frac
    };
    (Some(percentile(0.025)), Some(percentile(0.975)))
}

fn fit_candidate(
    id: &str,
    calibration: &[(f64, f64)],
    dev: &[(f64, f64)],
    sealed: &[(f64, f64)],
) -> FormulaCandidate {
    let mut coefficients = BTreeMap::new();
    let mut invalid_reason = None;
    let model: Box<dyn Fn(f64) -> Option<f64>> = match id {
        "constant" => {
            if calibration.is_empty() {
                invalid_reason = Some("calibration 没有有限观测".into());
                Box::new(|_| None)
            } else {
                let mean = calibration.iter().map(|(_, y)| *y).sum::<f64>()
                    / calibration.len() as f64;
                coefficients.insert("c".into(), mean);
                Box::new(move |_| Some(mean))
            }
        }
        "linear" | "log_linear" | "inverse_sqrt" => {
            let transformed: Vec<(f64, f64)> = calibration
                .iter()
                .map(|&(x, y)| {
                    (
                        match id {
                            "linear" => x,
                            "log_linear" => x.ln(),
                            _ => 1.0 / x.sqrt(),
                        },
                        y,
                    )
                })
                .collect();
            match linear_fit(&transformed) {
                Some((intercept, slope)) => {
                    coefficients.insert("intercept".into(), intercept);
                    coefficients.insert("slope".into(), slope);
                    let kind = id.to_string();
                    Box::new(move |x| {
                        let transformed = match kind.as_str() {
                            "linear" => x,
                            "log_linear" => x.ln(),
                            _ => 1.0 / x.sqrt(),
                        };
                        Some(intercept + slope * transformed)
                    })
                }
                None => {
                    invalid_reason = Some("线性化最小二乘不可解".into());
                    Box::new(|_| None)
                }
            }
        }
        "power_law" => {
            if calibration.iter().any(|(_, y)| *y <= 0.0) {
                invalid_reason = Some("power_law 要求 calibration 目标全部为正".into());
                Box::new(|_| None)
            } else {
                let transformed: Vec<(f64, f64)> = calibration
                    .iter()
                    .map(|&(x, y)| (x.ln(), y.ln()))
                    .collect();
                match linear_fit(&transformed) {
                    Some((intercept, exponent)) => {
                        let scale = intercept.exp();
                        coefficients.insert("c".into(), scale);
                        coefficients.insert("alpha".into(), exponent);
                        Box::new(move |x| Some(scale * x.powf(exponent)))
                    }
                    None => {
                        invalid_reason = Some("log-log 最小二乘不可解".into());
                        Box::new(|_| None)
                    }
                }
            }
        }
        _ => {
            invalid_reason = Some(format!("未知候选公式 `{id}`"));
            Box::new(|_| None)
        }
    };
    let dev_rmse = if invalid_reason.is_none() {
        rmse(&model, dev)
    } else {
        None
    };
    let sealed_rmse = if invalid_reason.is_none() {
        rmse(&model, sealed)
    } else {
        None
    };
    FormulaCandidate {
        id: id.into(),
        coefficients,
        calibration_points: calibration.len(),
        dev_rmse,
        sealed_rmse,
        invalid_reason,
    }
}

fn formula_text(candidate: &FormulaCandidate) -> String {
    let c = candidate.coefficients.get("c").copied();
    let intercept = candidate.coefficients.get("intercept").copied();
    let slope = candidate.coefficients.get("slope").copied();
    match candidate.id.as_str() {
        "constant" => format!("y = {:.10e}", c.unwrap_or(f64::NAN)),
        "linear" => format!(
            "y = {:.10e} + {:.10e} * N",
            intercept.unwrap_or(f64::NAN),
            slope.unwrap_or(f64::NAN)
        ),
        "log_linear" => format!(
            "y = {:.10e} + {:.10e} * ln(N)",
            intercept.unwrap_or(f64::NAN),
            slope.unwrap_or(f64::NAN)
        ),
        "inverse_sqrt" => format!(
            "y = {:.10e} + {:.10e} / sqrt(N)",
            intercept.unwrap_or(f64::NAN),
            slope.unwrap_or(f64::NAN)
        ),
        "power_law" => format!(
            "y = {:.10e} * N^({:.10e})",
            c.unwrap_or(f64::NAN),
            candidate.coefficients.get("alpha").copied().unwrap_or(f64::NAN)
        ),
        _ => "invalid".into(),
    }
}

pub(super) fn conclude(
    request: &EmergenceRequest,
    observations: &[ScaleObservation],
    family: &str,
    target: &str,
) -> ScalingConclusion {
    let calibration = points(observations, family, target, "calibration");
    let dev = points(observations, family, target, "dev");
    let sealed = points(observations, family, target, "sealed");
    let mut candidates: Vec<FormulaCandidate> = [
        "constant",
        "linear",
        "log_linear",
        "inverse_sqrt",
        "power_law",
    ]
    .iter()
    .map(|id| fit_candidate(id, &calibration, &dev, &sealed))
    .collect();
    candidates.sort_by(|left, right| {
        left.dev_rmse
            .unwrap_or(f64::INFINITY)
            .total_cmp(&right.dev_rmse.unwrap_or(f64::INFINITY))
            .then(left.id.cmp(&right.id))
    });
    let selected = candidates[0].clone();
    let constant = candidates
        .iter()
        .find(|candidate| candidate.id == "constant")
        .cloned();
    let constant_sealed_rmse = constant.as_ref().and_then(|candidate| candidate.sealed_rmse);
    let constant_coef = constant
        .map(|candidate| candidate.coefficients)
        .unwrap_or_default();
    let sealed_gain = match (selected.sealed_rmse, constant_sealed_rmse) {
        (Some(selected), Some(null)) if null > 0.0 => Some(1.0 - selected / null),
        _ => None,
    };
    let (ci_low, ci_high, bootstrap_resamples) = if request.bootstrap_ci {
        let (low, high) = bootstrap_gain_ci(
            request.seed,
            &selected.id,
            &selected.coefficients,
            &constant_coef,
            &sealed,
            200,
        );
        (low, high, Some(200u64))
    } else {
        (None, None, None)
    };
    let status = if selected.id == "constant" {
        "no_nonconstant_formula"
    } else if selected.dev_rmse.is_none() || selected.sealed_rmse.is_none() {
        "undetermined"
    } else if sealed_gain.is_some_and(|gain| gain >= request.min_sealed_gain) {
        "accepted_held_out_scaling"
    } else {
        "refuted"
    };
    let formula = formula_text(&selected);
    let statement = format!(
        "family={family}, target={target}, calibration_widths={:?}, dev_widths={:?}, sealed_widths={:?}: {}; status={status}; sealed_gain={:?}",
        request.calibration_widths, request.dev_widths, request.sealed_widths, formula, sealed_gain
    );
    ScalingConclusion {
        family: family.into(),
        target: target.into(),
        selected_id: selected.id.clone(),
        formula,
        dev_rmse: selected.dev_rmse,
        sealed_rmse: selected.sealed_rmse,
        constant_sealed_rmse,
        sealed_gain,
        sealed_gain_ci_low: ci_low,
        sealed_gain_ci_high: ci_high,
        bootstrap_resamples,
        status: status.into(),
        statement,
        candidates,
    }
}
