//! Explicit-input empirical scaling estimator. Outputs are descriptive estimates only.
use crate::curve::ols_weighted_values;
use crate::schema::{
    ScalingEstimate, ScalingInput, ScalingModel, ScalingPredictionStatus, ScalingStatus,
    SCHEMA_SCALING_ESTIMATE, SCHEMA_SCALING_INPUT,
};

fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> (usize, Vec<Option<f64>>) {
    let n = b.len();
    let mut pivot_row = 0;
    for col in 0..n {
        let best = (pivot_row..n).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()));
        let Some(best) = best else { continue };
        if a[best][col].abs() <= 1e-10 { continue; }
        a.swap(pivot_row, best);
        b.swap(pivot_row, best);
        let pivot = a[pivot_row][col];
        for j in col..n { a[pivot_row][j] /= pivot; }
        b[pivot_row] /= pivot;
        for i in 0..n {
            if i == pivot_row { continue; }
            let factor = a[i][col];
            for j in col..n { a[i][j] -= factor * a[pivot_row][j]; }
            b[i] -= factor * b[pivot_row];
        }
        pivot_row += 1;
        if pivot_row == n { break; }
    }
    let mut result = vec![None; n];
    for i in 0..pivot_row { result[i] = Some(b[i]); }
    (pivot_row, result)
}

/// Fit a log-linearized empirical scaling model to caller-supplied observations.
pub fn estimate(input: &ScalingInput) -> ScalingEstimate {
    let axes = input.axes.len();
    let expected_axes = match input.model { ScalingModel::SingleAxisPower => 1, ScalingModel::MultiAxisPower => axes };
    if input.schema != SCHEMA_SCALING_INPUT
        || axes == 0
        || (matches!(input.model, ScalingModel::SingleAxisPower) && axes != 1)
        || input.target_scales.len() != axes
        || input.threshold.is_some_and(|x| !x.is_finite())
        || input.budget.is_some_and(|x| !x.is_finite() || x < 0.0)
        || input.confidence_z.is_some_and(|x| !x.is_finite() || x <= 0.0)
    {
        return ScalingEstimate { schema: SCHEMA_SCALING_ESTIMATE.into(), status: ScalingStatus::InvalidInput, n_observations: input.observations.len(), n_used: 0, rank: 0, intercept: None, exponents: None, predicted_value: None, confidence_interval: None, prediction_status: None, threshold_met: None, budget: input.budget, empirical_only: true };
    }
    let mut rows = Vec::new();
    let mut invalid = false;
    for obs in &input.observations {
        if obs.scales.len() != axes || !obs.weight.is_finite() || obs.weight <= 0.0 { invalid = true; continue; }
        let Some(y) = obs.value else { continue };
        if !y.is_finite() || y <= 0.0 { invalid = true; continue; }
        let scales: Option<Vec<f64>> = obs.scales.iter().map(|x| *x).collect();
        let Some(scales) = scales else { continue };
        if scales.iter().any(|x| !x.is_finite() || *x <= 0.0) { invalid = true; continue; }
        let mut features = vec![1.0];
        features.extend(scales.iter().map(|x| x.ln()));
        rows.push((features, y.ln(), obs.weight));
    }
    let n_params = expected_axes + 1;
    let mut status = if rows.len() < n_params { ScalingStatus::Insufficient } else { ScalingStatus::Fit };
    let mut rank = 0;
    let mut beta = vec![None; n_params];
    if rows.len() >= n_params && matches!(input.model, ScalingModel::SingleAxisPower) {
        let values: Vec<(f64, f64, f64)> = rows.iter().map(|r| (r.0[1], r.1, r.2)).collect();
        if let Some((a, slope)) = ols_weighted_values(&values) {
            rank = 2;
            beta = vec![Some(a), Some(slope)];
        } else {
            status = ScalingStatus::RankDeficient;
        }
    } else if rows.len() >= n_params {
        let mut gram = vec![vec![0.0; n_params]; n_params];
        let mut rhs = vec![0.0; n_params];
        for (x, y, w) in &rows {
            for i in 0..n_params {
                rhs[i] += w * x[i] * y;
                for j in 0..n_params { gram[i][j] += w * x[i] * x[j]; }
            }
        }
        (rank, beta) = solve(gram, rhs);
        if rank < n_params { status = ScalingStatus::RankDeficient; }
    }
    if invalid && status == ScalingStatus::Fit { status = ScalingStatus::InvalidInput; }
    if status != ScalingStatus::Fit {
        return ScalingEstimate { schema: SCHEMA_SCALING_ESTIMATE.into(), status, n_observations: input.observations.len(), n_used: rows.len(), rank, intercept: None, exponents: None, predicted_value: None, confidence_interval: None, prediction_status: None, threshold_met: None, budget: input.budget, empirical_only: true };
    }
    let coeff: Vec<f64> = beta.into_iter().map(Option::unwrap).collect();
    let intercept = coeff[0];
    let exponents = coeff[1..].to_vec();
    let target_valid = input.target_scales.len() == axes && input.target_scales.iter().all(|x| x.is_finite() && *x > 0.0);
    if !target_valid {
        return ScalingEstimate { schema: SCHEMA_SCALING_ESTIMATE.into(), status: ScalingStatus::InvalidInput, n_observations: input.observations.len(), n_used: rows.len(), rank, intercept: Some(intercept), exponents: Some(exponents), predicted_value: None, confidence_interval: None, prediction_status: None, threshold_met: None, budget: input.budget, empirical_only: true };
    }
    let mut predicted = None;
    let mut prediction_status = None;
    let mut interval = None;
    if target_valid {
        let target = &input.target_scales;
        let yhat_log = intercept + exponents.iter().zip(target).map(|(e, x)| e * x.ln()).sum::<f64>();
        let yhat = yhat_log.exp();
        if yhat.is_finite() {
            predicted = Some(yhat);
            let extrapolated = (0..axes).any(|axis| {
                let lo = rows.iter().map(|r| r.0[axis + 1]).fold(f64::INFINITY, f64::min).exp();
                let hi = rows.iter().map(|r| r.0[axis + 1]).fold(f64::NEG_INFINITY, f64::max).exp();
                target[axis] < lo || target[axis] > hi
            });
            prediction_status = Some(if extrapolated { ScalingPredictionStatus::Extrapolated } else { ScalingPredictionStatus::WithinObservedRange });
            if let Some(z) = input.confidence_z.filter(|z| z.is_finite() && *z > 0.0) {
                let sw: f64 = rows.iter().map(|r| r.2).sum();
                let sse: f64 = rows.iter().map(|r| {
                    let fit = intercept + exponents.iter().zip(&r.0[1..]).map(|(e, x)| e * x).sum::<f64>();
                    r.2 * (r.1 - fit).powi(2)
                }).sum();
                if rows.len() > n_params && sw > n_params as f64 {
                    let se_log = (sse / (sw - n_params as f64)).sqrt();
                    // 杠杆项 h = x_tᵀ (XᵀWX)⁻¹ x_t。预测区间必须带 1+h；
                    // 只乘 se 等价于把新点当作均值响应，区间会系统性偏窄。
                    let mut gram = vec![vec![0.0; n_params]; n_params];
                    for (x, _, w) in &rows {
                        for i in 0..n_params {
                            for j in 0..n_params {
                                gram[i][j] += w * x[i] * x[j];
                            }
                        }
                    }
                    let x_target: Vec<f64> = std::iter::once(1.0)
                        .chain(target.iter().map(|x| x.ln()))
                        .collect();
                    let (gram_rank, solution) = solve(gram, x_target.clone());
                    if gram_rank == n_params {
                        let coefficients: Vec<f64> = solution
                            .into_iter()
                            .map(Option::unwrap)
                            .collect();
                        let leverage: f64 = x_target
                            .iter()
                            .zip(coefficients.iter())
                            .map(|(x, c)| x * c)
                            .sum();
                        if leverage.is_finite() && leverage >= 0.0 {
                            let se_pred = se_log * (1.0 + leverage).sqrt();
                            interval = Some([
                                (yhat_log - z * se_pred).exp(),
                                (yhat_log + z * se_pred).exp(),
                            ]);
                        }
                    }
                }
            }
        }
    }
    let threshold_met = input.threshold.zip(predicted).map(|(t, y)| y <= t);
    ScalingEstimate { schema: SCHEMA_SCALING_ESTIMATE.into(), status, n_observations: input.observations.len(), n_used: rows.len(), rank, intercept: Some(intercept), exponents: Some(exponents), predicted_value: predicted, confidence_interval: interval, prediction_status, threshold_met, budget: input.budget, empirical_only: true }
}

#[cfg(test)]
mod tests;
