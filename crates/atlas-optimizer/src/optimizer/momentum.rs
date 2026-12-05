//! 一阶与动量法的收敛率：GD / 重球 / Nesterov、二次方程求根与 Jury 稳定判据。

use atlas_formula::Value as FormulaValue;

use crate::OptimizerError;

use super::{eval_scalar, require_positive_eta};

/// 二次方程 `a r² + b r + c = 0` 的根（实部/虚部分开）。
pub fn quad_roots(
    a: f64,
    b: f64,
    c: f64,
) -> Result<((f64, f64), (f64, f64)), OptimizerError> {
    if a == 0.0 {
        return Err(OptimizerError::undetermined(
            "degenerate_polynomial: a = 0（不是二次方程）",
        ));
    }
    let disc = b * b - 4.0 * a * c;
    let denom = 2.0 * a;
    if disc >= 0.0 {
        let sq = disc.sqrt();
        Ok((((-b + sq) / denom, 0.0), ((-b - sq) / denom, 0.0)))
    } else {
        let sq = (-disc).sqrt();
        Ok((((-b) / denom, sq / denom), ((-b) / denom, -sq / denom)))
    }
}

fn hyp(z: (f64, f64)) -> f64 {
    (z.0 * z.0 + z.1 * z.1).sqrt()
}

/// GD 谱半径 `rho_GD = max_i |1 − η λ_i|`。
pub fn gd_rate(lambdas: &[f64], eta: f64) -> Result<f64, OptimizerError> {
    require_positive_eta(eta)?;
    if lambdas.is_empty() {
        return Err(OptimizerError::undetermined(
            "degenerate_polynomial: 谱为空",
        ));
    }
    Ok(lambdas
        .iter()
        .map(|&l| {
            eval_scalar("opt_gd_rate", &[FormulaValue::Scalar(l), FormulaValue::Scalar(eta)])
        })
        .collect::<Result<Vec<f64>, OptimizerError>>()?
        .into_iter()
        .fold(0.0_f64, f64::max))
}

/// 最优 GD 参数 `(eta*, rho*) = (2/(mu+L), (L-mu)/(L+mu))`。
pub fn gd_optimal(mu: f64, l: f64) -> Result<(f64, f64), OptimizerError> {
    if mu <= 0.0 {
        return Err(OptimizerError::undetermined(format!(
            "singular_H: μ={mu} ≤ 0 ⇒ 极小点不唯一，率无定义"
        )));
    }
    Ok((
        eval_scalar(
            "opt_gd_optimal_eta",
            &[FormulaValue::Scalar(mu), FormulaValue::Scalar(l)],
        )?,
        eval_scalar(
            "opt_gd_optimal_rate",
            &[FormulaValue::Scalar(mu), FormulaValue::Scalar(l)],
        )?,
    ))
}

/// 达成目标率 `r` 的步长窗口 `[(1-r)/mu, (1+r)/L]`。
pub fn gd_eta_window(r: f64, mu: f64, l: f64) -> Result<(f64, f64), OptimizerError> {
    if !(0.0..1.0).contains(&r) {
        return Err(OptimizerError::undetermined(format!(
            "illegal_rate_target: r={r} 必须 ∈ [0,1)"
        )));
    }
    if mu <= 0.0 {
        return Err(OptimizerError::undetermined(format!(
            "singular_H: μ={mu} ≤ 0"
        )));
    }
    let lo = eval_scalar(
        "opt_gd_eta_window_lo",
        &[FormulaValue::Scalar(r), FormulaValue::Scalar(mu)],
    )?;
    let hi = eval_scalar(
        "opt_gd_eta_window_hi",
        &[FormulaValue::Scalar(r), FormulaValue::Scalar(l)],
    )?;
    if lo > hi {
        return Err(OptimizerError::undetermined(format!(
            "illegal_rate_target: r={r} 不可达成（窗口为空）"
        )));
    }
    Ok((lo, hi))
}

/// 重球单模特征多项式 `r² − (1+β−s) r + β` 的谱半径。
pub fn hb_mode_radius(s: f64, beta: f64) -> Result<f64, OptimizerError> {
    if beta < 0.0 {
        return Err(OptimizerError::undetermined(format!(
            "momentum_out_of_range: β={beta} < 0"
        )));
    }
    let ((re1, im1), (re2, im2)) = quad_roots(1.0, -(1.0 + beta - s), beta)?;
    Ok(hyp((re1, im1)).max(hyp((re2, im2))))
}

/// 重球整体谱半径 `max_i rho(η λ_i, β)`。
pub fn hb_rate(lambdas: &[f64], eta: f64, beta: f64) -> Result<f64, OptimizerError> {
    require_positive_eta(eta)?;
    if lambdas.is_empty() {
        return Err(OptimizerError::undetermined(
            "degenerate_polynomial: 谱为空",
        ));
    }
    let mut rho = 0.0_f64;
    for &l in lambdas {
        let r = hb_mode_radius(eta * l, beta)?;
        if r > rho {
            rho = r;
        }
    }
    Ok(rho)
}

/// 闭式稳定区域 `s > 0 && s < 2(1+β) && β < 1`。
///
/// 上界 `2(1+β)` 取自已登记公式 `opt_hb_critical_ceiling`（不是第二份算式）；
/// 比较本身是谓词，不是数值公式。
pub fn hb_closed_form_stable(s: f64, beta: f64) -> Result<bool, OptimizerError> {
    let ceiling = eval_scalar("opt_hb_critical_ceiling", &[FormulaValue::Scalar(beta)])?;
    Ok(s > 0.0 && s < ceiling && beta < 1.0)
}

/// 临界阻尼边界 `((1-√β)², (1+√β)², 2(1+β))`。
pub fn hb_critical_boundaries(beta: f64) -> Result<(f64, f64, f64), OptimizerError> {
    if beta < 0.0 {
        return Err(OptimizerError::undetermined(format!(
            "momentum_out_of_range: β={beta} < 0"
        )));
    }
    Ok((
        eval_scalar("opt_hb_critical_lower", &[FormulaValue::Scalar(beta)])?,
        eval_scalar("opt_hb_critical_upper", &[FormulaValue::Scalar(beta)])?,
        eval_scalar("opt_hb_critical_ceiling", &[FormulaValue::Scalar(beta)])?,
    ))
}

/// 最优重球参数（Polyak）`(eta*, beta*, rho*)`。
pub fn hb_optimal(mu: f64, l: f64) -> Result<(f64, f64, f64), OptimizerError> {
    if mu <= 0.0 {
        return Err(OptimizerError::undetermined(format!(
            "singular_H: μ={mu} ≤ 0"
        )));
    }
    Ok((
        eval_scalar("opt_hb_optimal_eta", &[FormulaValue::Scalar(mu), FormulaValue::Scalar(l)])?,
        eval_scalar("opt_hb_optimal_beta", &[FormulaValue::Scalar(mu), FormulaValue::Scalar(l)])?,
        eval_scalar("opt_hb_optimal_rate", &[FormulaValue::Scalar(mu), FormulaValue::Scalar(l)])?,
    ))
}

/// 定参数 Nesterov 单模谱半径。
pub fn nesterov_mode_radius(s: f64, beta: f64) -> Result<f64, OptimizerError> {
    if beta < 0.0 {
        return Err(OptimizerError::undetermined(format!(
            "momentum_out_of_range: β={beta} < 0"
        )));
    }
    let ((re1, im1), (re2, im2)) = quad_roots(1.0, -(1.0 - s) * (1.0 + beta), (1.0 - s) * beta)?;
    Ok(hyp((re1, im1)).max(hyp((re2, im2))))
}

/// Nesterov 整体谱半径。
pub fn nesterov_rate(lambdas: &[f64], eta: f64, beta: f64) -> Result<f64, OptimizerError> {
    require_positive_eta(eta)?;
    if lambdas.is_empty() {
        return Err(OptimizerError::undetermined(
            "degenerate_polynomial: 谱为空",
        ));
    }
    let mut rho = 0.0_f64;
    for &l in lambdas {
        let r = nesterov_mode_radius(eta * l, beta)?;
        if r > rho {
            rho = r;
        }
    }
    Ok(rho)
}

/// Jury 稳定判据：多项式所有根在单位开圆盘内。
pub fn jury_stable(a: &[f64]) -> Result<bool, OptimizerError> {
    let n = a.len().checked_sub(1).ok_or_else(|| {
        OptimizerError::undetermined("degenerate_polynomial: 空系数表")
    })?;
    if n == 0 {
        return Ok(true);
    }
    let an = a[n];
    if an == 0.0 {
        return Err(OptimizerError::undetermined(
            "degenerate_polynomial: 首项系数为 0",
        ));
    }
    let mut cur: Vec<f64> = a.iter().map(|&c| c / an).collect();
    if cur[0].abs() >= 1.0 {
        return Ok(false);
    }
    let p1: f64 = cur.iter().sum();
    let pm1: f64 = cur
        .iter()
        .enumerate()
        .map(|(i, &c)| if i % 2 == 0 { c } else { -c })
        .sum();
    if p1 <= 0.0 {
        return Ok(false);
    }
    let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
    if sign * pm1 <= 0.0 {
        return Ok(false);
    }
    let mut m = n;
    while m >= 2 {
        let mut next = Vec::with_capacity(m);
        for j in 0..m {
            next.push(cur[0] * cur[j] - cur[m] * cur[m - j]);
        }
        if next[0].abs() <= next[m - 1].abs() {
            return Ok(false);
        }
        cur = next;
        m -= 1;
    }
    Ok(true)
}

