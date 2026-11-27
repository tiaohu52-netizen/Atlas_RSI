//! 极小 Phase-I 单纯形：可行性判定、Farkas 分离与 Blackwell 支配 LP 组装。

use super::types::*;

/// 极小 Phase-I 单纯形：判定 `A x = b, x ≥ 0`。
pub(super) fn solve_feasibility(
    rows: &[Vec<f64>],
    rhs: &[f64],
    n_vars: usize,
    settings: &LpSettingsDecl,
) -> Result<(bool, Option<Vec<f64>>, Option<FarkasCertificate>, usize), SufficiencyError> {
    let m = rows.len();
    if m == 0 {
        return Ok((true, Some(vec![0.0; n_vars]), None, 0));
    }
    if settings.zero <= 0.0 || !settings.zero.is_finite() {
        return Err(SufficiencyError::undetermined(
            "lp_zero_invalid: zero 必须是有限正数",
        ));
    }
    if settings.pivot_floor <= 0.0 || !settings.pivot_floor.is_finite() {
        return Err(SufficiencyError::undetermined(
            "lp_pivot_floor_invalid: pivot_floor 必须是有限正数",
        ));
    }
    if settings.max_pivots == 0 {
        return Err(SufficiencyError::missing(
            "lp_budget_zero: 最大迭代次数为 0 ⇒ 什么都没算",
        ));
    }
    let n_total = n_vars + m;
    let mut tableau = vec![vec![0.0f64; n_total + 1]; m + 1];
    let mut basis: Vec<usize> = Vec::with_capacity(m);
    let mut flips: Vec<bool> = Vec::with_capacity(m);
    for i in 0..m {
        let mut row = rows[i].clone();
        let mut b = rhs[i];
        let mut flipped = false;
        if b < 0.0 {
            for value in &mut row {
                *value = -*value;
            }
            b = -b;
            flipped = true;
        }
        flips.push(flipped);
        for j in 0..n_vars {
            tableau[i][j] = row.get(j).copied().unwrap_or(0.0);
        }
        tableau[i][n_vars + i] = 1.0;
        tableau[i][n_total] = b;
        basis.push(n_vars + i);
    }
    for j in 0..n_total {
        let mut sum = 0.0;
        for i in 0..m {
            sum += tableau[i][j];
        }
        let cost = if j >= n_vars { 1.0 } else { 0.0 };
        tableau[m][j] = cost - sum;
    }
    let mut objective_rhs = 0.0;
    for i in 0..m {
        objective_rhs += tableau[i][n_total];
    }
    tableau[m][n_total] = -objective_rhs;

    let mut pivots = 0usize;
    loop {
        let mut enter: Option<usize> = None;
        for j in 0..n_total {
            if tableau[m][j] < -settings.zero {
                enter = Some(j);
                break;
            }
        }
        let Some(enter) = enter else { break };
        let mut leave: Option<usize> = None;
        let mut best_ratio = f64::INFINITY;
        for i in 0..m {
            let coefficient = tableau[i][enter];
            if coefficient > settings.pivot_floor {
                let ratio = tableau[i][n_total] / coefficient;
                let better = match leave {
                    None => true,
                    Some(current) => {
                        if ratio < best_ratio - settings.zero {
                            true
                        } else if (ratio - best_ratio).abs() <= settings.zero {
                            basis[i] < basis[current]
                        } else {
                            false
                        }
                    }
                };
                if better {
                    leave = Some(i);
                    best_ratio = ratio;
                }
            }
        }
        let Some(leave) = leave else {
            return Err(SufficiencyError::needs_backend(
                "lp_unbounded: Phase-I 无界（数值退化）",
            ));
        };
        let pivot = tableau[leave][enter];
        for j in 0..=n_total {
            tableau[leave][j] /= pivot;
        }
        for i in 0..=m {
            if i == leave {
                continue;
            }
            let factor = tableau[i][enter];
            if factor != 0.0 {
                for j in 0..=n_total {
                    tableau[i][j] -= factor * tableau[leave][j];
                }
            }
        }
        basis[leave] = enter;
        pivots += 1;
        if pivots > settings.max_pivots as usize {
            return Err(SufficiencyError::needs_backend(format!(
                "lp_budget: 迭代次数超出声明预算 max_pivots={}",
                settings.max_pivots
            )));
        }
    }

    let objective = -tableau[m][n_total];
    if objective > settings.zero * 100.0 {
        // 不可行：Farkas 分离向量。对翻转系统 ỹ 满足 ỹᵀÃ ≤ 0 且 ỹᵀb̃ > 0；
        // 原系统的分离向量是 y = −Sỹ（S 为行翻转符号对角）。
        let mut y_original: Vec<f64> = Vec::with_capacity(m);
        for i in 0..m {
            let y_tilde = 1.0 - tableau[m][n_vars + i];
            y_original.push(if flips[i] { y_tilde } else { -y_tilde });
        }
        // 验证 y'ᵀA ≥ 0 且 y'ᵀb < 0（用原始行）。
        let mut min_column_slack = f64::INFINITY;
        for j in 0..n_vars {
            let mut slack = 0.0;
            for i in 0..m {
                slack += y_original[i] * rows[i].get(j).copied().unwrap_or(0.0);
            }
            if slack < min_column_slack {
                min_column_slack = slack;
            }
        }
        let product: f64 = (0..m)
            .map(|i| y_original[i] * rhs[i])
            .sum();
        if min_column_slack >= -settings.zero && product < -settings.zero {
            return Ok((
                false,
                None,
                Some(FarkasCertificate {
                    y: y_original,
                    min_column_slack,
                    product,
                }),
                pivots,
            ));
        }
        return Err(SufficiencyError::needs_backend(
            "lp_certificate_unverified: 求解器报不可行但 Farkas 向量未通过独立验证；不冒充不可行",
        ));
    }

    let mut x = vec![0.0; n_vars];
    for i in 0..m {
        if basis[i] < n_vars {
            x[basis[i]] = tableau[i][n_total];
        }
    }
    let mut residual = 0.0f64;
    for i in 0..m {
        let mut ax = 0.0;
        for j in 0..n_vars {
            ax += rows[i].get(j).copied().unwrap_or(0.0) * x[j];
        }
        residual = residual.max((ax - rhs[i]).abs());
    }
    Ok((true, Some(x), None, pivots))
}

pub(super) fn dominance_lp(
    source: &ChannelDecl,
    target: &ChannelDecl,
    n_source_outputs: usize,
    n_target_outputs: usize,
) -> (Vec<Vec<f64>>, Vec<f64>, usize) {
    let n_y = source.inputs.len();
    let n_vars = n_source_outputs * n_target_outputs;
    let mut rows: Vec<Vec<f64>> = Vec::new();
    let mut rhs: Vec<f64> = Vec::new();
    // 行随机：Σ_b K[a][b] = 1。
    for a in 0..n_source_outputs {
        let mut row = vec![0.0f64; n_vars];
        for b in 0..n_target_outputs {
            row[a * n_target_outputs + b] = 1.0;
        }
        rows.push(row);
        rhs.push(1.0);
    }
    // Q[b|y] = Σ_a P[a|y] K[a][b]。
    for y in 0..n_y {
        for b in 0..n_target_outputs {
            let mut row = vec![0.0f64; n_vars];
            for a in 0..n_source_outputs {
                row[a * n_target_outputs + b] = source.matrix[y * n_source_outputs + a];
            }
            rows.push(row);
            rhs.push(target.matrix[y * n_target_outputs + b]);
        }
    }
    (rows, rhs, n_vars)
}

pub(super) fn kernel_of(x: &[f64], n_source_outputs: usize, n_target_outputs: usize) -> Vec<Vec<f64>> {
    (0..n_source_outputs)
        .map(|a| {
            (0..n_target_outputs)
                .map(|b| x[a * n_target_outputs + b])
                .collect()
        })
        .collect()
}

pub(super) fn max_tv(source: &ChannelDecl, target: &ChannelDecl, kernel: &[Vec<f64>]) -> f64 {
    let n_y = source.inputs.len();
    let n_source_outputs = source.outputs.len();
    let n_target_outputs = target.outputs.len();
    let mut worst = 0.0f64;
    for y in 0..n_y {
        let mut tv = 0.0;
        for b in 0..n_target_outputs {
            let mut pk = 0.0;
            for a in 0..n_source_outputs {
                pk += source.matrix[y * n_source_outputs + a] * kernel[a][b];
            }
            tv += (pk - target.matrix[y * n_target_outputs + b]).abs();
        }
        worst = worst.max(0.5 * tv);
    }
    worst
}

pub(super) fn verify_kernel(source: &ChannelDecl, target: &ChannelDecl, kernel: &[Vec<f64>]) -> f64 {
    let n_y = source.inputs.len();
    let n_source_outputs = source.outputs.len();
    let n_target_outputs = target.outputs.len();
    let mut worst = 0.0f64;
    for y in 0..n_y {
        for b in 0..n_target_outputs {
            let mut pk = 0.0;
            for a in 0..n_source_outputs {
                pk += source.matrix[y * n_source_outputs + a] * kernel[a][b];
            }
            worst = worst.max((pk - target.matrix[y * n_target_outputs + b]).abs());
        }
    }
    worst
}
