//! Blackwell 信息序求值与 Le Cam 不足度二分。

use serde_json::json;

use super::dpi::validate_channel;
use super::lp::{dominance_lp, kernel_of, max_tv, solve_feasibility, verify_kernel};
use super::types::*;
use crate::SCHEMA_SUFFICIENCY_BLACKWELL;

/// 由请求产出 Blackwell 读数。
pub fn evaluate_blackwell(request: &SufficiencyRequest) -> Result<BlackwellReading, SufficiencyError> {
    let source = request
        .source
        .as_ref()
        .ok_or_else(|| SufficiencyError::missing("source_missing: Blackwell 需要显式源信道 P"))?;
    let target = request
        .target
        .as_ref()
        .ok_or_else(|| SufficiencyError::missing("target_missing: Blackwell 需要显式目标信道 Q"))?;
    let sum_tol = request
        .sum_tol
        .ok_or_else(|| SufficiencyError::missing("sum_tol_missing: 未声明归一容差"))?;
    let lp = request
        .lp
        .as_ref()
        .ok_or_else(|| SufficiencyError::missing("lp_missing: 未声明单纯形数值口径"))?;
    if source.inputs != target.inputs {
        return Err(SufficiencyError::undetermined(
            "input_alphabet_mismatch: Blackwell 序要求两个信道共享同一个结论变量 Y",
        ));
    }
    let (_, n_source_outputs) = validate_channel(source, sum_tol, "source")?;
    let (_, n_target_outputs) = validate_channel(target, sum_tol, "target")?;
    if n_source_outputs == 0 || n_target_outputs == 0 {
        return Err(SufficiencyError::undetermined(
            "output_alphabet_empty: 输出侧为空；没有可分配的读数符号",
        ));
    }
    let (rows, rhs, n_vars) = dominance_lp(source, target, n_source_outputs, n_target_outputs);
    let (feasible, solution, farkas, pivots) = solve_feasibility(&rows, &rhs, n_vars, lp)?;
    if feasible {
        let kernel = kernel_of(solution.as_ref().expect("feasible solution"), n_source_outputs, n_target_outputs);
        let residual = verify_kernel(source, target, &kernel);
        if residual > 100.0 * lp.zero.max(sum_tol) {
            return Err(SufficiencyError::needs_backend(format!(
                "lp_solution_unverified: LP 报可行但核的独立复核残差 {residual:.3e} 超阈；不冒充支配"
            )));
        }
        let mut le_cam: Option<LeCamReading> = None;
        if let Some(steps) = request.tau_steps {
            le_cam = Some(le_cam_deficiency(
                source, target, steps, lp, sum_tol, &kernel, residual,
            )?);
        }
        return Ok(BlackwellReading {
            schema: SCHEMA_SUFFICIENCY_BLACKWELL.into(),
            status: "ready".into(),
            reason: None,
            dominated: true,
            kernel: Some(kernel),
            residual: Some(residual),
            farkas: None,
            le_cam,
            note: "先验无关口径：约束对每个结论状态都成立（含 π=0 的状态）；核本身就是「R 可由 X 经随机化处理得到」的证据".into(),
            provenance: json!({
                "estimator": "blackwell_lp_phase1",
                "source": "declared_inputs",
                "synthetic_only": true,
                "zero_model": true,
                "pivots": pivots,
            }),
        });
    }
    let certificate = farkas.expect("infeasible certificate");
    Ok(BlackwellReading {
        schema: SCHEMA_SUFFICIENCY_BLACKWELL.into(),
        status: "ready".into(),
        reason: None,
        dominated: false,
        kernel: None,
        residual: None,
        farkas: Some(certificate),
        le_cam: None,
        note: "不存在随机化核把 P 变成 Q；Farkas 分离向量已通过独立验证".into(),
        provenance: json!({
            "estimator": "blackwell_lp_phase1",
            "source": "declared_inputs",
            "synthetic_only": true,
            "zero_model": true,
            "pivots": pivots,
        }),
    })
}

/// Le Cam 不足度的带证书区间二分。
fn le_cam_deficiency(
    source: &ChannelDecl,
    target: &ChannelDecl,
    steps: u32,
    lp: &LpSettingsDecl,
    sum_tol: f64,
    exact_kernel: &[Vec<f64>],
    exact_residual: f64,
) -> Result<LeCamReading, SufficiencyError> {
    if steps == 0 {
        return Err(SufficiencyError::missing(
            "tau_steps_zero: 二分步数为 0 ⇒ 什么都没算",
        ));
    }
    // 上界：精确支配核的 TV（若精确支配可行）。
    let exact_tv = max_tv(source, target, exact_kernel);
    let mut lower = 0.0f64;
    let mut upper = if exact_residual <= 100.0 * lp.zero.max(sum_tol) {
        exact_tv
    } else {
        1.0
    };
    let mut kernel: Option<Vec<Vec<f64>>> = if exact_residual <= 100.0 * lp.zero.max(sum_tol) {
        Some(exact_kernel.to_vec())
    } else {
        None
    };
    let mut note = String::new();
    for step in 0..steps {
        let probe = 0.5 * (lower + upper);
        if probe - lower < lp.zero {
            note = format!("二分步长已到数值下限（{:.3e}），停止", probe - lower);
            break;
        }
        match tau_feasible(source, target, probe, lp) {
            Some(candidate) => {
                let checked = max_tv(source, target, &candidate);
                if checked <= probe + 100.0 * lp.zero.max(sum_tol) {
                    upper = probe;
                    kernel = Some(candidate);
                } else {
                    lower = probe;
                }
            }
            None => lower = probe,
        }
        let _ = step;
    }
    let verified = kernel.as_ref().map(|k| max_tv(source, target, k));
    Ok(LeCamReading {
        lower_exclusive: lower,
        upper_inclusive: upper,
        kernel,
        verified_max_tv: verified,
        steps: steps as usize,
        note,
    })
}

/// `τ`-受限可行性：是否存在核使 `max_y TV(PK(y), Q(y)) ≤ τ`。
fn tau_feasible(
    source: &ChannelDecl,
    target: &ChannelDecl,
    tau: f64,
    lp: &LpSettingsDecl,
) -> Option<Vec<Vec<f64>>> {
    let n_y = source.inputs.len();
    let n_source_outputs = source.outputs.len();
    let n_target_outputs = target.outputs.len();
    if !tau.is_finite() || tau < 0.0 {
        return None;
    }
    // 变量：K[a][b]（nA*nB）+ u[y][b]（nY*nB）。
    let n_vars = n_source_outputs * n_target_outputs + n_y * n_target_outputs;
    let k_index = |a: usize, b: usize| a * n_target_outputs + b;
    let u_index = |y: usize, b: usize| n_source_outputs * n_target_outputs + y * n_target_outputs + b;
    let mut rows: Vec<Vec<f64>> = Vec::new();
    let mut rhs: Vec<f64> = Vec::new();
    // 行随机。
    for a in 0..n_source_outputs {
        let mut row = vec![0.0f64; n_vars];
        for b in 0..n_target_outputs {
            row[k_index(a, b)] = 1.0;
        }
        rows.push(row);
        rhs.push(1.0);
    }
    // |Σ_a P K − Q| ≤ u。
    for y in 0..n_y {
        for b in 0..n_target_outputs {
            let mut row = vec![0.0f64; n_vars];
            for a in 0..n_source_outputs {
                row[k_index(a, b)] = source.matrix[y * n_source_outputs + a];
            }
            row[u_index(y, b)] = -1.0;
            rows.push(row);
            rhs.push(target.matrix[y * n_target_outputs + b]);

            let mut row = vec![0.0f64; n_vars];
            for a in 0..n_source_outputs {
                row[k_index(a, b)] = -source.matrix[y * n_source_outputs + a];
            }
            row[u_index(y, b)] = -1.0;
            rows.push(row);
            rhs.push(-target.matrix[y * n_target_outputs + b]);
        }
    }
    // Σ_b u[y][b] ≤ 2τ。
    for y in 0..n_y {
        let mut row = vec![0.0f64; n_vars];
        for b in 0..n_target_outputs {
            row[u_index(y, b)] = 1.0;
        }
        rows.push(row);
        rhs.push(2.0 * tau);
    }
    let (feasible, solution, _, _) = solve_feasibility(&rows, &rhs, n_vars, lp).ok()?;
    if !feasible {
        return None;
    }
    let x = solution?;
    Some(kernel_of(&x, n_source_outputs, n_target_outputs))
}
