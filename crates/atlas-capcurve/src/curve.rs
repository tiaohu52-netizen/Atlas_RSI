//! 拟合核心：排序去重 → 族拟合（OLS / 加权 PAVA）→ 诊断与目标预测。
//!
//! 口径：
//! - 横轴 `b = bits_per_weight`，纵轴 `δ = ΔNLL per token`；
//! - 「越高比特越不差」意味着 `δ` 随 `b` **非增**，所以单调违例定义为
//!   `δ[i] > δ[i-1]`（横轴升序时）；
//! - 权重取 `n_chunks`（chunk 越多该点越稳），0 按 1 处理；
//! - 所有指标都是**描述量**：R² / LOO / 残差 RMSE 不作为置信区间、
//!   不做显著性判定，也不据此宣称某个压缩档「安全」。
//!
//! 外推护栏：目标 `b` 落在观测 `[b_min, b_max]` 内 → `interpolated`；
//! 落在外面 → `extrapolated` + `distance_bpw`，等距回归取端点平推值，
//! 参数族按公式外推。两者都只是预测，不是测量。

use crate::schema::{
    CurveCoefficients, CurveFamily, CurveFit, CurvePoint, CurvePoints, FitStatus, IsotonicBlock,
    PredictionStatus, TargetPrediction, SCHEMA_FIT, SCHEMA_POINTS,
};
use crate::CurveError;

#[derive(Debug, Clone, Copy)]
struct Pt {
    x: f64,
    y: f64,
    w: f64,
}

fn weight_of(point: &CurvePoint) -> f64 {
    if point.n_chunks == 0 {
        1.0
    } else {
        point.n_chunks as f64
    }
}

/// 校验、排序、按 bpw 去重（加权合并）。
fn prepare(points: &CurvePoints) -> Result<(Vec<Pt>, usize, Vec<String>), CurveError> {
    if points.schema != SCHEMA_POINTS {
        return Err(CurveError::UnknownSchema {
            expected: SCHEMA_POINTS,
            got: points.schema.clone(),
        });
    }
    if points.points.is_empty() {
        return Err(CurveError::EmptyPoints);
    }
    if let Some(target) = points.target_bpw {
        if !target.is_finite() {
            return Err(CurveError::NonFiniteTarget(target));
        }
    }

    let mut pts = Vec::with_capacity(points.points.len());
    for (index, point) in points.points.iter().enumerate() {
        if !point.bits_per_weight.is_finite() {
            return Err(CurveError::NonFinite {
                index,
                field: "bits_per_weight",
                value: point.bits_per_weight,
            });
        }
        if !point.delta_nll_per_token.is_finite() {
            return Err(CurveError::NonFinite {
                index,
                field: "delta_nll_per_token",
                value: point.delta_nll_per_token,
            });
        }
        if let Some(sd) = point.sd_delta {
            if !sd.is_finite() {
                return Err(CurveError::NonFinite {
                    index,
                    field: "sd_delta",
                    value: sd,
                });
            }
        }
        if point.bits_per_weight <= 0.0 {
            return Err(CurveError::NonPositiveBpw {
                index,
                value: point.bits_per_weight,
            });
        }
        pts.push(Pt {
            x: point.bits_per_weight,
            y: point.delta_nll_per_token,
            w: weight_of(point),
        });
    }
    let n_in = pts.len();
    pts.sort_by(|a, b| a.x.total_cmp(&b.x));

    let mut merged: Vec<Pt> = Vec::with_capacity(pts.len());
    let mut notes = Vec::new();
    for pt in pts {
        match merged.last_mut() {
            Some(last) if last.x == pt.x => {
                let w = last.w + pt.w;
                last.y = (last.y * last.w + pt.y * pt.w) / w;
                last.w = w;
                if !notes.iter().any(|note| note == "duplicate_bpw_merged") {
                    notes.push("duplicate_bpw_merged".to_string());
                }
            }
            _ => merged.push(pt),
        }
    }
    let used = merged.len();
    if n_in > used {
        notes.push(format!("deduped_points:{}->{used}", n_in));
    }
    Ok((merged, used, notes))
}

fn violations(pts: &[Pt]) -> usize {
    pts.windows(2)
        .filter(|pair| pair[1].y > pair[0].y)
        .count()
}

/// 加权最小二乘：返回 `(intercept, slope)`；设计矩阵退化返回 `None`。
fn ols(pts: &[Pt], log_x: bool) -> Option<(f64, f64)> {
    let values: Vec<(f64, f64, f64)> = pts
        .iter()
        .map(|pt| (if log_x { pt.x.ln() } else { pt.x }, pt.y, pt.w))
        .collect();
    ols_weighted_values(&values)
}

/// Weighted intercept-plus-slope OLS over explicit `(x, y, weight)` values.
pub(crate) fn ols_weighted_values(values: &[(f64, f64, f64)]) -> Option<(f64, f64)> {
    let mut w = 0.0;
    let mut sx = 0.0;
    let mut sxx = 0.0;
    let mut sy = 0.0;
    let mut sxy = 0.0;
    for &(x, y, weight) in values {
        w += weight;
        sx += weight * x;
        sxx += weight * x * x;
        sy += weight * y;
        sxy += weight * x * y;
    }
    let denom = w * sxx - sx * sx;
    if denom <= 1e-12 {
        return None;
    }
    let slope = (w * sxy - sx * sy) / denom;
    let intercept = (sy - slope * sx) / w;
    Some((intercept, slope))
}

fn weighted_mean(pts: &[Pt]) -> f64 {
    let w: f64 = pts.iter().map(|pt| pt.w).sum();
    let s: f64 = pts.iter().map(|pt| pt.w * pt.y).sum();
    if w == 0.0 {
        0.0
    } else {
        s / w
    }
}

fn diagnostics(predicted: &[f64], pts: &[Pt]) -> (Option<f64>, Option<f64>) {
    let mean = weighted_mean(pts);
    let mut sse = 0.0;
    let mut sst = 0.0;
    let mut w = 0.0;
    for (pt, pred) in pts.iter().zip(predicted) {
        let residual = pt.y - pred;
        sse += pt.w * residual * residual;
        let centered = pt.y - mean;
        sst += pt.w * centered * centered;
        w += pt.w;
    }
    let r2 = if sst <= 1e-20 {
        None
    } else {
        Some(1.0 - sse / sst)
    };
    let residual_rmse = if w > 2.0 {
        Some((sse / (w - 2.0)).max(0.0).sqrt())
    } else {
        None
    };
    (r2, residual_rmse)
}

fn loo_rmse(pts: &[Pt], family: CurveFamily) -> Option<f64> {
    let n = pts.len();
    if n < 4 {
        return None;
    }
    let mut sse = 0.0;
    let mut w = 0.0;
    for i in 0..n {
        let subset: Vec<Pt> = pts
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .map(|(_, pt)| *pt)
            .collect();
        let predicted = match family {
            CurveFamily::Linear => ols(&subset, false).map(|(a, c)| a + c * pts[i].x),
            CurveFamily::LogLinear => ols(&subset, true).map(|(a, c)| a + c * pts[i].x.ln()),
            CurveFamily::Isotonic => Some(isotonic_predict_on(&subset, pts[i].x).0),
        }?;
        let residual = pts[i].y - predicted;
        sse += pts[i].w * residual * residual;
        w += pts[i].w;
    }
    Some((sse / w).sqrt())
}

/// 加权 PAVA，对 `x` 升序的 `y` 施加非增约束。
fn pava(pts: &[Pt]) -> Vec<IsotonicBlock> {
    // (first_index, last_index, value, weight)
    let mut stack: Vec<(usize, usize, f64, f64)> = Vec::with_capacity(pts.len());
    for (index, pt) in pts.iter().enumerate() {
        stack.push((index, index, pt.y, pt.w));
        loop {
            if stack.len() < 2 {
                break;
            }
            let (_s2, e2, v2, w2) = *stack.last().unwrap();
            let (s1, _e1, v1, w1) = stack[stack.len() - 2];
            if v1 >= v2 {
                break;
            }
            stack.pop();
            stack.pop();
            let w = w1 + w2;
            let value = (v1 * w1 + v2 * w2) / w;
            stack.push((s1, e2, value, w));
        }
    }
    stack
        .into_iter()
        .map(|(first_index, last_index, value, weight)| IsotonicBlock {
            first_index,
            last_index,
            first_bpw: pts[first_index].x,
            last_bpw: pts[last_index].x,
            value,
            weight,
        })
        .collect()
}

/// 等距回归在点集上的预测，返回 `(预测值, 状态, 距离, 最近端点)`。
fn isotonic_predict_on(pts: &[Pt], target: f64) -> (f64, PredictionStatus, f64, f64) {
    let blocks = pava(pts);
    let x_min = pts[0].x;
    let x_max = pts[pts.len() - 1].x;
    if target < x_min || target > x_max {
        let (value, nearest) = if target < x_min {
            (blocks[0].value, x_min)
        } else {
            (blocks[blocks.len() - 1].value, x_max)
        };
        let distance = if target < x_min {
            x_min - target
        } else {
            target - x_max
        };
        return (value, PredictionStatus::Extrapolated, distance, nearest);
    }
    for (index, block) in blocks.iter().enumerate() {
        if target >= block.first_bpw && target <= block.last_bpw {
            return (block.value, PredictionStatus::Interpolated, 0.0, target);
        }
        if index + 1 < blocks.len()
            && target > block.last_bpw
            && target < blocks[index + 1].first_bpw
        {
            let next = &blocks[index + 1];
            let span = next.first_bpw - block.last_bpw;
            let t = (target - block.last_bpw) / span;
            return (
                block.value + (next.value - block.value) * t,
                PredictionStatus::Interpolated,
                0.0,
                target,
            );
        }
    }
    // 目标恰在块边界；取覆盖该边界的块值。
    let value = blocks
        .iter()
        .find(|block| target >= block.first_bpw && target <= block.last_bpw)
        .map(|block| block.value)
        .unwrap_or(blocks[blocks.len() - 1].value);
    (value, PredictionStatus::Interpolated, 0.0, target)
}

/// 拟合压缩档曲线。
pub fn fit(points: &CurvePoints) -> Result<CurveFit, CurveError> {
    let (pts, used, mut notes) = prepare(points)?;
    let n_in = points.points.len();
    let raw_violations = violations(&pts);

    if used < 3 {
        return Ok(CurveFit {
            schema: SCHEMA_FIT.to_string(),
            model: points.model.clone(),
            family: points.family,
            status: FitStatus::Insufficient,
            n_points_in: n_in,
            n_points_used: used,
            monotone_violations: raw_violations,
            coefficients: CurveCoefficients {
                intercept: None,
                slope: None,
                basis: "insufficient".to_string(),
                blocks: Vec::new(),
            },
            r2: None,
            loo_rmse: None,
            residual_rmse: None,
            target: None,
            notes,
        });
    }

    let target_bpw = points.target_bpw;
    let mut coefficients = CurveCoefficients {
        intercept: None,
        slope: None,
        basis: String::new(),
        blocks: Vec::new(),
    };
    let mut status = FitStatus::Fit;
    let mut predicted = Vec::with_capacity(pts.len());

    match points.family {
        CurveFamily::Linear | CurveFamily::LogLinear => {
            let log_x = points.family == CurveFamily::LogLinear;
            coefficients.basis = if log_x {
                "ln(bpw)".to_string()
            } else {
                "bpw".to_string()
            };
            match ols(&pts, log_x) {
                Some((intercept, slope)) => {
                    coefficients.intercept = Some(intercept);
                    coefficients.slope = Some(slope);
                    if slope > 0.0 {
                        notes.push("nonmonotone_slope".to_string());
                    }
                    for pt in &pts {
                        let x = if log_x { pt.x.ln() } else { pt.x };
                        predicted.push(intercept + slope * x);
                    }
                }
                None => {
                    status = FitStatus::Degenerate;
                    notes.push("degenerate_design".to_string());
                    predicted = vec![weighted_mean(&pts); pts.len()];
                }
            }
        }
        CurveFamily::Isotonic => {
            let blocks = pava(&pts);
            coefficients.basis = "pava_blocks".to_string();
            coefficients.blocks = blocks.clone();
            for pt in &pts {
                predicted.push(isotonic_predict_on(&pts, pt.x).0);
            }
            if raw_violations > 0 {
                notes.push(format!("pava_fixed_violations:{raw_violations}"));
            }
        }
    }

    let (r2, residual_rmse) = diagnostics(&predicted, &pts);
    let loo = loo_rmse(&pts, points.family);

    let target = if status == FitStatus::Fit {
        target_bpw.and_then(|target| match points.family {
            CurveFamily::Linear | CurveFamily::LogLinear => {
                let log_x = points.family == CurveFamily::LogLinear;
                let x = if log_x { target.ln() } else { target };
                let (intercept, slope) = match (coefficients.intercept, coefficients.slope) {
                    (Some(intercept), Some(slope)) => (intercept, slope),
                    _ => return None,
                };
                let value = intercept + slope * x;
                let x_min = pts[0].x;
                let x_max = pts[pts.len() - 1].x;
                if target < x_min || target > x_max {
                    let (distance, nearest) = if target < x_min {
                        (x_min - target, x_min)
                    } else {
                        (target - x_max, x_max)
                    };
                    Some(TargetPrediction {
                        bits_per_weight: target,
                        predicted_delta_nll: value,
                        status: PredictionStatus::Extrapolated,
                        distance_bpw: distance,
                        nearest_observed_bpw: nearest,
                    })
                } else {
                    Some(TargetPrediction {
                        bits_per_weight: target,
                        predicted_delta_nll: value,
                        status: PredictionStatus::Interpolated,
                        distance_bpw: 0.0,
                        nearest_observed_bpw: target,
                    })
                }
            }
            CurveFamily::Isotonic => {
                let (value, status, distance, nearest) = isotonic_predict_on(&pts, target);
                if status == PredictionStatus::Extrapolated {
                    notes.push("isotonic_flat_extrapolation".to_string());
                }
                Some(TargetPrediction {
                    bits_per_weight: target,
                    predicted_delta_nll: value,
                    status,
                    distance_bpw: distance,
                    nearest_observed_bpw: nearest,
                })
            }
        })
    } else {
        None
    };

    Ok(CurveFit {
        schema: SCHEMA_FIT.to_string(),
        model: points.model.clone(),
        family: points.family,
        status,
        n_points_in: n_in,
        n_points_used: used,
        monotone_violations: raw_violations,
        coefficients,
        r2,
        loo_rmse: loo,
        residual_rmse,
        target,
        notes,
    })
}

#[cfg(test)]
mod tests;
