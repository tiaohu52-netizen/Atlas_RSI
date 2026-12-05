use crate::rsi::tasks::{
    TASK_BOTTOM_EIGEN, TASK_MEAN_ABS, TASK_MEDIAN_EIGEN, TASK_SPECTRAL_GAP, TASK_TOP_EIGEN,
    TASK_TRACE,
};

use super::model::{DequantizedParams, SimConfig};

#[cfg(test)]
use super::model::SimSample;

#[cfg(test)]
use super::softmax;

/// 前向中间量。
pub(super) struct Forward {
    pub(super) h: Vec<f64>,
    pub(super) z1: Vec<f64>,
    pub(super) a: Vec<f64>,
    pub(super) logits: Vec<f64>,
}

pub(super) fn gelu(x: f64) -> f64 {
    let c = (2.0 / std::f64::consts::PI).sqrt();
    let u = c * (x + 0.044_715 * x * x * x);
    0.5 * x * (1.0 + u.tanh())
}

pub(super) fn gelu_grad(x: f64) -> f64 {
    let c = (2.0 / std::f64::consts::PI).sqrt();
    let u = c * (x + 0.044_715 * x * x * x);
    let t = u.tanh();
    0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * c * (1.0 + 3.0 * 0.044_715 * x * x)
}

pub(super) fn forward(
    config: &SimConfig,
    params: &DequantizedParams,
    tokens: &[usize],
) -> Forward {
    let width = config.hidden;
    let mut h = vec![0.0; width];
    for &token in tokens {
        for index in 0..width {
            h[index] += params.embed[token * width + index];
        }
    }
    let share = 1.0 / tokens.len() as f64;
    for value in &mut h {
        *value *= share;
    }
    let mut z1 = vec![0.0; width];
    for row in 0..width {
        let mut acc = params.b1[row];
        for column in 0..width {
            acc += params.w1[row * width + column] * h[column];
        }
        z1[row] = acc;
    }
    let a: Vec<f64> = z1.iter().map(|value| gelu(*value)).collect();
    let mut logits = vec![0.0; config.classes];
    for class in 0..config.classes {
        let mut acc = params.b2[class];
        for index in 0..width {
            acc += params.w2[class * width + index] * a[index];
        }
        logits[class] = acc;
    }
    Forward { h, z1, a, logits }
}

#[cfg(test)]
pub(super) fn sample_loss(
    config: &SimConfig,
    params: &DequantizedParams,
    sample: &SimSample,
) -> f64 {
    let forward = forward(config, params, &sample.tokens);
    let probs = softmax(&forward.logits);
    -(probs[sample.label].max(1e-300)).ln()
}

/// `MᵀM`，逐元素对称（(i,j) 与 (j,i) 走同一累加顺序，结果逐位相同）。
pub(crate) fn gram(matrix: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for row in 0..n {
        for column in row..n {
            let mut acc = 0.0;
            for inner in 0..n {
                acc += matrix[inner * n + row] * matrix[inner * n + column];
            }
            out[row * n + column] = acc;
            out[column * n + row] = acc;
        }
    }
    out
}

/// 实对称矩阵的特征值（Jacobi 旋转，独立参考实现）。
pub(crate) fn symmetric_eigenvalues(data: &[f64], n: usize) -> Vec<f64> {
    let mut matrix = data.to_vec();
    for _sweep in 0..100 {
        let mut off_diagonal = 0.0;
        for row in 0..n {
            for column in (row + 1)..n {
                let value = matrix[row * n + column];
                off_diagonal += value * value;
            }
        }
        if off_diagonal <= 1e-30 {
            break;
        }
        for p in 0..n.saturating_sub(1) {
            for q in (p + 1)..n {
                let apq = matrix[p * n + q];
                if apq.abs() <= 1e-300 {
                    continue;
                }
                let theta = (matrix[q * n + q] - matrix[p * n + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let akp = matrix[k * n + p];
                    let akq = matrix[k * n + q];
                    matrix[k * n + p] = c * akp - s * akq;
                    matrix[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let apk = matrix[p * n + k];
                    let aqk = matrix[q * n + k];
                    matrix[p * n + k] = c * apk - s * aqk;
                    matrix[q * n + k] = s * apk + c * aqk;
                }
            }
        }
    }
    (0..n).map(|index| matrix[index * n + index]).collect()
}

/// 按任务种类从张量算真值：`mean_abs` 直接求和，谱任务走独立 Jacobi。
pub(crate) fn reference_truth(kind: &str, rows: usize, columns: usize, data: &[f64]) -> f64 {
    match kind {
        TASK_MEAN_ABS => data.iter().map(|value| value.abs()).sum::<f64>() / (rows * columns) as f64,
        _ => {
            let mut spectrum = symmetric_eigenvalues(data, rows);
            spectrum.sort_by(f64::total_cmp);
            match kind {
                TASK_TOP_EIGEN => spectrum[rows - 1],
                TASK_BOTTOM_EIGEN => spectrum[0],
                TASK_MEDIAN_EIGEN => spectrum[rows / 2],
                TASK_SPECTRAL_GAP => spectrum[rows - 1] - spectrum[0],
                TASK_TRACE => spectrum.iter().sum(),
                // 未知种类不得静默按中位数给真值：新种类必须在这里显式接入。
                other => unreachable!("未知任务种类 `{other}`：没有对应的参考真值定义"),
            }
        }
    }
}
