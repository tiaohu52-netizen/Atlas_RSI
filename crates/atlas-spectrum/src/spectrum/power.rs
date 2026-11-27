//! λ₂ 幂迭代 + deflation 估计器（不是通用特征值求解器）。

use super::graph::Weighted;
use super::types::{NumericsDecl, SpectrumError};

/// 幂迭代输出。
struct PowerOut {
    lambda: f64,
    vector: Vec<f64>,
    iterations: u32,
    converged: bool,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub(super) fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

fn rayleigh(x: &[f64], apply: &dyn Fn(&[f64]) -> Vec<f64>) -> f64 {
    let ax = apply(x);
    let denominator = dot(x, x);
    if denominator <= 0.0 {
        0.0
    } else {
        dot(x, &ax) / denominator
    }
}

/// 幂迭代（可选 deflation）。
fn power_iter(
    n: usize,
    apply: &dyn Fn(&[f64]) -> Vec<f64>,
    start: &[f64],
    deflate: &[f64],
    max_iter: u32,
    tol: f64,
) -> PowerOut {
    let mut x = start.to_vec();
    if !deflate.is_empty() {
        let projection = dot(&x, deflate);
        for i in 0..n {
            x[i] -= projection * deflate[i];
        }
    }
    let mut norm_x = norm(&x);
    if norm_x <= tol {
        return PowerOut {
            lambda: 0.0,
            vector: vec![0.0; n],
            iterations: 0,
            converged: false,
        };
    }
    for i in 0..n {
        x[i] /= norm_x;
    }
    let mut lambda = rayleigh(&x, apply);
    for iteration in 1..=max_iter {
        let mut y = apply(&x);
        if !deflate.is_empty() {
            let projection = dot(&y, deflate);
            for i in 0..n {
                y[i] -= projection * deflate[i];
            }
        }
        let norm_y = norm(&y);
        if norm_y <= tol {
            return PowerOut {
                lambda: 0.0,
                vector: x,
                iterations: iteration,
                converged: true,
            };
        }
        for i in 0..n {
            y[i] /= norm_y;
        }
        let new_lambda = rayleigh(&y, apply);
        // 用残差判收敛：Rayleigh 商的误差是向量误差的二次量，单看商会提前停。
        let ay = apply(&y);
        let residual: f64 = y
            .iter()
            .zip(ay.iter())
            .map(|(yi, ai)| (ai - new_lambda * yi).powi(2))
            .sum::<f64>()
            .sqrt();
        if residual <= tol * (1.0 + new_lambda.abs()) {
            return PowerOut {
                lambda: new_lambda,
                vector: y,
                iterations: iteration,
                converged: true,
            };
        }
        lambda = new_lambda;
        x = y;
    }
    PowerOut {
        lambda,
        vector: x,
        iterations: max_iter,
        converged: false,
    }
}

/// 确定性 SplitMix64（只用把声明的 seed 变成起点；不是内容寻址身份）。
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }
    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

fn start_vector(n: usize, seed: Option<u64>, degrees: &[f64]) -> Vec<f64> {
    match seed {
        Some(seed) => {
            let mut rng = SplitMix64::new(seed);
            (0..n)
                .map(|_| (rng.next() as f64 / u64::MAX as f64) * 2.0 - 1.0)
                .collect()
        }
        None => {
            if degrees.iter().any(|d| *d > 0.0) {
                degrees.to_vec()
            } else {
                vec![1.0; n]
            }
        }
    }
}

/// 用幂迭代+deflation 估计 λ₂ 与 Fiedler 向量。
pub(super) fn estimate_fiedler(
    weighted: &Weighted,
    convention: &str,
    numerics: &NumericsDecl,
    seed: Option<u64>,
) -> Result<(f64, Vec<f64>, u32, f64), SpectrumError> {
    let n = weighted.node_ids.len();
    if n < 2 {
        return Err(SpectrumError::undetermined(format!(
            "degenerate_size: n={n} ⇒ λ₂ 不存在"
        )));
    }
    if numerics.tol <= 0.0 || !numerics.tol.is_finite() {
        return Err(SpectrumError::undetermined(
            "numerics_tol_invalid: tol 必须是有限正数",
        ));
    }
    if numerics.max_iterations == 0 {
        return Err(SpectrumError::missing(
            "numerics_max_iterations_zero: 迭代上限为 0 ⇒ 什么都没算",
        ));
    }
    if numerics.shift_margin < 0.0 || !numerics.shift_margin.is_finite() {
        return Err(SpectrumError::undetermined(
            "numerics_shift_margin_invalid: shift_margin 必须是非负有限数",
        ));
    }
    let apply_l = |x: &[f64]| -> Vec<f64> {
        let mut y = vec![0.0f64; n];
        for i in 0..n {
            let mut acc = 0.0;
            for j in 0..n {
                acc += weighted.w[i][j] * x[j];
            }
            // L = D - W
            y[i] = weighted.degrees[i] * x[i] - acc;
        }
        y
    };
    let start = start_vector(n, seed, &weighted.degrees);
    let lambda_max = power_iter(
        n,
        &apply_l,
        &start,
        &[],
        numerics.max_iterations,
        numerics.tol,
    );
    if !lambda_max.converged {
        return Err(SpectrumError::needs_backend(format!(
            "power_iteration_not_converged: λ_max 在 {} 次迭代内未收敛（声明的预算）",
            numerics.max_iterations
        )));
    }
    let alpha = lambda_max.lambda * (1.0 + numerics.shift_margin);
    // 核向量：组合约定常向量；归一化约定 D^{1/2}1。
    let mut kernel: Vec<f64> = match convention {
        "combinatorial" => vec![1.0; n],
        "normalized_sym" => weighted.degrees.iter().map(|d| d.sqrt()).collect(),
        other => {
            return Err(SpectrumError::undetermined(format!(
                "convention_unknown: 拉普拉斯约定 `{other}` 未登记"
            )))
        }
    };
    let kernel_norm = norm(&kernel);
    if kernel_norm <= 0.0 {
        return Err(SpectrumError::undetermined(
            "kernel_vector_degenerate: 核向量退化",
        ));
    }
    for i in 0..n {
        kernel[i] /= kernel_norm;
    }
    let apply_s = |x: &[f64]| -> Vec<f64> {
        let lx = apply_l(x);
        (0..n).map(|i| alpha * x[i] - lx[i]).collect()
    };
    let second = power_iter(
        n,
        &apply_s,
        &start,
        &kernel,
        numerics.max_iterations,
        numerics.tol,
    );
    if !second.converged {
        return Err(SpectrumError::needs_backend(format!(
            "power_iteration_not_converged: λ₂ 在 {} 次迭代内未收敛（声明的预算）",
            numerics.max_iterations
        )));
    }
    let lambda2 = alpha - second.lambda;
    let vector = second.vector.clone();
    let lx = apply_l(&vector);
    let residual: f64 = vector
        .iter()
        .zip(lx.iter())
        .map(|(x, y)| (y - lambda2 * x).powi(2))
        .sum::<f64>()
        .sqrt();
    if lambda2 <= numerics.tol {
        return Err(SpectrumError::undetermined(format!(
            "lambda2_not_positive: 数值估计 λ₂ = {lambda2} ≤ 容差；图可能不连通，Fiedler 向量不唯一"
        )));
    }
    Ok((lambda2, vector, second.iterations, residual))
}
