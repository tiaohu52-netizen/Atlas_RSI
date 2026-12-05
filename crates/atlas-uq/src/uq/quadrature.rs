//! 求积与基函数：PCE 系数的张量 Gauss–Legendre 求积。
//!
//! 这些纯函数是 `formulas/uq.atlas` 头注里明确登记的「不在公式语言里的部分」：multi-index
//! 枚举、求积节点/权重与 `c_alpha = E[f·psi_alpha]` 的累加（语言没有 `expectation` / `quad`
//! 原语）。方差、截断残差与 Sobol 份额**不在**这里——它们经 `atlas_compute::eval_scalar`
//! 从登记行取出。

use super::{InputDecl, Polynomial, UqError};

/// Gauss-Legendre 节点与权重（[-1,1]）。
pub(super) fn gauss_legendre(n: usize) -> Result<(Vec<f64>, Vec<f64>), UqError> {
    if n == 0 {
        return Err(UqError::undetermined("quadrature_nodes_zero: 节点数必须 ≥ 1"));
    }
    let mut nodes = vec![0.0f64; n];
    let mut weights = vec![0.0f64; n];
    for i in 0..n {
        let mut x = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        for _ in 0..100 {
            let (p, p_prev) = legendre_pair(n, x);
            let dp = n as f64 * (x * p - p_prev) / (x * x - 1.0);
            let dx = p / dp;
            x -= dx;
            if dx.abs() < 1e-15 {
                break;
            }
        }
        let (p, p_prev) = legendre_pair(n, x);
        let dp = n as f64 * (x * p - p_prev) / (x * x - 1.0);
        nodes[i] = x;
        weights[i] = 2.0 / ((1.0 - x * x) * dp * dp);
    }
    Ok((nodes, weights))
}

/// Legendre 多项式对 `(P_n(x), P_{n−1}(x))`。
fn legendre_pair(n: usize, x: f64) -> (f64, f64) {
    if n == 0 {
        return (1.0, 0.0);
    }
    let mut p0 = 1.0f64;
    let mut p1 = x;
    for k in 2..=n {
        let p2 = ((2 * k - 1) as f64 * x * p1 - (k - 1) as f64 * p0) / k as f64;
        p0 = p1;
        p1 = p2;
    }
    (p1, p0)
}

/// 正交归一 Legendre 基 `psi_k(x) = sqrt(2k+1)·P_k(x)`（对均匀测度）。
fn orthonormal_legendre(k: usize, x: f64) -> f64 {
    let (p, _) = legendre_pair(k, x);
    ((2 * k + 1) as f64).sqrt() * p
}

/// 校验输入分布（只支持均匀）。
pub(super) fn check_uniform(inputs: &[InputDecl]) -> Result<(), UqError> {
    for input in inputs {
        if input.family != "uniform" {
            return Err(UqError::undetermined(format!(
                "distribution_family_unsupported: {} 只支持 uniform（其他族需要对应的正交多项式与求积节点）",
                input.family
            )));
        }
        if !(input.hi > input.lo) {
            return Err(UqError::undetermined(format!(
                "invalid_range: {} 的区间 [{}, {}] 非有效",
                input.name, input.lo, input.hi
            )));
        }
    }
    Ok(())
}

/// 由 `[-1,1]` 节点映射到 `[lo,hi]`。
fn map_node(u: f64, lo: f64, hi: f64) -> f64 {
    lo + (hi - lo) * (u + 1.0) / 2.0
}

/// 枚举总次数 ≤ `degree` 的多重指标（`d` 维）。
pub(super) fn multi_indices(d: usize, degree: u32) -> Vec<Vec<u32>> {
    let mut out = vec![vec![0u32; d]];
    if d == 0 {
        return out;
    }
    let mut stack: Vec<(Vec<u32>, u32)> = vec![(vec![0u32; d], 0)];
    while let Some((alpha, used)) = stack.pop() {
        if used >= degree {
            continue;
        }
        for j in 0..d {
            let mut next = alpha.clone();
            next[j] += 1;
            out.push(next.clone());
            stack.push((next, used + 1));
        }
    }
    out.sort();
    out.dedup();
    out
}

/// 张量求积下的单个 PCE 系数 `c_alpha = E[f·psi_alpha]`。
///
/// `nodes` / `weights` 必须是 Gauss-Legendre 节点与权重；求积对 `deg(f) + |alpha| ≤ 2n−1` 精确。
pub(super) fn pce_coefficient(
    alpha: &[u32],
    function: &Polynomial,
    inputs: &[InputDecl],
    nodes: &[f64],
    weights: &[f64],
) -> f64 {
    let d = inputs.len();
    // 张量求积：E[f·psi_alpha] = (1/2^d) Σ_{nodes} (Π w) f(x) psi_alpha(x)
    let mut acc = 0.0f64;
    let mut index = vec![0usize; d];
    loop {
        let mut weight = 1.0f64;
        let mut basis = 1.0f64;
        let mut x = vec![0.0f64; d];
        for j in 0..d {
            let u = nodes[index[j]];
            weight *= weights[index[j]];
            basis *= orthonormal_legendre(alpha[j] as usize, u);
            x[j] = map_node(u, inputs[j].lo, inputs[j].hi);
        }
        acc += weight * function.eval(&x) * basis;
        // 进位
        let mut k = d;
        loop {
            if k == 0 {
                break;
            }
            k -= 1;
            index[k] += 1;
            if index[k] < nodes.len() {
                break;
            }
            index[k] = 0;
        }
        if index.iter().all(|&v| v == 0) {
            break;
        }
    }
    acc / (1u64 << d) as f64
}
