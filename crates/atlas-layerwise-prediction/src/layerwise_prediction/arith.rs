//! 纯算术原语：softmax / KL / logit lens / ridge 仿射 lens / 收敛层。

use super::types::*;

/// 全部有限。
fn finite(xs: &[f64]) -> bool {
    xs.iter().all(|x| x.is_finite())
}

/// 数值稳定 softmax；空 / 非有限 / 溢出 ⇒ `Err`。
pub fn softmax(logits: &[f64]) -> Result<Vec<f64>, String> {
    if logits.is_empty() || !finite(logits) {
        return Err("softmax: empty or non-finite".into());
    }
    let max = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let ex: Vec<f64> = logits.iter().map(|z| (z - max).exp()).collect();
    let sum: f64 = ex.iter().sum();
    if sum == 0.0 || !sum.is_finite() {
        return Err("softmax: overflow/underflow".into());
    }
    Ok(ex.iter().map(|x| x / sum).collect())
}

/// `KL(p || q)`（nats）。负质量、`p>0,q=0`（无穷）、非有限 ⇒ `Err`；不补 0。
pub fn kl(p: &[f64], q: &[f64]) -> Result<f64, String> {
    if p.len() != q.len() || p.is_empty() || !finite(p) || !finite(q) {
        return Err("KL: malformed distribution".into());
    }
    let mut sum = 0.0;
    for (&a, &b) in p.iter().zip(q) {
        if a < 0.0 || b < 0.0 {
            return Err("KL: negative mass".into());
        }
        if a > 0.0 {
            if b == 0.0 {
                return Err("KL: infinite".into());
            }
            sum += a * (a / b).ln();
        }
    }
    if sum.is_finite() {
        Ok(sum)
    } else {
        Err("KL: non-finite".into())
    }
}

/// 把模型声明的 unembedding 应用到隐藏状态（logit-lens 读数）。
///
/// `z = W_U · h + b_U`。norm 约定是声明输入；本函数不应用、不推断 norm。
pub fn logit_lens(hidden: &[f64], unembed: &[Vec<f64>], bias: &[f64]) -> Result<Vec<f64>, String> {
    if hidden.is_empty() || unembed.len() != bias.len() || !finite(hidden) || !finite(bias) {
        return Err("logit_lens: malformed dimensions".into());
    }
    if unembed
        .iter()
        .any(|r| r.len() != hidden.len() || !finite(r))
    {
        return Err("logit_lens: malformed unembedding".into());
    }
    let out: Vec<f64> = unembed
        .iter()
        .zip(bias)
        .map(|(row, &b)| row.iter().zip(hidden).map(|(w, h)| w * h).sum::<f64>() + b)
        .collect();
    if finite(&out) {
        Ok(out)
    } else {
        Err("logit_lens: overflow".into())
    }
}

/// argmax；空 / 非有限 ⇒ `None`。
pub fn top1(z: &[f64]) -> Option<usize> {
    if z.is_empty() || !finite(z) {
        return None;
    }
    z.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i)
}

/// 逐层指标：平均 `KL(p_L || p_l)` 与 top-1 一致率。
pub fn layer_metrics(
    final_logits: &[Vec<f64>],
    lens_logits: &[Vec<f64>],
    layer: usize,
) -> Result<LayerMetrics, String> {
    if final_logits.is_empty() || final_logits.len() != lens_logits.len() {
        return Err("metrics: malformed batch".into());
    }
    let mut kl_sum = 0.0;
    let mut agree = 0usize;
    for (f, l) in final_logits.iter().zip(lens_logits) {
        if f.len() != l.len() {
            return Err("metrics: vocabulary mismatch".into());
        }
        let pf = softmax(f)?;
        let pl = softmax(l)?;
        kl_sum += kl(&pf, &pl)?;
        if top1(f) == top1(l) {
            agree += 1;
        }
    }
    Ok(LayerMetrics {
        layer,
        mean_kl: kl_sum / final_logits.len() as f64,
        top1_agreement: agree as f64 / final_logits.len() as f64,
        n: final_logits.len(),
    })
}

/// 高斯消元解多个右端项 `A X = B`；奇异 ⇒ `None`。
fn solve_many(a: &[Vec<f64>], b: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let n = b.len();
    let v = b[0].len();
    if n == 0 || v == 0 || a.len() != n || a.iter().any(|r| r.len() != n) {
        return None;
    }
    let mut m: Vec<Vec<f64>> = a.to_vec();
    let mut rhs: Vec<Vec<f64>> = b.to_vec();
    for c in 0..n {
        let piv = (c..n).max_by(|&i, &j| m[i][c].abs().partial_cmp(&m[j][c].abs()).unwrap())?;
        if m[piv][c] == 0.0 {
            return None;
        }
        m.swap(c, piv);
        rhs.swap(c, piv);
        for i in (c + 1)..n {
            let f = m[i][c] / m[c][c];
            for k in c..n {
                m[i][k] -= f * m[c][k];
            }
            for k in 0..v {
                rhs[i][k] -= f * rhs[c][k];
            }
        }
    }
    let mut x = vec![vec![0.0; v]; n];
    for col in 0..v {
        for i in (0..n).rev() {
            let s: f64 = m[i][i + 1..]
                .iter()
                .zip(&x[i + 1..])
                .map(|(a, xj)| a * xj[col])
                .sum();
            x[i][col] = (rhs[i][col] - s) / m[i][i];
        }
    }
    Some(x)
}

/// 在声明的校准划分上拟合 `z ≈ h W + b`（ridge `λ`）。奇异 Gram ⇒ `Err`（不返回零 lens）。
pub fn fit_affine(h: &[Vec<f64>], z: &[Vec<f64>], ridge: f64) -> Result<AffineLens, String> {
    let n = h.len();
    if n == 0 || z.len() != n || !ridge.is_finite() || ridge < 0.0 {
        return Err("fit_affine: malformed calibration".into());
    }
    let d = h[0].len();
    let v = z[0].len();
    if d == 0
        || v == 0
        || h.iter().any(|r| r.len() != d || !finite(r))
        || z.iter().any(|r| r.len() != v || !finite(r))
    {
        return Err("fit_affine: ragged/non-finite calibration".into());
    }
    let hm: Vec<f64> = (0..d)
        .map(|j| h.iter().map(|r| r[j]).sum::<f64>() / n as f64)
        .collect();
    let zm: Vec<f64> = (0..v)
        .map(|j| z.iter().map(|r| r[j]).sum::<f64>() / n as f64)
        .collect();
    let hc: Vec<Vec<f64>> = h
        .iter()
        .map(|r| r.iter().zip(&hm).map(|(x, m)| x - m).collect())
        .collect();
    let zc: Vec<Vec<f64>> = z
        .iter()
        .map(|r| r.iter().zip(&zm).map(|(x, m)| x - m).collect())
        .collect();
    let mut gram = vec![vec![0.0; d]; d];
    for r in &hc {
        for i in 0..d {
            for j in 0..d {
                gram[i][j] += r[i] * r[j];
            }
        }
    }
    for i in 0..d {
        gram[i][i] += ridge;
    }
    let mut rhs = vec![vec![0.0; v]; d];
    for i in 0..d {
        for j in 0..v {
            rhs[i][j] = (0..n).map(|k| hc[k][i] * zc[k][j]).sum();
        }
    }
    let w = solve_many(&gram, &rhs).ok_or("fit_affine: singular Gram")?;
    let bias: Vec<f64> = (0..v)
        .map(|j| zm[j] - (0..d).map(|i| hm[i] * w[i][j]).sum::<f64>())
        .collect();
    Ok(AffineLens { weights: w, bias })
}

/// 应用仿射 lens：`z = h W + b`。
pub fn apply_affine(lens: &AffineLens, h: &[f64]) -> Result<Vec<f64>, String> {
    if h.len() != lens.weights.len() || !finite(h) {
        return Err("apply_affine: dimension mismatch".into());
    }
    let out: Vec<f64> = (0..lens.bias.len())
        .map(|j| {
            (0..h.len())
                .map(|i| h[i] * lens.weights[i][j])
                .sum::<f64>()
                + lens.bias[j]
        })
        .collect();
    if finite(&out) {
        Ok(out)
    } else {
        Err("apply_affine: overflow".into())
    }
}

/// 首个同时满足 `mean_kl ≤ τ_KL` 与 `top1 ≥ τ_top1` 的层号；无 ⇒ `Ok(None)`（不补最后一层）。
pub fn convergence_layer(
    metrics: &[LayerMetrics],
    tau_kl: f64,
    tau_top1: f64,
) -> Result<Option<usize>, String> {
    if metrics.is_empty()
        || !tau_kl.is_finite()
        || !tau_top1.is_finite()
        || tau_kl < 0.0
        || !(0.0..=1.0).contains(&tau_top1)
    {
        return Err("convergence: malformed metrics/thresholds".into());
    }
    Ok(metrics
        .iter()
        .find(|m| m.mean_kl <= tau_kl && m.top1_agreement >= tau_top1)
        .map(|m| m.layer))
}

/// tuned lens 的诚实状态：缺隐藏态 / unembedding / final / 校准划分 ⇒ `NeedsBackend`。
pub fn tuned_status(
    has_hidden: bool,
    has_unembed: bool,
    has_final: bool,
    has_calibration_split: bool,
) -> Status {
    if !has_hidden || !has_unembed || !has_final {
        return Status::NeedsBackend {
            missing: "hidden states, declared unembedding, and final logits".into(),
            would_reach: "logit-lens layer metrics".into(),
            already_computed: "contract and pure-arithmetic helpers".into(),
        };
    }
    if !has_calibration_split {
        return Status::NeedsBackend {
            missing: "declared calibration/evaluation split for the tuned lens".into(),
            would_reach: "held-out affine tuned-lens metrics".into(),
            already_computed: "logit-lens metrics on the same activations".into(),
        };
    }
    Status::Ready
}
