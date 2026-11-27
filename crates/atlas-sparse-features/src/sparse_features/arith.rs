//! 纯算术原语：编码 / 解码、重建 R²、L0、死特征、相干度与方向匹配。

use super::types::*;

// ---------------------------------------------------------------------------
// 纯算术原语（probe 的 closed-form 移植）
// ---------------------------------------------------------------------------

pub(super) fn finite(xs: &[f64]) -> bool {
    xs.iter().all(|x| x.is_finite())
}

fn dot(a: &[f64], b: &[f64]) -> Result<f64, SparseFeaturesError> {
    if a.len() != b.len() || a.is_empty() || !finite(a) || !finite(b) {
        return Err(SparseFeaturesError::undetermined(
            "dot_malformed_vector: 向量必须等长、非空且有限",
        ));
    }
    Ok(a.iter().zip(b).map(|(x, y)| x * y).sum())
}

fn norm(a: &[f64]) -> f64 {
    a.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// 线性 SAE 编码器（带声明阈值语义）：`f_j = max(0, W_e[j]·h + b_e[j])`。
///
/// 维度不一致 / 空输入 / 非有限值 ⇒ `undetermined`（不静默截断）。
pub fn encode(
    h: &[f64],
    encoder: &[Vec<f64>],
    bias: &[f64],
) -> Result<Vec<f64>, SparseFeaturesError> {
    if h.is_empty()
        || encoder.is_empty()
        || encoder.len() != bias.len()
        || !finite(h)
        || !finite(bias)
    {
        return Err(SparseFeaturesError::undetermined(
            "encode_malformed_input: h / encoder / bias 必须非空、有限，且 encoder 行数等于 bias 长度",
        ));
    }
    if encoder.iter().any(|r| r.len() != h.len() || !finite(r)) {
        return Err(SparseFeaturesError::undetermined(
            "encode_ragged_encoder: 每个 encoder 行必须与激活维数一致且有限",
        ));
    }
    Ok(encoder
        .iter()
        .zip(bias)
        .map(|(row, &b)| {
            let z = row.iter().zip(h).map(|(w, x)| w * x).sum::<f64>() + b;
            z.max(0.0)
        })
        .collect())
}

/// 线性解码器：`ĥ = W_d f + b_d`。
///
/// 维度不一致 / 空输入 / 非有限值 ⇒ `undetermined`；溢出 ⇒ `undetermined`。
pub fn decode(
    codes: &[f64],
    decoder: &[Vec<f64>],
    bias: &[f64],
) -> Result<Vec<f64>, SparseFeaturesError> {
    if codes.len() != decoder.len() || decoder.is_empty() || !finite(codes) || !finite(bias) {
        return Err(SparseFeaturesError::undetermined(
            "decode_malformed_input: codes 长度必须等于 decoder 行数，且 decoder / bias 非空有限",
        ));
    }
    let d = bias.len();
    if decoder.iter().any(|r| r.len() != d || !finite(r)) {
        return Err(SparseFeaturesError::undetermined(
            "decode_ragged_decoder: 每个 decoder 行必须与 bias 维数一致且有限",
        ));
    }
    let mut out = bias.to_vec();
    for (code, row) in codes.iter().zip(decoder) {
        for (o, x) in out.iter_mut().zip(row) {
            *o += code * x;
        }
    }
    if finite(&out) {
        Ok(out)
    } else {
        Err(SparseFeaturesError::undetermined(
            "decode_overflow: 重建结果非有限",
        ))
    }
}

/// 重建 `R² = 1 - SSE/SST`。常数观测（`SST = 0`）返回 `None`（未定义），**绝不补 0**。
pub fn reconstruction_r2(observed: &[Vec<f64>], reconstructed: &[Vec<f64>]) -> Option<f64> {
    if observed.is_empty() || observed.len() != reconstructed.len() {
        return None;
    }
    let d = observed[0].len();
    if d == 0
        || observed.iter().any(|r| r.len() != d)
        || reconstructed.iter().any(|r| r.len() != d)
        || !observed.iter().all(|r| finite(r))
        || !reconstructed.iter().all(|r| finite(r))
    {
        return None;
    }
    let n = observed.len() as f64;
    let mean: Vec<f64> = (0..d)
        .map(|j| observed.iter().map(|r| r[j]).sum::<f64>() / n)
        .collect();
    let mut sse = 0.0;
    let mut sst = 0.0;
    for (o, r) in observed.iter().zip(reconstructed) {
        for j in 0..d {
            sse += (o[j] - r[j]).powi(2);
            sst += (o[j] - mean[j]).powi(2);
        }
    }
    if sst == 0.0 || !sse.is_finite() || !sst.is_finite() {
        None
    } else {
        Some(1.0 - sse / sst)
    }
}

/// 平均 L0：`mean_i 1[f_ij > τ]`。空码 / 非有限 / 负阈值 ⇒ `None`。
pub fn mean_l0(codes: &[Vec<f64>], threshold: f64) -> Option<f64> {
    if codes.is_empty()
        || codes.iter().any(|r| r.is_empty() || !finite(r))
        || !threshold.is_finite()
        || threshold < 0.0
    {
        return None;
    }
    let n = codes.len() as f64;
    let total: usize = codes
        .iter()
        .map(|r| r.iter().filter(|&&x| x > threshold).count())
        .sum();
    Some(total as f64 / n)
}

/// 死特征数：`#{j : max_i f_ij ≤ τ}`（从未超过声明阈值的特征）。
pub fn dead_feature_count(codes: &[Vec<f64>], threshold: f64) -> Option<usize> {
    if codes.is_empty() || !threshold.is_finite() || threshold < 0.0 {
        return None;
    }
    let m = codes[0].len();
    if m == 0 || codes.iter().any(|r| r.len() != m || !finite(r)) {
        return None;
    }
    Some(
        (0..m)
            .filter(|&j| codes.iter().all(|r| r[j] <= threshold))
            .count(),
    )
}

/// 原子间最大绝对余弦（相干度）。少于 2 个原子 / 零原子 / 维数不齐 ⇒ `None`。
///
/// 过完备字典相干度非零是常态，不是「坏」的自动结论。
pub fn coherence(atoms: &[Vec<f64>]) -> Option<f64> {
    if atoms.len() < 2 || atoms[0].is_empty() || atoms.iter().any(|r| r.len() != atoms[0].len()) {
        return None;
    }
    let norms: Vec<f64> = atoms.iter().map(|r| norm(r)).collect();
    if norms.iter().any(|&x| x == 0.0 || !x.is_finite()) {
        return None;
    }
    let mut max_c = 0.0_f64;
    for i in 0..atoms.len() {
        for j in (i + 1)..atoms.len() {
            if let Ok(x) = dot(&atoms[i], &atoms[j]) {
                max_c = max_c.max((x / (norms[i] * norms[j])).abs());
            }
        }
    }
    Some(max_c)
}

/// 声明线性读出下的 code 编辑效应：`Δy = Δ · (w · a)`。
///
/// 这是**声明读出下的因果算术**，不是模型全局机制；真实因果需 X1 的 do-witness。
pub fn feature_effect(w: &[f64], atom: &[f64], delta: f64) -> Result<f64, SparseFeaturesError> {
    if !delta.is_finite() {
        return Err(SparseFeaturesError::undetermined(
            "feature_effect_non_finite_delta: Δ 必须有限",
        ));
    }
    Ok(delta * dot(w, atom)?)
}

/// 对每个 planted 原子，求 learned 原子中的最佳绝对余弦。
///
/// 只在**方向**上比较；尺度、置换与字典内部旋转不可识别。零原子无匹配。
pub fn atom_matches(
    learned: &[Vec<f64>],
    planted: &[Vec<f64>],
) -> Result<Vec<Option<AtomMatch>>, SparseFeaturesError> {
    if learned.is_empty() || planted.is_empty() {
        return Err(SparseFeaturesError::undetermined(
            "atom_matches_empty_dictionary: learned 与 planted 字典必须非空",
        ));
    }
    let d = learned[0].len();
    if d == 0
        || learned.iter().any(|r| r.len() != d || !finite(r))
        || planted.iter().any(|r| r.len() != d || !finite(r))
    {
        return Err(SparseFeaturesError::undetermined(
            "atom_matches_dimension_mismatch: learned / planted 原子必须共享同一非零维数且有限",
        ));
    }
    let mut out = Vec::new();
    for p in planted {
        let pn = norm(p);
        if pn == 0.0 {
            out.push(None);
            continue;
        }
        let mut best: Option<AtomMatch> = None;
        for (j, a) in learned.iter().enumerate() {
            let an = norm(a);
            if an == 0.0 {
                continue;
            }
            let c = (dot(a, p)? / (an * pn)).abs();
            if best.as_ref().map_or(true, |m| c > m.best_abs_cos) {
                best = Some(AtomMatch {
                    atom: j,
                    best_abs_cos: c,
                });
            }
        }
        out.push(best);
    }
    Ok(out)
}

/// 字典健康度后端状态：缺激活 / 字典 / 码 ⇒ `NeedsBackend`（携带缺什么、补上能走到哪、
/// 已算出什么）。
pub fn dictionary_status(has_activations: bool, has_dictionary: bool, has_codes: bool) -> Status {
    if !has_activations || !has_dictionary || !has_codes {
        return Status::NeedsBackend {
            missing: "L2 activations, a declared dictionary/encoder, and sparse codes".into(),
            would_reach: "reconstruction / sparsity / dead-feature metrics".into(),
            already_computed: "contract and pure-arithmetic helpers".into(),
        };
    }
    Status::Ready
}

/// planted 可识别状态：无 planted 真值 ⇒ `Undetermined`（不是 0 匹配）。
pub fn identify_status(has_planted: bool) -> Status {
    if has_planted {
        Status::Ready
    } else {
        Status::Undetermined
    }
}
