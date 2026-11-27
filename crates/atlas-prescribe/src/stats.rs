//! 小样本统计工具。
//!
//! 画像里的分位数、bootstrap 区间和 Spearman 相关都只依赖几个浮点数组，
//! 没有现成依赖可用（也刻意不引 rand），因此在这里给出确定性实现：
//! 同一个 seed 必须复现同一区间，否则画像无法作为可复现实验的基线。

/// 算术平均；空切片返回 `NaN`（调用方应自行决定空集合的含义）。
pub fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return f64::NAN;
    }
    xs.iter().sum::<f64>() / xs.len() as f64
}

/// 样本标准差（分母 n−1）；`n < 2` 返回 0。
pub fn stddev(xs: &[f64]) -> f64 {
    if xs.len() < 2 {
        return 0.0;
    }
    let m = mean(xs);
    let ss: f64 = xs.iter().map(|x| (x - m) * (x - m)).sum();
    (ss / (xs.len() - 1) as f64).sqrt()
}

/// 在**已排序**切片上取分位数，线性插值；`q` 截断到 `[0,1]`，空切片返回 `NaN`。
pub fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let q = q.clamp(0.0, 1.0);
    let pos = q * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let w = pos - lo as f64;
        sorted[lo] * (1.0 - w) + sorted[hi] * w
    }
}

/// 复制一份再排序取分位数；空切片返回 `NaN`。
pub fn quantile(xs: &[f64], q: f64) -> f64 {
    let mut sorted = xs.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    quantile_sorted(&sorted, q)
}

/// 对均值做 `resamples` 次有放回 bootstrap，返回 90% 区间的 `[q05, q95]`。
///
/// 使用固定 LCG（seed 由调用方给出）而不是系统随机源，保证同一输入
/// 在任何机器上得到同一区间。`xs` 为空返回 `[NaN, NaN]`；只有 1 个样本
/// 或 `resamples == 0` 时区间退化为 `[mean, mean]`。
pub fn bootstrap_mean_interval(xs: &[f64], resamples: usize, seed: u64) -> [f64; 2] {
    if xs.is_empty() {
        return [f64::NAN, f64::NAN];
    }
    let m = mean(xs);
    if xs.len() == 1 || resamples == 0 {
        return [m, m];
    }
    let mut state = seed;
    let mut means = Vec::with_capacity(resamples);
    for _ in 0..resamples {
        let mut sum = 0.0;
        for _ in 0..xs.len() {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let idx = ((state >> 33) as usize) % xs.len();
            sum += xs[idx];
        }
        means.push(sum / xs.len() as f64);
    }
    means.sort_unstable_by(f64::total_cmp);
    [quantile_sorted(&means, 0.05), quantile_sorted(&means, 0.95)]
}

/// 平均秩（1 起），并列值共享它们位置的平均值。
///
/// 例如 `[10,20,20,30]` 得到 `[1,2.5,2.5,4]`。排序用 `total_cmp`，
/// 因此 `NaN` 会稳定地排在末尾，不会让比较产生未定义顺序。
pub fn rank(xs: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..xs.len()).collect();
    order.sort_by(|&a, &b| xs[a].total_cmp(&xs[b]));
    let mut ranks = vec![0.0; xs.len()];
    let mut i = 0;
    while i < order.len() {
        let mut j = i + 1;
        while j < order.len() && xs[order[j]] == xs[order[i]] {
            j += 1;
        }
        let avg = ((i + 1) as f64 + j as f64) / 2.0;
        for &idx in &order[i..j] {
            ranks[idx] = avg;
        }
        i = j;
    }
    ranks
}

/// Spearman 秩相关（Pearson 作用于平均秩）。
///
/// 长度不一致或 `n < 2` 返回 `NaN`；任一序列的秩方差为 0（全并列）时
/// 相关系数无定义，按约定返回 0。
pub fn spearman(xs: &[f64], ys: &[f64]) -> f64 {
    if xs.len() != ys.len() || xs.len() < 2 {
        return f64::NAN;
    }
    let rx = rank(xs);
    let ry = rank(ys);
    let mx = mean(&rx);
    let my = mean(&ry);
    let mut cov = 0.0;
    let mut vx = 0.0;
    let mut vy = 0.0;
    for (x, y) in rx.iter().zip(ry.iter()) {
        cov += (x - mx) * (y - my);
        vx += (x - mx) * (x - mx);
        vy += (y - my) * (y - my);
    }
    let denom = (vx * vy).sqrt();
    if denom == 0.0 {
        return 0.0;
    }
    (cov / denom).clamp(-1.0, 1.0)
}

#[cfg(test)]
mod tests;
