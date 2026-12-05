use crate::rsi::env::RsiError;
use crate::rsi::tasks::Rng;

use super::contract::EmergenceFamily;

fn normal(rng: &mut Rng) -> f64 {
    let u1 = ((rng.next() >> 11) as f64 + 0.5) / 9_007_199_254_740_992.0;
    let u2 = ((rng.next() >> 11) as f64 + 0.5) / 9_007_199_254_740_992.0;
    (-2.0f64 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// 按声明族生成真实显式矩阵。供整机存储与尺度实验共享同一构造器。
pub fn synthetic_matrix(
    family: &EmergenceFamily,
    rows: usize,
    cols: usize,
    seed: u64,
) -> Result<Vec<f64>, RsiError> {
    if rows == 0 || cols == 0 || !family.noise_scale.is_finite() || family.noise_scale < 0.0 {
        return Err(RsiError::Invalid("矩阵形状或 noise_scale 无效".into()));
    }
    let mut rng = Rng::new(seed | 1);
    let mut values = vec![0.0; rows * cols];
    match family.kind.as_str() {
        "iid_gaussian" => {
            let scale = 1.0 / (cols as f64).sqrt();
            for value in &mut values {
                *value = normal(&mut rng) * scale;
            }
        }
        "low_rank_plus_noise" => {
            let rank = family.planted_rank;
            if rank == 0 || rank > rows.min(cols) {
                return Err(RsiError::Invalid(format!(
                    "low_rank 秩 {rank} 超出矩阵 {rows}x{cols} 的可表达范围"
                )));
            }
            let u: Vec<f64> = (0..rows * rank).map(|_| normal(&mut rng)).collect();
            let v: Vec<f64> = (0..cols * rank).map(|_| normal(&mut rng)).collect();
            let signal_scale = 1.0 / ((rank * cols) as f64).sqrt();
            let noise_scale = family.noise_scale / (cols as f64).sqrt();
            for row in 0..rows {
                for col in 0..cols {
                    let signal: f64 = (0..rank)
                        .map(|k| u[row * rank + k] * v[col * rank + k])
                        .sum();
                    values[row * cols + col] =
                        signal * signal_scale + normal(&mut rng) * noise_scale;
                }
            }
        }
        "sparse_sign" => {
            if !(family.density > 0.0 && family.density <= 1.0) || !family.density.is_finite() {
                return Err(RsiError::Invalid("sparse_sign density 必须在 (0,1]".into()));
            }
            let scale = 1.0 / (cols as f64 * family.density).sqrt();
            let threshold = (family.density * u64::MAX as f64) as u64;
            for value in &mut values {
                if rng.next() <= threshold {
                    *value = if rng.next() & 1 == 0 { scale } else { -scale };
                }
            }
        }
        "toeplitz" => {
            // 常对角线：A[i,j]=t[i−j]，每条对角线一个独立 N(0,1/cols) 抽样。
            // 谱由符号（symbol）决定，区别于 iid 的 MP 体。
            let scale = 1.0 / (cols as f64).sqrt();
            let diagonals = rows + cols - 1;
            let t: Vec<f64> = (0..diagonals).map(|_| normal(&mut rng) * scale).collect();
            for row in 0..rows {
                for col in 0..cols {
                    values[row * cols + col] = t[row + cols - 1 - col];
                }
            }
        }
        "product_ab" => {
            // W=B·C，B:rows×rank、C:rank×cols，均 iid 高斯；归一到每 entry 方差 1/cols。
            // rank<短边时低秩；rank=短边时是两高斯矩阵之积（Fuss–Catalan 型谱，非 MP）。
            let rank = family.planted_rank;
            if rank == 0 {
                return Err(RsiError::Invalid("product_ab 需要 planted_rank≥1 作内维".into()));
            }
            let s = (1.0 / ((rank * cols) as f64)).powf(0.25);
            let b: Vec<f64> = (0..rows * rank).map(|_| normal(&mut rng) * s).collect();
            let c: Vec<f64> = (0..rank * cols).map(|_| normal(&mut rng) * s).collect();
            for row in 0..rows {
                for col in 0..cols {
                    let mut acc = 0.0;
                    for k in 0..rank {
                        acc += b[row * rank + k] * c[k * cols + col];
                    }
                    values[row * cols + col] = acc;
                }
            }
        }
        "block_diagonal_moe" => {
            // MoE 型：planted_rank 个专家块沿对角排列，每块 iid 高斯，非对角块为 0。
            // 谱是各块谱的并。要求专家数整除两边（实验选兼容宽度），不静默截断。
            let blocks = family.planted_rank;
            if blocks == 0 || rows % blocks != 0 || cols % blocks != 0 {
                return Err(RsiError::Invalid(format!(
                    "block_diagonal_moe 需 planted_rank(专家数) 整除 rows 与 cols；blocks={blocks}, {rows}x{cols}"
                )));
            }
            let scale = 1.0 / (cols as f64).sqrt();
            let br = rows / blocks;
            let bc = cols / blocks;
            for block in 0..blocks {
                for i in 0..br {
                    for j in 0..bc {
                        values[(block * br + i) * cols + block * bc + j] =
                            normal(&mut rng) * scale;
                    }
                }
            }
        }
        other => {
            return Err(RsiError::Invalid(format!(
                "未知 emergence 矩阵族 `{other}`；已注册为 iid_gaussian / low_rank_plus_noise / sparse_sign / toeplitz / product_ab / block_diagonal_moe"
            )))
        }
    }
    Ok(values)
}
