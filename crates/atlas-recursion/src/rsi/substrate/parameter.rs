use crate::rsi::env::RsiError;
use crate::rsi::tasks::{close, Rng};

use super::contract::{ParameterReading, SubstrateRequest};

/// f64 → bf16（round-to-nearest-even）→ f64。
fn to_bf16(value: f64) -> f64 {
    let f = value as f32;
    let bits = f.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb) & 0xFFFF_0000;
    f32::from_bits(rounded) as f64
}

pub(super) fn bf16_bits(value: f64) -> u32 {
    let f = value as f32;
    let bits = f.to_bits();
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7FFF + lsb) & 0xFFFF_0000) >> 16
}

pub(super) struct Standardizer {
    mean: Vec<f64>,
    std: Vec<f64>,
}

impl Standardizer {
    pub(super) fn fit(rows: &[Vec<f64>]) -> Self {
        let Some(first) = rows.first() else {
            return Self {
                mean: Vec::new(),
                std: Vec::new(),
            };
        };
        let d = first.len();
        let n = rows.len().max(1) as f64;
        let mut mean = vec![0.0; d];
        for row in rows {
            for (index, value) in row.iter().enumerate() {
                mean[index] += value;
            }
        }
        for value in &mut mean {
            *value /= n;
        }
        let mut variance = vec![0.0; d];
        for row in rows {
            for (index, value) in row.iter().enumerate() {
                variance[index] += (value - mean[index]) * (value - mean[index]);
            }
        }
        let std = variance
            .into_iter()
            .map(|value| {
                let value = (value / n).sqrt();
                if value > 0.0 {
                    value
                } else {
                    1.0
                }
            })
            .collect();
        Standardizer { mean, std }
    }

    pub(super) fn apply(&self, row: &[f64]) -> Vec<f64> {
        row.iter()
            .enumerate()
            .map(|(index, value)| (value - self.mean[index]) / self.std[index])
            .collect()
    }
}

pub(super) struct Mlp {
    pub(super) w1: Vec<f64>,
    pub(super) b1: Vec<f64>,
    pub(super) w2: Vec<f64>,
    pub(super) b2: f64,
}

impl Mlp {
    pub(super) fn init(input: usize, hidden: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed | 1);
        let scale1 = 1.0 / (input as f64).sqrt();
        let scale2 = 1.0 / (hidden as f64).sqrt();
        let uniform = |rng: &mut Rng, scale: f64| {
            (rng.below(2_000_001) as f64 / 1_000_000.0 - 1.0) * scale
        };
        let mut w1 = Vec::with_capacity(hidden * input);
        for _ in 0..hidden * input {
            w1.push(uniform(&mut rng, scale1));
        }
        let b1 = vec![0.0; hidden];
        let mut w2 = Vec::with_capacity(hidden);
        for _ in 0..hidden {
            w2.push(uniform(&mut rng, scale2));
        }
        Mlp {
            w1,
            b1,
            w2,
            b2: 0.0,
        }
    }

    pub(super) fn hidden(&self) -> usize {
        self.b1.len()
    }

    pub(super) fn forward(&self, x: &[f64]) -> (Vec<f64>, f64) {
        let h = self.hidden();
        let mut hidden = vec![0.0; h];
        for unit in 0..h {
            let mut total = self.b1[unit];
            for (index, value) in x.iter().enumerate() {
                total += self.w1[unit * x.len() + index] * value;
            }
            hidden[unit] = total.tanh();
        }
        let mut output = self.b2;
        for (unit, value) in hidden.iter().enumerate() {
            output += self.w2[unit] * value;
        }
        (hidden, output)
    }

    pub(super) fn words(&self, input: usize) -> usize {
        self.w1.len() + self.b1.len() + self.w2.len() + 1 + input * 2 + 2
    }
}

pub(super) fn train_mlp(
    mlp: &mut Mlp,
    train: &[(Vec<f64>, f64)],
    steps: u32,
    lr: f64,
) -> Result<(), RsiError> {
    let n = train.len().max(1) as f64;
    let input = train
        .first()
        .map(|(x, _)| x.len())
        .ok_or_else(|| RsiError::Invalid("MLP 训练集为空".into()))?;
    let hidden = mlp.hidden();
    let mut m_w1 = vec![0.0; mlp.w1.len()];
    let mut v_w1 = vec![0.0; mlp.w1.len()];
    let mut m_b1 = vec![0.0; mlp.b1.len()];
    let mut v_b1 = vec![0.0; mlp.b1.len()];
    let mut m_w2 = vec![0.0; mlp.w2.len()];
    let mut v_w2 = vec![0.0; mlp.w2.len()];
    let (mut m_b2, mut v_b2) = (0.0f64, 0.0f64);
    let (beta1, beta2, eps) = (0.9f64, 0.999f64, 1e-8f64);
    for step in 1..=steps as usize {
        let mut g_w1 = vec![0.0; mlp.w1.len()];
        let mut g_b1 = vec![0.0; mlp.b1.len()];
        let mut g_w2 = vec![0.0; mlp.w2.len()];
        let mut g_b2 = 0.0f64;
        for (x, target) in train {
            let (hidden_out, output) = mlp.forward(x);
            let d_out = 2.0 * (output - target) / n;
            g_b2 += d_out;
            for unit in 0..hidden {
                g_w2[unit] += d_out * hidden_out[unit];
                let d_pre = d_out * mlp.w2[unit] * (1.0 - hidden_out[unit] * hidden_out[unit]);
                g_b1[unit] += d_pre;
                for index in 0..input {
                    g_w1[unit * input + index] += d_pre * x[index];
                }
            }
        }
        let bias_correction1 = 1.0 - beta1.powi(step as i32);
        let bias_correction2 = 1.0 - beta2.powi(step as i32);
        let adam = |param: &mut f64, grad: f64, m: &mut f64, v: &mut f64| {
            *m = beta1 * *m + (1.0 - beta1) * grad;
            *v = beta2 * *v + (1.0 - beta2) * grad * grad;
            let m_hat = *m / bias_correction1;
            let v_hat = *v / bias_correction2;
            *param -= lr * m_hat / (v_hat.sqrt() + eps);
        };
        for (index, param) in mlp.w1.iter_mut().enumerate() {
            adam(param, g_w1[index], &mut m_w1[index], &mut v_w1[index]);
        }
        for (index, param) in mlp.b1.iter_mut().enumerate() {
            adam(param, g_b1[index], &mut m_b1[index], &mut v_b1[index]);
        }
        for (index, param) in mlp.w2.iter_mut().enumerate() {
            adam(param, g_w2[index], &mut m_w2[index], &mut v_w2[index]);
        }
        adam(&mut mlp.b2, g_b2, &mut m_b2, &mut v_b2);
    }
    Ok(())
}

pub(super) fn quantize_mlp(mlp: &mut Mlp) {
    for value in mlp.w1.iter_mut() {
        *value = to_bf16(*value);
    }
    for value in mlp.b1.iter_mut() {
        *value = to_bf16(*value);
    }
    for value in mlp.w2.iter_mut() {
        *value = to_bf16(*value);
    }
    mlp.b2 = to_bf16(mlp.b2);
}

fn mlp_bits(mlp: &Mlp, input: usize, weight_bits: u32) -> u64 {
    mlp.words(input) as u64 * weight_bits as u64
}

pub(super) fn rmse_and_exact(
    mlp: &Mlp,
    rows: &[(Vec<f64>, f64)],
    input_scale: &Standardizer,
    target_mean: f64,
    target_std: f64,
) -> (f64, f64) {
    let mut squared = 0.0;
    let mut exact = 0usize;
    for (raw, target) in rows {
        let x = input_scale.apply(raw);
        let (_, output) = mlp.forward(&x);
        let prediction = output * target_std + target_mean;
        let error = prediction - target;
        squared += error * error;
        if close(prediction, *target) {
            exact += 1;
        }
    }
    let n = rows.len().max(1) as f64;
    ((squared / n).sqrt(), exact as f64 / n)
}

pub(super) fn parameter_reading(
    mlp: &mut Mlp,
    train_rows: &[Vec<f64>],
    train_targets: &[f64],
    sealed_rows: &[Vec<f64>],
    sealed_targets: &[f64],
    request: &SubstrateRequest,
) -> Result<ParameterReading, RsiError> {
    let input_scale = Standardizer::fit(train_rows);
    let train_mean = mean(train_targets);
    let train_std = std(train_targets, train_mean);
    let mut train_pairs = Vec::with_capacity(train_rows.len());
    for (row, target) in train_rows.iter().zip(train_targets.iter()) {
        train_pairs.push((input_scale.apply(row), (target - train_mean) / train_std));
    }
    train_mlp(mlp, &train_pairs, request.steps, request.lr)?;
    quantize_mlp(mlp);
    let train_raw: Vec<(Vec<f64>, f64)> = train_rows
        .iter()
        .zip(train_targets.iter())
        .map(|(row, target)| (row.clone(), *target))
        .collect();
    let (train_rmse, _) =
        rmse_and_exact(mlp, &train_raw, &input_scale, train_mean, train_std);
    let sealed_raw: Vec<(Vec<f64>, f64)> = sealed_rows
        .iter()
        .zip(sealed_targets.iter())
        .map(|(row, target)| (row.clone(), *target))
        .collect();
    let (sealed_rmse, sealed_exact) =
        rmse_and_exact(mlp, &sealed_raw, &input_scale, train_mean, train_std);
    let input = train_rows
        .first()
        .map(Vec::len)
        .ok_or_else(|| RsiError::Invalid("parameter_reading 训练集为空".into()))?;
    Ok(ParameterReading {
        words: mlp.words(input),
        bits: mlp_bits(mlp, input, request.accounting.weight_bits),
        steps: request.steps,
        train_ops: request.steps as u64 * mlp.words(input) as u64,
        train_rmse,
        sealed_rmse,
        sealed_exact,
    })
}

pub(super) fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len().max(1) as f64
}

pub(super) fn std(values: &[f64], mean: f64) -> f64 {
    let variance = values
        .iter()
        .map(|value| (value - mean) * (value - mean))
        .sum::<f64>()
        / values.len().max(1) as f64;
    let value = variance.sqrt();
    if value > 0.0 {
        value
    } else {
        1.0
    }
}
