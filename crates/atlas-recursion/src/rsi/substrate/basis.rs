use crate::rsi::env::RsiError;
use crate::rsi::tasks::{close, Rng};

use super::contract::Accounting;
use super::parameter::{mean, std, Standardizer};

pub(super) struct Basis {
    w: Vec<f64>,
    b: Vec<f64>,
}

impl Basis {
    pub(super) fn init(input: usize, width: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed | 1);
        let scale = 1.0 / (input as f64).sqrt();
        let mut w = Vec::with_capacity(width * input);
        for _ in 0..width * input {
            w.push((rng.below(2_000_001) as f64 / 1_000_000.0 - 1.0) * scale);
        }
        let mut b = Vec::with_capacity(width);
        for _ in 0..width {
            b.push((rng.below(2_000_001) as f64 / 1_000_000.0 - 1.0) * scale);
        }
        Basis { w, b }
    }

    pub(super) fn features(&self, x: &[f64]) -> Vec<f64> {
        let width = self.b.len();
        let input = x.len();
        (0..width)
            .map(|unit| {
                let mut total = self.b[unit];
                for index in 0..input {
                    total += self.w[unit * input + index] * x[index];
                }
                total.tanh()
            })
            .collect()
    }
}

fn solve_linear(mut a: Vec<f64>, mut b: Vec<f64>, n: usize) -> Vec<f64> {
    for column in 0..n {
        let mut pivot = column;
        for row in (column + 1)..n {
            if a[row * n + column].abs() > a[pivot * n + column].abs() {
                pivot = row;
            }
        }
        if pivot != column {
            for index in 0..n {
                a.swap(column * n + index, pivot * n + index);
            }
            b.swap(column, pivot);
        }
        let diagonal = a[column * n + column];
        if diagonal.abs() < 1e-12 {
            continue;
        }
        for index in column..n {
            a[column * n + index] /= diagonal;
        }
        b[column] /= diagonal;
        for row in 0..n {
            if row == column {
                continue;
            }
            let factor = a[row * n + column];
            if factor == 0.0 {
                continue;
            }
            for index in column..n {
                a[row * n + index] -= factor * a[column * n + index];
            }
            b[row] -= factor * b[column];
        }
    }
    b
}

pub(super) struct Ridge {
    basis: Basis,
    pub(super) weights: Vec<f64>,
    input_scale: Standardizer,
    target_mean: f64,
    target_std: f64,
}

impl Ridge {
    pub(super) fn fit(
        basis: Basis,
        train_rows: &[Vec<f64>],
        train_targets: &[f64],
        lambda: f64,
    ) -> Result<Self, RsiError> {
        let input_scale = Standardizer::fit(train_rows);
        let target_mean = mean(train_targets);
        let target_std = std(train_targets, target_mean);
        let features: Vec<Vec<f64>> = train_rows
            .iter()
            .map(|row| basis.features(&input_scale.apply(row)))
            .collect();
        let width = basis.b.len();
        let mut gram = vec![0.0; (width + 1) * (width + 1)];
        let mut rhs = vec![0.0; width + 1];
        for (row, target) in features.iter().zip(train_targets.iter()) {
            let mut design = vec![1.0f64];
            design.extend_from_slice(row);
            let scaled = (target - target_mean) / target_std;
            for i in 0..=width {
                rhs[i] += design[i] * scaled;
                for j in 0..=width {
                    gram[i * (width + 1) + j] += design[i] * design[j];
                }
            }
        }
        for i in 1..=width {
            gram[i * (width + 1) + i] += lambda;
        }
        let weights = solve_linear(gram, rhs, width + 1);
        Ok(Ridge {
            basis,
            weights,
            input_scale,
            target_mean,
            target_std,
        })
    }

    pub(super) fn predict(&self, row: &[f64]) -> f64 {
        let features = self.basis.features(&self.input_scale.apply(row));
        let mut total = self.weights[0];
        for (index, value) in features.iter().enumerate() {
            total += self.weights[index + 1] * value;
        }
        total * self.target_std + self.target_mean
    }

    pub(super) fn rmse_and_exact(&self, rows: &[Vec<f64>], targets: &[f64]) -> (f64, f64) {
        let mut squared = 0.0;
        let mut exact = 0usize;
        for (row, target) in rows.iter().zip(targets.iter()) {
            let prediction = self.predict(row);
            let error = prediction - target;
            squared += error * error;
            if close(prediction, *target) {
                exact += 1;
            }
        }
        let n = rows.len().max(1) as f64;
        ((squared / n).sqrt(), exact as f64 / n)
    }

    pub(super) fn words(&self, input: usize, accounting: &Accounting) -> u64 {
        accounting.seed_bits
            + (self.basis.b.len() + 1) as u64 * accounting.weight_bits as u64
            + (input * 2 + 2) as u64 * accounting.weight_bits as u64
    }
}
