//! 合成 BF16 模型：真实前向、真实梯度、真实更新，体积可控。
//!
//! 与 [`crate::rsi::tasks`] 里按构造写下真值的种植模型不同，这里的对象是**训练出来的**：
//!
//! - 参数以 **BF16 位模式**存储（round-to-nearest-even），每个训练步写回
//!   `θ ← bf16(θ − η∇L)`；前向 / 反向在 f64 上累加，所以数值量级只受 BF16 可表示范围限制，
//!   不是「按公式摆好的一堆数」；
//! - 训练集是合成的 Token 序列，标签由「平均 token id 是否超过词表中点」给出；
//!   模型对训练集真实发生反应——固定探针集上的损失下降、准确率上升；
//! - 训练完成后把**训练过程的中间张量**交给测量面：权重、梯度、参数增量、激活协方差、
//!   权重 Gram、梯度 Gram。Atlas 公式库测量这些张量，RSI 候选空间因此仍然只有 Atlas 公式。
//!
//! 这里没有外部真实模型，也没有第二套算子表；反向传播是手写的——不能借 Atlas 的 AD，
//! 否则测量对象和测量仪器同源。真值走独立参考路径：`mean_abs` 直接逐元素求和，
//! 特征值用本文件的 Jacobi，不复用 `atlas-formula` 的内核。
//!
//! 体积由配置决定：默认配置 182 个 BF16 权重（364 字节），[`SimConfig::wide`]
//! 约 12.7M 个权重（约 25 MB）。体积不改变协议，只改变可测量的张量数量。

use std::collections::BTreeSet;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::rsi::env::RsiError;
use crate::rsi::tasks::{
    Rng, RsiModelSpec, RsiTask, RsiTaskFamily, RsiTensor, TASK_BOTTOM_EIGEN, TASK_MEAN_ABS,
    TASK_MEDIAN_EIGEN, TASK_SPECTRAL_GAP, TASK_TOP_EIGEN, TASK_TRACE,
};

pub mod runtime;
pub use atlas_weights::model::{bf16_quantize, bf16_to_f32};

/// 观测张量角色：词嵌入（非对称，`mean_abs`）。
const ROLE_EMBED: &str = "embed_tokens";
/// 观测张量角色：第一层权重的参数增量（非对称，`mean_abs`）。
const ROLE_DELTA: &str = "mlp.delta";
/// 观测张量角色：第一层权重的梯度（非对称，`mean_abs`）。
const ROLE_GRAD: &str = "mlp.grad";
/// 观测张量角色：激活协方差（对称，谱任务）。
const ROLE_ACT_COV: &str = "mlp.act_cov";
/// 观测张量角色：第一层权重的 Gram（对称，谱任务）。
const ROLE_PARAM_GRAM: &str = "mlp.param_gram";
/// 观测张量角色：梯度的 Gram（对称，谱任务）。
const ROLE_GRAD_GRAM: &str = "mlp.grad_gram";
/// 每个训练步产出的观测张量数。
const SIM_ROLES: usize = 6;

/// 合成 BF16 模型的配置。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SimConfig {
    /// 初始化种子。
    pub seed: u64,
    /// 词表大小。
    pub vocab: usize,
    /// 序列长度。
    pub seq_len: usize,
    /// 隐藏维（谱任务要求奇数）。
    pub hidden: usize,
    /// 分类数。
    pub classes: usize,
    /// 学习率。
    pub learning_rate: f64,
    /// 训练步数。
    pub steps: u32,
    /// 每步批大小。
    pub batch: usize,
    /// 初始化幅度。
    pub init_scale: f64,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            seed: 0,
            vocab: 8,
            seq_len: 4,
            hidden: 9,
            classes: 2,
            learning_rate: 2.0,
            steps: 32,
            batch: 16,
            init_scale: 0.35,
        }
    }
}

impl SimConfig {
    /// 一个几十 MB 的配置：约 12.7M 个 BF16 权重。
    ///
    /// 只用于声明体积可达规模，不在测试里分配或训练。
    pub fn wide() -> Self {
        Self {
            vocab: 4096,
            seq_len: 8,
            hidden: 2048,
            classes: 64,
            init_scale: 0.05,
            steps: 1,
            batch: 8,
            ..Self::default()
        }
    }

    /// 参数个数（不含任何缓存）。
    pub fn parameter_count(&self) -> usize {
        self.vocab * self.hidden
            + self.hidden * self.hidden
            + self.hidden
            + self.classes * self.hidden
            + self.classes
    }

    /// 参数字节数：每个权重 2 字节（BF16）。
    pub fn parameter_bytes(&self) -> usize {
        self.parameter_count() * 2
    }

    fn validate(&self) -> Result<(), RsiError> {
        if self.vocab < 2 {
            return Err(RsiError::Invalid(format!(
                "合成模型词表 {} 太小（至少 2）",
                self.vocab
            )));
        }
        if self.seq_len == 0 {
            return Err(RsiError::Invalid("合成模型序列长度不能为 0".into()));
        }
        if self.hidden < 2 {
            return Err(RsiError::Invalid(format!(
                "合成模型隐藏维 {} 太小（至少 2）",
                self.hidden
            )));
        }
        if self.classes < 2 {
            return Err(RsiError::Invalid(format!(
                "合成模型分类数 {} 太小（至少 2）",
                self.classes
            )));
        }
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err(RsiError::Invalid(format!(
                "合成模型学习率 {} 非法",
                self.learning_rate
            )));
        }
        if self.steps == 0 {
            return Err(RsiError::Invalid("合成模型训练步数不能为 0".into()));
        }
        if self.batch == 0 {
            return Err(RsiError::Invalid("合成模型批大小不能为 0".into()));
        }
        if !self.init_scale.is_finite() || self.init_scale <= 0.0 {
            return Err(RsiError::Invalid(format!(
                "合成模型初始化幅度 {} 非法",
                self.init_scale
            )));
        }
        Ok(())
    }
}

/// 把一个 f32 舍入到最近的 BF16 可表示值，仍以 f32 返回。
pub fn bf16_round(value: f32) -> f32 {
    bf16_to_f32(bf16_quantize(value))
}

/// 一条合成训练样本。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimSample {
    /// Token id 序列。
    pub tokens: Vec<usize>,
    /// 标签（`synthetic_label` 的输出）。
    pub label: usize,
}

/// 单个训练步的读数。
#[derive(Debug, Clone, PartialEq)]
pub struct SimStep {
    /// 步号（从 0 开始）。
    pub step: u32,
    /// 本步批损失。
    pub loss: f64,
    /// 本步批准确率。
    pub accuracy: f64,
}

/// 一个训练步之后可被 Atlas 测量的张量快照。
#[derive(Debug, Clone, PartialEq)]
pub struct SimSnapshot {
    /// 步号。
    pub step: u32,
    /// 词嵌入矩阵 `V × H`。
    pub embedding: Vec<f64>,
    /// 第一层权重的参数增量 `H × H`（训练后 − 训练前）。
    pub delta_w1: Vec<f64>,
    /// 第一层权重的平均梯度 `H × H`。
    pub grad_w1: Vec<f64>,
    /// 激活协方差 `H × H`（对称）。
    pub act_cov: Vec<f64>,
    /// 第一层权重的 Gram `W1ᵀW1`（对称）。
    pub param_gram: Vec<f64>,
    /// 梯度的 Gram `GᵀG`（对称）。
    pub grad_gram: Vec<f64>,
}

/// 一次训练的全部读数。
#[derive(Debug, Clone, PartialEq)]
pub struct SimTraining {
    /// 逐步读数。
    pub steps: Vec<SimStep>,
    /// 固定探针集上的初始损失。
    pub initial_loss: f64,
    /// 固定探针集上的最终损失。
    pub final_loss: f64,
    /// 固定探针集上的初始准确率。
    pub initial_accuracy: f64,
    /// 固定探针集上的最终准确率。
    pub final_accuracy: f64,
    /// 逐步张量快照。
    pub snapshots: Vec<SimSnapshot>,
}

/// 一份评估读数。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimEvaluation {
    /// 平均损失。
    pub loss: f64,
    /// 准确率。
    pub accuracy: f64,
}

/// 反量化后的参数（f64 计算视图）。
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct DequantizedParams {
    pub(crate) embed: Vec<f64>,
    pub(crate) w1: Vec<f64>,
    pub(crate) b1: Vec<f64>,
    pub(crate) w2: Vec<f64>,
    pub(crate) b2: Vec<f64>,
}

/// 一份梯度（与参数同形）。
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Grads {
    pub(crate) embed: Vec<f64>,
    pub(crate) w1: Vec<f64>,
    pub(crate) b1: Vec<f64>,
    pub(crate) w2: Vec<f64>,
    pub(crate) b2: Vec<f64>,
}

impl Grads {
    fn zero(config: &SimConfig) -> Self {
        Self {
            embed: vec![0.0; config.vocab * config.hidden],
            w1: vec![0.0; config.hidden * config.hidden],
            b1: vec![0.0; config.hidden],
            w2: vec![0.0; config.classes * config.hidden],
            b2: vec![0.0; config.classes],
        }
    }
}

/// 以 BF16 位模式存储的参数。
#[derive(Debug, Clone, PartialEq)]
struct Params {
    embed: Vec<u16>,
    w1: Vec<u16>,
    b1: Vec<u16>,
    w2: Vec<u16>,
    b2: Vec<u16>,
}

/// 前向中间量。
struct Forward {
    h: Vec<f64>,
    z1: Vec<f64>,
    a: Vec<f64>,
    logits: Vec<f64>,
}

fn uniform(rng: &mut Rng, scale: f64) -> f64 {
    let unit = (rng.next() >> 11) as f64 / (1u64 << 53) as f64;
    (2.0 * unit - 1.0) * scale
}

fn gelu(x: f64) -> f64 {
    let c = (2.0 / std::f64::consts::PI).sqrt();
    let u = c * (x + 0.044_715 * x * x * x);
    0.5 * x * (1.0 + u.tanh())
}

fn gelu_grad(x: f64) -> f64 {
    let c = (2.0 / std::f64::consts::PI).sqrt();
    let u = c * (x + 0.044_715 * x * x * x);
    let t = u.tanh();
    0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * c * (1.0 + 3.0 * 0.044_715 * x * x)
}

fn softmax(logits: &[f64]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut exps: Vec<f64> = logits.iter().map(|value| (value - max).exp()).collect();
    let sum: f64 = exps.iter().sum();
    for value in &mut exps {
        *value /= sum;
    }
    exps
}

/// 合成的标签规则：平均 token id 是否达到词表中点。
pub fn synthetic_label(config: &SimConfig, tokens: &[usize]) -> usize {
    let total: usize = tokens.iter().sum();
    if total * 2 >= tokens.len() * (config.vocab - 1) {
        1
    } else {
        0
    }
}

/// 生成一批合成样本。
pub(crate) fn synthetic_dataset(
    config: &SimConfig,
    rng: &mut Rng,
    count: usize,
) -> Vec<SimSample> {
    (0..count)
        .map(|_| {
            let tokens: Vec<usize> = (0..config.seq_len)
                .map(|_| rng.below(config.vocab as u64) as usize)
                .collect();
            let label = synthetic_label(config, &tokens);
            SimSample { tokens, label }
        })
        .collect()
}

fn forward(config: &SimConfig, params: &DequantizedParams, tokens: &[usize]) -> Forward {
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
fn sample_loss(config: &SimConfig, params: &DequantizedParams, sample: &SimSample) -> f64 {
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

/// 一个合成 BF16 模型。
#[derive(Debug, Clone, PartialEq)]
pub struct SimModel {
    config: SimConfig,
    params: Params,
}

impl SimModel {
    /// 按配置初始化（参数按 BF16 量化后存位模式）。
    pub fn new(config: SimConfig) -> Result<Self, RsiError> {
        config.validate()?;
        let mut rng = Rng::new(config.seed ^ 0x9E37_79B9_7F4A_7C15);
        let scale = config.init_scale;
        let embed = (0..config.vocab * config.hidden)
            .map(|_| bf16_quantize(uniform(&mut rng, scale) as f32))
            .collect();
        let w1 = (0..config.hidden * config.hidden)
            .map(|_| bf16_quantize(uniform(&mut rng, scale) as f32))
            .collect();
        let b1 = (0..config.hidden)
            .map(|_| bf16_quantize(uniform(&mut rng, scale * 0.1) as f32))
            .collect();
        let w2 = (0..config.classes * config.hidden)
            .map(|_| bf16_quantize(uniform(&mut rng, scale) as f32))
            .collect();
        let b2 = (0..config.classes)
            .map(|_| bf16_quantize(uniform(&mut rng, scale * 0.1) as f32))
            .collect();
        Ok(Self {
            config,
            params: Params {
                embed,
                w1,
                b1,
                w2,
                b2,
            },
        })
    }

    /// 用一份反量化参数构造模型（参数会被重新量化成 BF16）。
    pub(crate) fn from_dequantized(
        config: SimConfig,
        params: DequantizedParams,
    ) -> Result<Self, RsiError> {
        config.validate()?;
        let quantize = |values: Vec<f64>| -> Vec<u16> {
            values
                .into_iter()
                .map(|value| bf16_quantize(value as f32))
                .collect()
        };
        Ok(Self {
            config,
            params: Params {
                embed: quantize(params.embed),
                w1: quantize(params.w1),
                b1: quantize(params.b1),
                w2: quantize(params.w2),
                b2: quantize(params.b2),
            },
        })
    }

    /// 配置。
    pub fn config(&self) -> &SimConfig {
        &self.config
    }

    /// 参数个数。
    pub fn parameter_count(&self) -> usize {
        self.config.parameter_count()
    }

    /// 参数字节数（每个 BF16 权重 2 字节）。
    pub fn parameter_bytes(&self) -> usize {
        self.config.parameter_bytes()
    }

    /// 反量化视图。
    pub(crate) fn dequantized(&self) -> DequantizedParams {
        let dequant = |bits: &[u16]| -> Vec<f64> {
            bits.iter().map(|value| bf16_to_f32(*value) as f64).collect()
        };
        DequantizedParams {
            embed: dequant(&self.params.embed),
            w1: dequant(&self.params.w1),
            b1: dequant(&self.params.b1),
            w2: dequant(&self.params.w2),
            b2: dequant(&self.params.b2),
        }
    }

    /// 在给定参数视图上的一条样本损失（测试用的独立入口）。
    #[cfg(test)]
    pub(crate) fn loss_of(&self, params: &DequantizedParams, sample: &SimSample) -> f64 {
        sample_loss(&self.config, params, sample)
    }

    /// 前向 logits；`tokens` 越界是具名拒绝。
    pub fn logits(&self, tokens: &[usize]) -> Result<Vec<f64>, RsiError> {
        Ok(self.forward_tokens(tokens)?.logits)
    }

    fn forward_tokens(&self, tokens: &[usize]) -> Result<Forward, RsiError> {
        if tokens.is_empty() {
            return Err(RsiError::Invalid("合成模型前向需要非空 token 序列".into()));
        }
        if tokens.iter().any(|token| *token >= self.config.vocab) {
            return Err(RsiError::Invalid(format!(
                "token id 越界（词表 {}）",
                self.config.vocab
            )));
        }
        Ok(forward(&self.config, &self.dequantized(), tokens))
    }

    /// 在给定数据上的平均损失与准确率。
    pub fn evaluate(&self, data: &[SimSample]) -> SimEvaluation {
        if data.is_empty() {
            return SimEvaluation {
                loss: 0.0,
                accuracy: 0.0,
            };
        }
        let params = self.dequantized();
        let mut total = 0.0;
        let mut hits = 0;
        for sample in data {
            let forward = forward(&self.config, &params, &sample.tokens);
            let probs = softmax(&forward.logits);
            total += -(probs[sample.label].max(1e-300)).ln();
            let mut best = 0;
            for class in 1..forward.logits.len() {
                if forward.logits[class] > forward.logits[best] {
                    best = class;
                }
            }
            if best == sample.label {
                hits += 1;
            }
        }
        SimEvaluation {
            loss: total / data.len() as f64,
            accuracy: hits as f64 / data.len() as f64,
        }
    }

    /// 一批样本的平均损失、平均梯度与激活协方差。
    pub(crate) fn gradients(&self, batch: &[SimSample]) -> (f64, Grads, Vec<f64>) {
        let config = &self.config;
        let width = config.hidden;
        let params = self.dequantized();
        let mut grads = Grads::zero(config);
        let mut covariance = vec![0.0; width * width];
        let mut total = 0.0;
        let share = 1.0 / batch.len() as f64;
        for sample in batch {
            let forward = forward(config, &params, &sample.tokens);
            let probs = softmax(&forward.logits);
            total += -(probs[sample.label].max(1e-300)).ln();
            for row in 0..width {
                for column in 0..width {
                    covariance[row * width + column] += forward.a[row] * forward.a[column];
                }
            }
            let mut d_logits = probs;
            d_logits[sample.label] -= 1.0;
            for value in &mut d_logits {
                *value *= share;
            }
            let mut d_a = vec![0.0; width];
            for class in 0..config.classes {
                grads.b2[class] += d_logits[class];
                for index in 0..width {
                    grads.w2[class * width + index] += d_logits[class] * forward.a[index];
                    d_a[index] += params.w2[class * width + index] * d_logits[class];
                }
            }
            let mut d_h = vec![0.0; width];
            for row in 0..width {
                let d_z1 = d_a[row] * gelu_grad(forward.z1[row]);
                grads.b1[row] += d_z1;
                for column in 0..width {
                    grads.w1[row * width + column] += d_z1 * forward.h[column];
                }
                for column in 0..width {
                    d_h[column] += params.w1[row * width + column] * d_z1;
                }
            }
            let token_share = 1.0 / sample.tokens.len() as f64;
            for &token in &sample.tokens {
                for index in 0..width {
                    grads.embed[token * width + index] += d_h[index] * token_share;
                }
            }
        }
        for value in &mut covariance {
            *value *= share;
        }
        (total * share, grads, covariance)
    }

    /// 写回 `θ ← bf16(θ − η∇L)`。
    fn apply_grads(&mut self, grads: &Grads) {
        let rate = self.config.learning_rate;
        let update = |bits: &mut [u16], grad: &[f64]| {
            for (slot, value) in bits.iter_mut().zip(grad) {
                let current = bf16_to_f32(*slot) as f64;
                let next = current - rate * value;
                *slot = bf16_quantize(next as f32);
            }
        };
        update(&mut self.params.embed, &grads.embed);
        update(&mut self.params.w1, &grads.w1);
        update(&mut self.params.b1, &grads.b1);
        update(&mut self.params.w2, &grads.w2);
        update(&mut self.params.b2, &grads.b2);
    }

    /// 训练：每步新采一批样本，记录损失、准确率与可测量张量。
    ///
    /// 探针集固定（`seed ^ 0xA11C...`），所以 `initial_loss → final_loss` 是同一批数据上的
    /// 前后对比，不是两个不同批次的噪声。
    pub fn train(&mut self) -> SimTraining {
        let config = self.config.clone();
        let probe = synthetic_dataset(
            &config,
            &mut Rng::new(config.seed ^ 0xA11C_E55E_ED00_0001),
            config.batch.max(8) * 4,
        );
        let initial = self.evaluate(&probe);
        let mut rng = Rng::new(config.seed ^ 0x5EED_0000_0000_0001);
        let mut steps = Vec::new();
        let mut snapshots = Vec::new();
        for step in 0..config.steps {
            let batch = synthetic_dataset(&config, &mut rng, config.batch);
            let (loss, grads, covariance) = self.gradients(&batch);
            let before = self.dequantized().w1;
            self.apply_grads(&grads);
            let params = self.dequantized();
            let delta: Vec<f64> = params
                .w1
                .iter()
                .zip(&before)
                .map(|(after, prior)| after - prior)
                .collect();
            let accuracy = self.evaluate(&batch).accuracy;
            snapshots.push(SimSnapshot {
                step,
                embedding: params.embed.clone(),
                delta_w1: delta,
                grad_w1: grads.w1.clone(),
                act_cov: covariance,
                param_gram: gram(&params.w1, config.hidden),
                grad_gram: gram(&grads.w1, config.hidden),
            });
            steps.push(SimStep {
                step,
                loss,
                accuracy,
            });
        }
        let final_eval = self.evaluate(&probe);
        SimTraining {
            steps,
            initial_loss: initial.loss,
            final_loss: final_eval.loss,
            initial_accuracy: initial.accuracy,
            final_accuracy: final_eval.accuracy,
            snapshots,
        }
    }
}

/// 生成一个合成模型任务族。
///
/// 训练一个独立的 BF16 模型（种子由 `seed` 决定），把逐步快照变成任务：
/// 非对称张量走 `mean_abs`，对称张量走 4 种谱任务。张量名带步号与种子，
/// 因此跨族不重叠；训练步数按 `size` 放大，保证每个族都能取到 `size` 个不同张量。
pub(crate) fn sim_family(
    seed: u64,
    difficulty: u32,
    size: usize,
    forbidden: &BTreeSet<String>,
) -> RsiTaskFamily {
    let needed = (size + forbidden.len() + SIM_ROLES - 1) / SIM_ROLES;
    let config = SimConfig {
        seed,
        steps: SimConfig::default().steps.max(needed.max(1) as u32),
        init_scale: 0.35 * (1.0 + 0.25 * difficulty as f64),
        ..SimConfig::default()
    };
    let mut model = SimModel::new(config.clone()).expect("默认合成模型配置合法");
    let training = model.train();

    let mut tasks: Vec<RsiTask> = Vec::with_capacity(size);
    'outer: for snapshot in &training.snapshots {
        let step = snapshot.step;
        let prefix = format!("model@{seed:016x}.step{step:03}");
        let width = config.hidden;
        let candidates: [(&str, &str, usize, usize, &[f64]); SIM_ROLES] = [
            (
                TASK_MEAN_ABS,
                ROLE_EMBED,
                config.vocab,
                width,
                &snapshot.embedding,
            ),
            (TASK_MEAN_ABS, ROLE_DELTA, width, width, &snapshot.delta_w1),
            (TASK_MEAN_ABS, ROLE_GRAD, width, width, &snapshot.grad_w1),
            (TASK_TOP_EIGEN, ROLE_ACT_COV, width, width, &snapshot.act_cov),
            (
                TASK_BOTTOM_EIGEN,
                ROLE_PARAM_GRAM,
                width,
                width,
                &snapshot.param_gram,
            ),
            (
                TASK_MEDIAN_EIGEN,
                ROLE_GRAD_GRAM,
                width,
                width,
                &snapshot.grad_gram,
            ),
        ];
        for (kind, role, rows, columns, data) in candidates {
            let name = format!("{prefix}.{role}.weight");
            if forbidden.contains(&name) {
                continue;
            }
            let truth = reference_truth(kind, rows, columns, data);
            tasks.push(RsiTask {
                id: format!("{kind}@{name}"),
                kind: kind.into(),
                tensor: RsiTensor {
                    name,
                    rows,
                    cols: columns,
                    data: data.to_vec(),
                },
                truth,
            });
            if tasks.len() == size {
                break 'outer;
            }
        }
    }
    assert_eq!(
        tasks.len(),
        size,
        "合成模型族的训练步数不足以产出 {size} 个不同张量"
    );
    RsiTaskFamily {
        seed,
        difficulty,
        model: RsiModelSpec {
            seed,
            d_model: config.hidden,
            layers: 3,
        },
        tasks,
    }
}
