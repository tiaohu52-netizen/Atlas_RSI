use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::rsi::env::RsiError;
use crate::rsi::tasks::Rng;

use super::numeric::{forward, gelu_grad, gram, Forward};
use super::{bf16_quantize, bf16_to_f32, softmax, uniform};

#[cfg(test)]
use super::numeric::sample_loss;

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

    pub(super) fn forward_tokens(&self, tokens: &[usize]) -> Result<Forward, RsiError> {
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
