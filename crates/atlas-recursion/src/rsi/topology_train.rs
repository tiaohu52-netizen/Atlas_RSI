//! 真实拓扑上的训练动力学：在导入的架构 FFN 栈上跑手写 BF16 反传，测梯度结构。
//!
//! 宗旨：loss 大小无关（Atlas 测结构非性能）。本模块不声称模型训练得好——它把真实拓扑
//! 的 **残差 SwiGLU FFN 栈**（层数 / hidden / intermediate 来自 [`Architecture`]）当测量对象，
//! 填虚构种植参数，跑真实前向 / 反向 / BF16 更新，测**逐层梯度动力学结构**：
//!
//! - 梯度 Frobenius 范数（梯度幅度沿深度的分布）；
//! - 权重 Gram 顶特征值（独立 Jacobi，不复用 atlas-formula 内核）；
//! - 一步 BF16 更新后的增量范数（量化下的真实更新幅度）。
//!
//! 反传正确性由**中心有限差分**独立校验（见测试）——这是手写 AD 的金标准独立参照。
//! 注意力机制只由 [`crate::rsi::architecture`] 的结构读数刻画，不在此训练（证书排除）。
//! 报告内嵌请求，[`topology_train_violations`] 重跑逐字段比对。

use atlas_foundry::{Architecture, TruthRow};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::contract::{canonical, sha256_text};
use crate::rsi::architecture::{TopologyRealCertificate, LOSS_RELEVANCE_NONE, PARAMS_FICTIONAL};
use crate::rsi::env::RsiError;
use crate::rsi::sim::{bf16_quantize, bf16_to_f32, gram, symmetric_eigenvalues};
use crate::rsi::tasks::Rng;

/// 训练动力学报告契约 id。
pub const SCHEMA_TOPOLOGY_TRAIN: &str = "atlas.topology_train/1";
/// Typed port for the existing TopologyTrainRequest payload.
pub const SCHEMA_TOPOLOGY_TRAIN_REQUEST: &str = "atlas.topology_train_request/1";

/// 训练请求：真实拓扑 + 虚构参数 + 训练旋钮。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TopologyTrainRequest {
    /// 拓扑来源标识。
    pub source: String,
    /// 真实架构拓扑（FFN 栈由此派生）。
    pub architecture: Architecture,
    /// 虚构参数种植种子。
    pub seed: u64,
    /// 学习率。
    pub learning_rate: f64,
    /// 训练步数。
    pub steps: u32,
    /// 批大小。
    pub batch: usize,
    /// 分类数（读出 head）。
    pub classes: usize,
    /// 初始化幅度。
    pub init_scale: f64,
}

impl TopologyTrainRequest {
    /// 派生维度。
    pub fn dims(&self) -> Dims {
        let first = &self.architecture.blocks[0];
        let hidden = first.d_model as usize;
        let intermediate = (first.mlp_ratio * first.d_model as f64).round() as usize;
        Dims {
            hidden,
            intermediate,
            layers: self.architecture.blocks.len(),
            vocab: self.architecture.vocab_size as usize,
            classes: self.classes,
        }
    }

    /// 结构校验。
    pub fn validate(&self) -> Result<(), RsiError> {
        if self.source.trim().is_empty() {
            return Err(RsiError::Invalid("source 不能为空".into()));
        }
        if self.architecture.blocks.is_empty() {
            return Err(RsiError::Invalid("架构至少要有一个 block".into()));
        }
        let dims = self.dims();
        if dims.hidden == 0 || dims.intermediate == 0 || dims.vocab == 0 || dims.classes == 0 {
            return Err(RsiError::Invalid("hidden / intermediate / vocab / classes 必须为正".into()));
        }
        if self.batch == 0 || self.steps == 0 {
            return Err(RsiError::Invalid("batch / steps 必须为正".into()));
        }
        if self.learning_rate <= 0.0 || self.init_scale <= 0.0 {
            return Err(RsiError::Invalid("learning_rate / init_scale 必须为正".into()));
        }
        Ok(())
    }
}

/// 派生维度。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dims {
    /// 隐藏维。
    pub hidden: usize,
    /// FFN 中间维。
    pub intermediate: usize,
    /// 层数。
    pub layers: usize,
    /// 词表。
    pub vocab: usize,
    /// 分类数。
    pub classes: usize,
}

/// 反量化后的训练参数（f64 计算）。
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct TrainParams {
    pub embed: Vec<f64>,
    pub wg: Vec<Vec<f64>>,
    pub wu: Vec<Vec<f64>>,
    pub wd: Vec<Vec<f64>>,
    pub wr: Vec<f64>,
}

/// 梯度。
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Grads {
    pub dembed: Vec<f64>,
    pub dwg: Vec<Vec<f64>>,
    pub dwu: Vec<Vec<f64>>,
    pub dwd: Vec<Vec<f64>>,
    pub dwr: Vec<f64>,
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f64) -> f64 {
    x * sigmoid(x)
}

fn silu_grad(x: f64) -> f64 {
    let s = sigmoid(x);
    s * (1.0 + x * (1.0 - s))
}

fn uniform(rng: &mut Rng, scale: f64) -> f64 {
    let unit = (rng.next() >> 11) as f64 / (1u64 << 53) as f64;
    (unit * 2.0 - 1.0) * scale
}

fn quantize(values: Vec<f64>) -> Vec<u16> {
    values.into_iter().map(|v| bf16_quantize(v as f32)).collect()
}

fn dequantize(bits: &[u16]) -> Vec<f64> {
    bits.iter().map(|b| bf16_to_f32(*b) as f64).collect()
}

/// 按种子初始化虚构参数（BF16 位模式存储 → 反量化）。
pub(crate) fn init_params(request: &TopologyTrainRequest) -> TrainParams {
    let dims = request.dims();
    let mut rng = Rng::new(request.seed ^ 0x9E37_79B9_7F4A_7C15);
    let scale = request.init_scale;
    let embed = dequantize(&quantize(
        (0..dims.vocab * dims.hidden).map(|_| uniform(&mut rng, scale)).collect(),
    ));
    let mut wg = Vec::new();
    let mut wu = Vec::new();
    let mut wd = Vec::new();
    for _ in 0..dims.layers {
        wg.push(dequantize(&quantize(
            (0..dims.intermediate * dims.hidden).map(|_| uniform(&mut rng, scale)).collect(),
        )));
        wu.push(dequantize(&quantize(
            (0..dims.intermediate * dims.hidden).map(|_| uniform(&mut rng, scale)).collect(),
        )));
        wd.push(dequantize(&quantize(
            (0..dims.hidden * dims.intermediate).map(|_| uniform(&mut rng, scale)).collect(),
        )));
    }
    let wr = dequantize(&quantize(
        (0..dims.classes * dims.hidden).map(|_| uniform(&mut rng, scale)).collect(),
    ));
    TrainParams { embed, wg, wu, wd, wr }
}

/// 确定性合成样本（token 序列 + 标签）。
pub(crate) fn samples(request: &TopologyTrainRequest) -> Vec<(Vec<usize>, usize)> {
    let dims = request.dims();
    let mut rng = Rng::new(request.seed ^ 0x1234_5678_9ABC_DEF0);
    let seq_len = 4usize;
    (0..request.batch)
        .map(|_| {
            let tokens: Vec<usize> = (0..seq_len).map(|_| rng.below(dims.vocab as u64) as usize).collect();
            let mean_id = tokens.iter().sum::<usize>() / seq_len;
            let label = if mean_id > dims.vocab / 2 { 1 } else { 0 };
            (tokens, label.min(dims.classes - 1))
        })
        .collect()
}

fn softmax(logits: &[f64]) -> Vec<f64> {
    let max = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits.iter().map(|v| (v - max).exp()).collect();
    let sum: f64 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

/// 前向：返回 (loss, 每层缓存, 末态 x)。
fn forward(
    params: &TrainParams,
    dims: &Dims,
    tokens: &[usize],
    label: usize,
) -> (f64, Vec<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)>, Vec<f64>) {
    let h = dims.hidden;
    let inter = dims.intermediate;
    let mut x = vec![0.0; h];
    for &token in tokens {
        for j in 0..h {
            x[j] += params.embed[token * h + j];
        }
    }
    for value in x.iter_mut() {
        *value /= tokens.len() as f64;
    }
    let mut cache = Vec::new();
    for layer in 0..dims.layers {
        let x_in = x.clone();
        let mut g = vec![0.0; inter];
        let mut u = vec![0.0; inter];
        for i in 0..inter {
            let mut gi = 0.0;
            let mut ui = 0.0;
            for j in 0..h {
                gi += params.wg[layer][i * h + j] * x_in[j];
                ui += params.wu[layer][i * h + j] * x_in[j];
            }
            g[i] = gi;
            u[i] = ui;
        }
        let a: Vec<f64> = (0..inter).map(|i| silu(g[i]) * u[i]).collect();
        let mut x_out = x_in.clone();
        for k in 0..h {
            let mut dk = 0.0;
            for i in 0..inter {
                dk += params.wd[layer][k * inter + i] * a[i];
            }
            x_out[k] += dk;
        }
        cache.push((x_in, g, u, a));
        x = x_out;
    }
    let mut logits = vec![0.0; dims.classes];
    for c in 0..dims.classes {
        let mut lc = 0.0;
        for k in 0..h {
            lc += params.wr[c * h + k] * x[k];
        }
        logits[c] = lc;
    }
    let probs = softmax(&logits);
    let loss = -(probs[label].max(1e-300)).ln();
    (loss, cache, x)
}

/// 前向 + 反向：返回 (mean loss, 梯度)。手写 AD，有限差分独立校验。
pub(crate) fn loss_and_grads(
    params: &TrainParams,
    dims: &Dims,
    batch: &[(Vec<usize>, usize)],
) -> (f64, Grads) {
    let h = dims.hidden;
    let inter = dims.intermediate;
    let mut grads = Grads {
        dembed: vec![0.0; dims.vocab * h],
        dwg: (0..dims.layers).map(|_| vec![0.0; inter * h]).collect(),
        dwu: (0..dims.layers).map(|_| vec![0.0; inter * h]).collect(),
        dwd: (0..dims.layers).map(|_| vec![0.0; h * inter]).collect(),
        dwr: vec![0.0; dims.classes * h],
    };
    let mut total_loss = 0.0;
    for (tokens, label) in batch {
        let (loss, cache, x_final) = forward(params, dims, tokens, *label);
        total_loss += loss;
        let mut logits = vec![0.0; dims.classes];
        for c in 0..dims.classes {
            for k in 0..h {
                logits[c] += params.wr[c * h + k] * x_final[k];
            }
        }
        let mut dlogits = softmax(&logits);
        dlogits[*label] -= 1.0;
        for c in 0..dims.classes {
            for k in 0..h {
                grads.dwr[c * h + k] += dlogits[c] * x_final[k];
            }
        }
        let mut dx = vec![0.0; h];
        for k in 0..h {
            let mut acc = 0.0;
            for c in 0..dims.classes {
                acc += dlogits[c] * params.wr[c * h + k];
            }
            dx[k] = acc;
        }
        for layer in (0..dims.layers).rev() {
            let (x_in, g, u, a) = &cache[layer];
            for k in 0..h {
                for i in 0..inter {
                    grads.dwd[layer][k * inter + i] += dx[k] * a[i];
                }
            }
            let mut da = vec![0.0; inter];
            for i in 0..inter {
                let mut acc = 0.0;
                for k in 0..h {
                    acc += dx[k] * params.wd[layer][k * inter + i];
                }
                da[i] = acc;
            }
            let dg: Vec<f64> = (0..inter).map(|i| da[i] * u[i] * silu_grad(g[i])).collect();
            let du: Vec<f64> = (0..inter).map(|i| da[i] * silu(g[i])).collect();
            for i in 0..inter {
                for j in 0..h {
                    grads.dwg[layer][i * h + j] += dg[i] * x_in[j];
                    grads.dwu[layer][i * h + j] += du[i] * x_in[j];
                }
            }
            for j in 0..h {
                let mut acc = 0.0;
                for i in 0..inter {
                    acc += dg[i] * params.wg[layer][i * h + j] + du[i] * params.wu[layer][i * h + j];
                }
                dx[j] += acc;
            }
            let _ = x_in;
        }
        for &token in tokens {
            for j in 0..h {
                grads.dembed[token * h + j] += dx[j] / tokens.len() as f64;
            }
        }
    }
    let n = batch.len() as f64;
    for value in grads.dembed.iter_mut() {
        *value /= n;
    }
    for layer in 0..dims.layers {
        for value in grads.dwg[layer].iter_mut() {
            *value /= n;
        }
        for value in grads.dwu[layer].iter_mut() {
            *value /= n;
        }
        for value in grads.dwd[layer].iter_mut() {
            *value /= n;
        }
    }
    for value in grads.dwr.iter_mut() {
        *value /= n;
    }
    (total_loss / n, grads)
}

fn frobenius(matrix: &[f64]) -> f64 {
    matrix.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// 逐层训练动力学读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LayerDynamics {
    /// 层序号。
    pub layer: usize,
    /// FFN 梯度 Frobenius 范数（gate+up+down）。
    pub grad_norm: f64,
    /// gate 权重 Gram 顶特征值（独立 Jacobi）。
    pub weight_gram_top_eigen: f64,
    /// 一步 BF16 更新后 gate 权重增量范数。
    pub increment_norm: f64,
}

/// 一份可复算的训练动力学报告。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TopologyTrain {
    /// 契约 id。
    pub schema: String,
    /// 内嵌请求。
    pub request: TopologyTrainRequest,
    /// 隐藏维。
    pub hidden: u64,
    /// FFN 中间维。
    pub intermediate: u64,
    /// 层数。
    pub layers: u64,
    /// 初始 loss（仅读数，非性能声明）。
    pub initial_loss: f64,
    /// 末步 loss（仅读数，非性能声明）。
    pub final_loss: f64,
    /// 逐层动力学。
    pub dynamics: Vec<LayerDynamics>,
    /// 构造 / 独立参照真值行。
    pub truth_rows: Vec<TruthRow>,
    /// 拓扑真实证书（训练动力学模式）。
    pub certificate: TopologyRealCertificate,
    /// 报告摘要。
    pub topology_train_digest: String,
}

/// 跑一次真实拓扑训练动力学测量。
pub fn run_topology_train(request: &TopologyTrainRequest) -> Result<TopologyTrain, RsiError> {
    request.validate()?;
    let dims = request.dims();
    let mut params = init_params(request);
    let batch = samples(request);
    let (initial_loss, grads) = loss_and_grads(&params, &dims, &batch);

    let mut dynamics = Vec::new();
    let mut truth_rows = Vec::new();
    for layer in 0..dims.layers {
        let mut grad_sq = 0.0;
        for matrix in [&grads.dwg[layer], &grads.dwu[layer], &grads.dwd[layer]] {
            grad_sq += matrix.iter().map(|v| v * v).sum::<f64>();
        }
        let grad_norm = grad_sq.sqrt();
        let gram_matrix = gram(&params.wg[layer], dims.hidden);
        let mut spectrum = symmetric_eigenvalues(&gram_matrix, dims.hidden);
        spectrum.sort_by(f64::total_cmp);
        let top_eigen = spectrum[dims.hidden - 1];
        // 一步 BF16 更新：θ ← bf16(θ − η∇)，增量 = 新 − 旧。
        let updated: Vec<f64> = params.wg[layer]
            .iter()
            .zip(&grads.dwg[layer])
            .map(|(w, g)| bf16_to_f32(bf16_quantize((w - request.learning_rate * g) as f32)) as f64)
            .collect();
        let increment: Vec<f64> = updated.iter().zip(&params.wg[layer]).map(|(n, o)| n - o).collect();
        let increment_norm = frobenius(&increment);
        dynamics.push(LayerDynamics {
            layer,
            grad_norm,
            weight_gram_top_eigen: top_eigen,
            increment_norm,
        });
        truth_rows.push(TruthRow {
            quantity: "ffn_grad_norm".into(),
            location: format!("layer{layer}.ffn"),
            expected_value: grad_norm,
            tolerance: 1e-9 * (1.0 + grad_norm),
            tolerance_source: "f64_frobenius_accumulation".into(),
            derivation: Some("梯度由手写反传产出，正确性经中心有限差分独立校验".into()),
        });
        truth_rows.push(TruthRow {
            quantity: "weight_gram_top_eigen".into(),
            location: format!("layer{layer}.gate_proj"),
            expected_value: top_eigen,
            tolerance: 1e-6 * (1.0 + top_eigen.abs()),
            tolerance_source: "jacobi_independent_reference".into(),
            derivation: Some("Gram=WgᵀWg，顶特征值走独立 Jacobi（不复用 atlas-formula）".into()),
        });
    }

    // 跑剩余步（仅 loss 读数，非性能声明）。
    let mut final_loss = initial_loss;
    for _ in 1..request.steps {
        apply_step(&mut params, &grads, request.learning_rate, &dims);
        let (loss, _) = loss_and_grads(&params, &dims, &batch);
        final_loss = loss;
    }

    let topology_digest = sha256_text(&canonical(&request.architecture));
    let certificate = TopologyRealCertificate {
        schema: "atlas.topology_real_certificate/1".into(),
        topology_source: request.source.clone(),
        topology_digest,
        params_mode: PARAMS_FICTIONAL.into(),
        real_axes: vec![
            "num_hidden_layers".into(),
            "hidden_size".into(),
            "intermediate_size".into(),
            "activation".into(),
        ],
        fictional_axes: vec!["weight_values".into()],
        valid_claims: vec![
            "ffn_stack_training_dynamics".into(),
            "weight_level_constructed_truth".into(),
        ],
        excluded_claims: vec![
            "behavioral_performance".into(),
            "attention_training".into(),
            "learned_functional_specialization".into(),
        ],
        loss_relevance: LOSS_RELEVANCE_NONE.into(),
    };
    let mut report = TopologyTrain {
        schema: SCHEMA_TOPOLOGY_TRAIN.into(),
        request: request.clone(),
        hidden: dims.hidden as u64,
        intermediate: dims.intermediate as u64,
        layers: dims.layers as u64,
        initial_loss,
        final_loss,
        dynamics,
        truth_rows,
        certificate,
        topology_train_digest: String::new(),
    };
    report.topology_train_digest = sha256_text(&canonical(&report));
    Ok(report)
}

fn apply_step(params: &mut TrainParams, grads: &Grads, lr: f64, dims: &Dims) {
    let step = |w: &mut Vec<f64>, g: &[f64]| {
        for (wv, gv) in w.iter_mut().zip(g) {
            *wv = bf16_to_f32(bf16_quantize((*wv - lr * gv) as f32)) as f64;
        }
    };
    step(&mut params.embed, &grads.dembed);
    for layer in 0..dims.layers {
        step(&mut params.wg[layer], &grads.dwg[layer]);
        step(&mut params.wu[layer], &grads.dwu[layer]);
        step(&mut params.wd[layer], &grads.dwd[layer]);
    }
    step(&mut params.wr, &grads.dwr);
}

/// 复算训练动力学报告并逐字段比对。
pub fn topology_train_violations(report: &TopologyTrain) -> Vec<String> {
    let mut violations = Vec::new();
    if report.schema != SCHEMA_TOPOLOGY_TRAIN {
        violations.push(format!("契约 id 不是 {SCHEMA_TOPOLOGY_TRAIN}：{}", report.schema));
    }
    if report.certificate.loss_relevance != LOSS_RELEVANCE_NONE {
        violations.push("证书 loss_relevance 必须为 none（测结构非性能）".into());
    }
    if report.certificate.params_mode != PARAMS_FICTIONAL {
        violations.push("证书 params_mode 必须为 fictional_planted".into());
    }
    if report.dynamics.len() != report.layers as usize {
        violations.push("动力学层数与架构层数不一致".into());
    }
    let recomputed = match run_topology_train(&report.request) {
        Ok(recomputed) => recomputed,
        Err(error) => {
            violations.push(format!("重算失败：{}", error.reason()));
            return violations;
        }
    };
    if report.dynamics != recomputed.dynamics {
        violations.push("逐层动力学与复算结果不一致".into());
    }
    if (report.initial_loss - recomputed.initial_loss).abs() > 1e-9 {
        violations.push("初始 loss 与复算结果不一致".into());
    }
    if (report.final_loss - recomputed.final_loss).abs() > 1e-9 {
        violations.push("末步 loss 与复算结果不一致".into());
    }
    if report.truth_rows != recomputed.truth_rows {
        violations.push("真值行与复算结果不一致".into());
    }
    if report.certificate != recomputed.certificate {
        violations.push("证书与复算结果不一致".into());
    }
    let mut claimed = report.clone();
    let digest = std::mem::take(&mut claimed.topology_train_digest);
    if sha256_text(&canonical(&claimed)) != digest {
        violations.push("报告摘要与内容不一致".into());
    }
    violations
}

#[cfg(test)]
mod tests;
