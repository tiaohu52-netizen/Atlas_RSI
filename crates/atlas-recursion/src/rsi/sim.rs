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

use crate::rsi::tasks::Rng;

pub mod runtime;
pub use atlas_weights::model::{bf16_quantize, bf16_to_f32};

mod family;
mod model;
mod numeric;

pub use model::{
    bf16_round, synthetic_label, SimConfig, SimEvaluation, SimModel, SimSample, SimSnapshot,
    SimStep, SimTraining,
};

// crate 内可见的测量原语保持既有 `crate::rsi::sim::*` 路径不变。
// 下列几项的唯一消费方在测试子模块里（经 glob 导入），lint 看不见，故显式放行。
#[allow(unused_imports)]
pub(crate) use family::sim_family;
#[allow(unused_imports)]
pub(crate) use model::{synthetic_dataset, DequantizedParams};
#[allow(unused_imports)]
pub(crate) use model::Grads;
#[allow(unused_imports)]
pub(crate) use numeric::{gram, reference_truth, symmetric_eigenvalues};

// —— 模块根部共享原语 ——
// `runtime` 子树通过 `super::softmax` / `super::uniform` / `super::super::Rng`
// 消费这三个名字，因此它们保留在模块根部，可见性与拆分前逐项一致。

fn uniform(rng: &mut Rng, scale: f64) -> f64 {
    let unit = (rng.next() >> 11) as f64 / (1u64 << 53) as f64;
    (2.0 * unit - 1.0) * scale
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
