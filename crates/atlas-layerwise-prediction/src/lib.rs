//! atlas-layerwise-prediction —— 中间层预测解码（X8 裁决的接入）。
//!
//! X8 的对象是「冻结模型在声明内部站点上的自身预测分布」：把隐藏状态经模型声明的
//! unembedding 解到词表分布（logit lens），或经校准集上拟合的 ridge-MSE 仿射
//! （tuned lens），再与最终层分布比较，并给出逐层收敛。本 crate 把裁决落成：
//!
//! - 两份 kind：[`schema::SCHEMA_LAYERWISE_PREDICTION_REQUEST`]（输入端口）与
//!   [`schema::SCHEMA_LAYERWISE_PREDICTION`]（产物）；
//! - 三个 `@effect=read` operation：`layerwise_prediction.logit_lens` /
//!   `layerwise_prediction.tuned_lens` / `layerwise_prediction.convergence`；
//! - KL 的归约经公式库登记行 `kl`（[`formula_bindings`]）求值，本 crate 只保留输入域校验；
//! - 一组纯函数（[`layerwise_prediction::softmax`] / [`layerwise_prediction::kl`] /
//!   [`layerwise_prediction::logit_lens`] / [`layerwise_prediction::layer_metrics`] /
//!   [`layerwise_prediction::fit_affine`] / [`layerwise_prediction::apply_affine`] /
//!   [`layerwise_prediction::convergence_layer`] / [`layerwise_prediction::tuned_status`]）。
//!
//! # 零模型、零 payload
//!
//! 输入是**调用方注入**的隐藏状态、声明 unembedding、最终 logits、校准/评估划分与
//! 阈值。本 crate 不读 safetensors/GGUF payload，不加载任何模型，不执行前向，不训练或
//! 修改模型权重。缺这些 backend ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! lens 高一致**不等于**模型因果地使用了中间表示；低秩投影丢掉的方向**不能**由任何
//! 只读 `h_l` 的仿射 lens 恢复；`l = L` 的零 KL 只是定义恒等，不证明中间层可被同一
//! basis 正确读取。每个读数是 `(value, reference, uncertainty, provenance)` 四元组 +
//! 状态；无 final ⇒ `Reference::Missing`；无 CI ⇒ `Uncertainty::Undetermined`；
//! 无层满足阈值 ⇒ `Status::Undetermined`（不补 0、不补最后一层）。
//! synthetic-only 不升级为 `real_evidence`。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod layerwise_prediction;
pub mod schema;

pub use layerwise_prediction::{
    apply_affine, convergence_layer, evaluate_convergence, evaluate_logit_lens,
    evaluate_tuned_lens, fit_affine, formula_bindings, kl, layer_metrics, logit_lens, softmax,
    top1, tuned_status,
    AffineLens, Calibration, FinalReference, KIND, KIND_REQUEST, LayerMetrics,
    LayerwisePredictionError, LayerwisePredictionRequest, Norm, NON_AUTHORITIES, OPERATIONS,
    Payload, Provenance, Reading, Reference, Site, Split, Status, Thresholds, Uncertainty,
    Unembedding,
};

/// 请求端口的载荷标识。
pub const SCHEMA_LAYERWISE_PREDICTION_REQUEST: &str = "atlas.layerwise_prediction_request/1";
/// 读数的 schema 标识。
pub const SCHEMA_LAYERWISE_PREDICTION: &str = "atlas.layerwise_prediction/1";

#[cfg(test)]
mod tests;
