//! atlas-sparse-features —— 稀疏特征字典（X9 裁决接入）。
//!
//! X9 的对象是**声明的**激活矩阵 `H ∈ R^{n×d}` 与一个声明的稀疏字典
//! （encoder/decoder）：`f = max(0, W_e h + b_e)`（code，非负稀疏），
//! `ĥ = W_d f + b_d`（reconstruction）。本 crate 把裁决落成：
//!
//! - 两份 kind：[`schema::SCHEMA_SPARSE_FEATURES_REQUEST`]（输入端口）与
//!   [`schema::SCHEMA_SPARSE_FEATURES`]（产物）；
//! - 四个 `@effect=read` operation：`sparse_features.encode` /
//!   `sparse_features.dictionary_metrics` / `sparse_features.feature_effect` /
//!   `sparse_features.identify`；
//! - 一组纯函数（[`sparse_features::encode`] / [`sparse_features::decode`] /
//!   [`sparse_features::reconstruction_r2`] / [`sparse_features::mean_l0`] /
//!   [`sparse_features::dead_feature_count`] / [`sparse_features::coherence`] /
//!   [`sparse_features::feature_effect`] / [`sparse_features::atom_matches`] /
//!   [`sparse_features::dictionary_status`] / [`sparse_features::identify_status`]）。
//!
//! # 零模型、零 payload
//!
//! 输入是**调用方注入**的激活、字典、码、读出与 planted 真值。本 crate 不读
//! safetensors/GGUF payload，不加载任何模型，不执行前向/反向，不训练或更新 SAE，
//! 也不采集 L2 激活。缺这些 backend ⇒ `needs_backend`（结构缺失）或读数内的
//! `undetermined` / `incomparable`（证据不可比）。
//!
//! # 诚实边界
//!
//! - 高 R² / 低 L0 **不等于**特征识别；重建成功不证明功能语义；
//! - 尺度 / 置换 / 字典内部旋转不可识别；余弦匹配只比较方向，不恢复尺度；
//! - 相干字典的精确重建**不唯一**：更稀疏的解不保证恢复 planted 原子；
//! - [`sparse_features::feature_effect`] 只是**声明线性读出**下的 code 编辑算术，
//!   不是模型因果；真实因果核验归 X1 的 do-witness 边；
//! - `synthetic-only` 不升级为 `real_evidence`。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod schema;
pub mod sparse_features;

pub use sparse_features::{
    atom_matches, coherence, decode, dead_feature_count, dictionary_status, encode,
    evaluate_dictionary_metrics, evaluate_encode, evaluate_feature_effect, evaluate_identify,
    evaluate_sparse_features, feature_effect, identify_status, mean_l0, reconstruction_r2,
    AtomMatch, DictionaryMetrics, Encoded, KIND, KIND_REQUEST, NON_AUTHORITIES, OPERATIONS,
    Payload, Reference, Reading, SparseFeaturesError, SparseFeaturesRequest, Status, Uncertainty,
};

/// 请求端口的载荷标识。
pub const SCHEMA_SPARSE_FEATURES_REQUEST: &str = "atlas.sparse_features_request/1";
/// 读数的 schema 标识。
pub const SCHEMA_SPARSE_FEATURES: &str = "atlas.sparse_features/1";

#[cfg(test)]
mod tests;
