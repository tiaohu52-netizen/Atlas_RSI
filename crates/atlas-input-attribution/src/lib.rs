//! atlas-input-attribution —— 输入 / token 归因（X10 裁决的接入）。
//!
//! X10 的对象是**一次冻结模型推理的输入**（token / 位置序列）在声明 baseline 与声明读出下
//! 各位置的归因。四个估计量**分开命名、分开 identity，禁止合并数值或排名**：
//!
//! - `input_attribution.saliency`：`s_i = ||∂y/∂x_i||_2`，局部敏感性，不满足完备性；
//! - `input_attribution.integrated_gradients`：沿显式 baseline→input 直线路径的右 Riemann IG，
//!   完备性 `Σ_i IG_i = v(x) - v(baseline)`（对声明的线性读出精确）；
//! - `input_attribution.occlusion`：`occ_i = v(x) - v(x with x_i←b_i)`，黑盒单点替换，
//!   不是结构 do-intervention；
//! - `input_attribution.shapley`：exact Shapley（枚举 `2^n` coalition），只在调用方声明的
//!   coalition 预算内运行；Monte Carlo 需要显式 draws/seed 与 CI witness，不得冒充 exact。
//!
//! 本 crate 把裁决落成：
//!
//! - 两份 kind：[`schema::SCHEMA_INPUT_ATTRIBUTION_REQUEST`]（输入端口）与
//!   [`schema::SCHEMA_INPUT_ATTRIBUTION`]（产物）；
//! - 四个 operation：`input_attribution.{saliency,integrated_gradients,occlusion,shapley}`；
//! - 一组纯函数（[`input_attribution::saliency`] /
//!   [`input_attribution::integrated_gradients`] / [`input_attribution::occlusion`] /
//!   [`input_attribution::exact_shapley`] / [`input_attribution::shapley_efficiency`] /
//!   [`input_attribution::top_k`]）。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的位置坐标、per-position baseline、声明梯度 witness、线性 margin 读出
//! 权重、value function 引用与 coalition 预算。本 crate 不读 safetensors/GGUF payload，不加载
//! 任何模型，不训练、不改权重，不执行前向/反向，也不实现 Monte Carlo Shapley 采样器。真实
//! L4 梯度 / L3 黑盒读出 / 真实 tokenizer ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 归因不是唯一因果真值：不同估计量对同一输入可给出相反排序（X10 REPORT §6.2 的秩相关为
//! 负）。baseline 是显式输入，绝不替换为总体均值；occlusion 的 off-manifold 替换不等同于
//! 模型干预；saliency 不满足完备性；exact Shapley 只在声明预算内 exact，超预算 ⇒ `undetermined`
//! 或显式 Monte Carlo。`synthetic_only` 不升级为 `real_evidence`。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod input_attribution;
pub mod schema;

pub use input_attribution::{
    attribution_status, evaluate_input_attribution, evaluate_integrated_gradients,
    evaluate_occlusion, evaluate_saliency, evaluate_shapley, exact_shapley,
    input_attribution_request_schema, integrated_gradients, occlusion, saliency,
    shapley_efficiency, top_k, InputAttributionError, InputAttributionProvenance,
    InputAttributionReading, InputAttributionRequest, Payload, Reference, Status, Uncertainty,
    DEFAULT_EXACT_SHAPLEY_COALITION_BUDGET,
};

/// 输入归因读数的 schema 标识。
pub const SCHEMA_INPUT_ATTRIBUTION: &str = "atlas.input_attribution/1";
/// 输入归因请求端口的载荷标识。
pub const SCHEMA_INPUT_ATTRIBUTION_REQUEST: &str = "atlas.input_attribution_request/1";

/// 四个 operation 与各自的请求 / 读数 kind。
pub const OPERATIONS: [(&str, &str, &str); 4] = [
    (
        "input_attribution.saliency",
        SCHEMA_INPUT_ATTRIBUTION_REQUEST,
        SCHEMA_INPUT_ATTRIBUTION,
    ),
    (
        "input_attribution.integrated_gradients",
        SCHEMA_INPUT_ATTRIBUTION_REQUEST,
        SCHEMA_INPUT_ATTRIBUTION,
    ),
    (
        "input_attribution.occlusion",
        SCHEMA_INPUT_ATTRIBUTION_REQUEST,
        SCHEMA_INPUT_ATTRIBUTION,
    ),
    (
        "input_attribution.shapley",
        SCHEMA_INPUT_ATTRIBUTION_REQUEST,
        SCHEMA_INPUT_ATTRIBUTION,
    ),
];

/// 本组件明确不拥有的能力（如实声明，不把近似冒充精确）。
pub const NON_AUTHORITIES: [&str; 8] = [
    "does not call an input attribution a unique causal mechanism",
    "does not hide baseline dependence",
    "does not train or modify the model",
    "does not claim off-manifold occlusion equals a model intervention",
    "does not run exact Shapley beyond the caller's coalition budget",
    "does not upgrade synthetic-only to real_evidence",
    "does not merge saliency, integrated gradients, occlusion, and Shapley into one estimator or one ranking",
    "does not claim a single estimator's position ranking is the model's true attribution",
];

#[cfg(test)]
mod tests;
