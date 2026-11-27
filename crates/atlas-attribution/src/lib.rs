//! atlas-attribution —— 知识定位与影响函数（X5 裁决的接入）。
//!
//! X5 的对象是同一个冻结（已训练）模型对「训练语料重加权」与「事实查询」的自身反应。
//! 两个 estimand **分开命名、分开 identity，禁止合并数值**：
//!
//! - Estimand A（数据归因，L4 梯度面）：训练样本重加权的局部影响
//!   `I_up(z_train, z_test) = -g_testᵀ (H + λI)⁻¹ g_train`；
//! - Estimand B（知识定位，L2 激活面 + L4 梯度）：归因分数（IG）与因果消融效应
//!   （`ablate_effect`）是**不同 estimator**，定位裁决只在前者一致时给出。
//!
//! 本 crate 把裁决落成：
//!
//! - 两份 kind：[`schema::SCHEMA_ATTRIBUTION_REQUEST`]（输入端口）与
//!   [`schema::SCHEMA_ATTRIBUTION`]（产物）；
//! - 四个 operation：`attribution.influence` / `attribution.self_influence` /
//!   `attribution.integrated_gradients` / `attribution.localize`；
//! - 一组纯函数（[`attribution::influence_from_terms`] /
//!   [`attribution::self_influence_from_terms`] /
//!   [`attribution::integrated_gradients`] /
//!   [`attribution::ablation_effect`] / [`attribution::localize`]）。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的梯度、Hessian、激活、baseline、消融效应与阈值。本 crate 不读
//! safetensors/GGUF payload，不加载任何模型，不训练、不微调、不更新参数，也不实现
//! EK-FAC / 大规模 HVP 后端。真实 L2 激活 / L4 梯度 / L2 消融 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! `I_up` 是训练样本权重 ε 的**一阶局部反事实导数**，不是精确删除效应；精确删除对照
//! 需要 exact leave-one-one refit（或 ridge 闭式），本 crate **不计算**。H 奇异且未
//! damping ⇒ `undetermined`（不补 0）；H 不定 ⇒ 自影响符号不保证。归因分数不是因果
//! 效应；冗余 / 分布式通道下不宣称唯一知识位置。IG 的 baseline 与步数是显式输入，
//! 缺失 ⇒ `missing`，绝不替换为总体均值。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod attribution;
pub mod schema;

pub use attribution::{
    ablation_effect, ablate, attribution_request_schema, evaluate_attribution,
    evaluate_influence, evaluate_integrated_gradients, evaluate_localize,
    evaluate_self_influence, influence_from_terms, integrated_gradients, linear_margin, localize,
    localization_status, self_influence_from_terms, solve_damped, AttributionError,
    AttributionProvenance, AttributionReading, AttributionRequest, LocalizationVerdict, Payload,
    Reference, Status, Uncertainty,
};

/// 归因读数的 schema 标识。
pub const SCHEMA_ATTRIBUTION: &str = "atlas.attribution/1";
/// 归因请求端口的载荷标识。
pub const SCHEMA_ATTRIBUTION_REQUEST: &str = "atlas.attribution_request/1";

/// 四个 operation 与各自的请求 / 读数 kind。
pub const OPERATIONS: [(&str, &str, &str); 4] = [
    ("attribution.influence", SCHEMA_ATTRIBUTION_REQUEST, SCHEMA_ATTRIBUTION),
    ("attribution.self_influence", SCHEMA_ATTRIBUTION_REQUEST, SCHEMA_ATTRIBUTION),
    ("attribution.integrated_gradients", SCHEMA_ATTRIBUTION_REQUEST, SCHEMA_ATTRIBUTION),
    ("attribution.localize", SCHEMA_ATTRIBUTION_REQUEST, SCHEMA_ATTRIBUTION),
];

/// 本组件明确不拥有的能力（如实声明，不把近似冒充精确）。
pub const NON_AUTHORITIES: [&str; 7] = [
    "does not train, fine-tune, or mutate weights",
    "does not compute an exact leave-one-out refit",
    "does not call a first-order influence an exact deletion effect",
    "does not call an attribution score a causal effect",
    "does not merge influence, IG, and ablation into one estimator",
    "does not declare a unique knowledge location under redundancy",
    "does not upgrade synthetic-only to real_evidence",
];

#[cfg(test)]
mod tests;
