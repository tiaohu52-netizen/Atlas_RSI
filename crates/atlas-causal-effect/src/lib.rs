//! atlas-causal-effect —— 因果干预 / 机制测量（X1 裁决的接入）。
//!
//! X1 的裁决是 `组件`：对象是「在结构干预（interchange / path patch）下，模型自身的
//! 读出反应能否被测量成带因果参照 + 不确定度 + provenance 的四元组效应读数，并进一步
//! 给出中介分解、抽象忠实度与电路忠实度」。本 crate 把裁决落成：
//!
//! - 两份 kind：[`schema::SCHEMA_CAUSAL_EFFECT_REQUEST`]（输入端口）与
//!   [`schema::SCHEMA_CAUSAL_EFFECT`]（产物）；
//! - 五个 operation：`causal_effect.patch_effect` / `causal_effect.path_effect` /
//!   `causal_effect.decompose` / `causal_effect.abstraction_check` /
//!   `causal_effect.circuit_faithfulness`；
//! - 一组纯函数（[`causal_effect::LinearMediation`] / [`causal_effect::assess`] /
//!   [`causal_effect::edge_admissible`] / [`causal_effect::formula_sketch`]）。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明：L1 身份八元组、patch 声明、线性电路系数、控制参照与
//! 不确定度、效应三元组、抽象对齐读数、忠实度输入。本 crate 不读 safetensors/GGUF
//! payload，不加载任何模型，不执行前向/反向，不训练、不改权重。真实模型上的
//! interchange/path 干预前向 ⇒ `needs_backend`（缺 forward-with-patch 执行器）。
//!
//! # 诚实边界
//!
//! `TE = NDE + NIE` 只在**线性/无 exposure–mediator 交互**下严格成立；一般非线性
//! 存在交互余项，不能自动保证可加。四元组 verdict 是**无阈值**的：零假设半宽来自
//! 控制测量（[`causal_effect::Reference::Control`]），不是 Rust 常量。CI 含 0、
//! 参照缺失、交互容差缺失 ⇒ `undetermined`，**不补 0**、不发明参照。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod causal_effect;
pub mod schema;

pub use causal_effect::{
    assess, edge_admissible, evaluate_causal_effect, formula_sketch, needs_backend_no_executor,
    readout_from_summary, registry_summary, AbstractionSpec, CausalEffect, CausalEffectError,
    CausalEffectRequest, ControlSpec, EffectTriple, Estimand, FaithfulnessSpec, Identity,
    LinearCircuit, LinearMediation, MEDIATION_INVARIANT, NON_AUTHORITIES, OpContract, PatchEdge,
    PatchKind, PatchSpec, Port, Provenance, Readout, Reference, Status, Uncertainty, Verdict,
};

/// 请求端口的载荷标识。
pub const SCHEMA_CAUSAL_EFFECT_REQUEST: &str = "atlas.causal_effect_request/1";
/// 因果效应读数的 schema 标识。
pub const SCHEMA_CAUSAL_EFFECT: &str = "atlas.causal_effect/1";

#[cfg(test)]
mod tests;
