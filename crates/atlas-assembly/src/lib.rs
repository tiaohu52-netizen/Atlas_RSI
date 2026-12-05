//! `atlas-assembly`: the uniform layer above parallel computational components.
//!
//! Components own mathematical/data conventions and pure implementations.
//! This crate owns discovery, routing, typed composition and missing states.
//! The CLI only renders these interfaces; it does not reimplement operations.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub(crate) mod adapters;
mod channels;
mod execution;
mod discovery;
pub mod shared_plan;
#[cfg(feature = "capability_components")]
pub mod cooperate;
#[cfg(feature = "math_methods")]
pub mod math_methods;

// Stable legacy module facades. Implementations live under the responsibility
// modules above while these paths remain available to existing callers.
/// 目录门面：`discovery::catalog` 的稳定再导出，既有调用方按这个路径取目录类型与查询。
pub mod catalog {
    pub use crate::discovery::catalog::*;
}
/// 提供者门面：`discovery::provider` 的稳定再导出（端口、组件记录与组件索引类型）。
pub mod provider {
    pub use crate::discovery::provider::*;
}

#[cfg(feature = "core_components")]
/// 核心组件门面：`adapters::core_components` 的稳定再导出，核心族 operation 走这里。
pub mod core_components {
    pub use crate::adapters::core_components::*;
}
#[cfg(feature = "envelope_components")]
/// 包络组件门面：`adapters::envelope_components` 的稳定再导出，包络族 operation 走这里。
pub mod envelope_components {
    pub use crate::adapters::envelope_components::*;
}
#[cfg(feature = "session_components")]
/// 会话组件门面：`adapters::session_components` 的稳定再导出，会话族 operation 走这里。
pub mod session_components {
    pub use crate::adapters::session_components::*;
}
#[cfg(feature = "handcalc_components")]
/// 手算 loop 通道接入点：`handcalc.open|next|step|revalidate|close|narrow|check|show`。
pub mod handcalc_components {
    pub use crate::adapters::handcalc_components::*;
}
#[cfg(feature = "web_components")]
/// Web 组件接入点：web.panels / web.validate_gaps / web.validate_snapshot（只声明与校验，不渲染）。
pub mod web_components {
    pub use crate::adapters::web_components::*;
}
#[cfg(feature = "ledger_components")]
/// 账本组件门面：`adapters::ledger_components` 的稳定再导出，账本族 operation 走这里。
pub mod ledger_components {
    pub use crate::adapters::ledger_components::*;
}
#[cfg(feature = "prescribe_components")]
/// 处方组件门面：`adapters::prescribe_components` 的稳定再导出，处方族 operation 走这里。
pub mod prescribe_components {
    pub use crate::adapters::prescribe_components::*;
}
#[cfg(feature = "structure_components")]
/// 结构组件门面：`adapters::structure_components` 的稳定再导出，结构族 operation 走这里。
pub mod structure_components {
    pub use crate::adapters::structure_components::*;
}
#[cfg(feature = "normalize_components")]
/// 归一化组件门面：`adapters::normalize_components` 的稳定再导出，归一化族 operation 走这里。
pub mod normalize_components {
    pub use crate::adapters::normalize_components::*;
}
#[cfg(feature = "weights_components")]
/// 权重组件门面：`adapters::weights_components` 的稳定再导出，权重族 operation 走这里。
pub mod weights_components {
    pub use crate::adapters::weights_components::*;
}
#[cfg(feature = "inquiry_components")]
/// 问题编译器接入点：`inquiry.define|plan|answer|refine`（目录快照由 `Catalog::discover` 注入）。
pub mod inquiry_components {
    pub use crate::adapters::inquiry_components::*;
}
#[cfg(feature = "capability_components")]
/// 能力协商接入点：`capability.negotiate|explain|route`。
pub mod capability_components {
    pub use crate::adapters::capability_components::*;
}
#[cfg(feature = "uncertainty_components")]
/// 误差预算接入点：`uncertainty.declare|propagate|explain`。
pub mod uncertainty_components {
    pub use crate::adapters::uncertainty_components::*;
}
#[cfg(feature = "provenance_components")]
/// 身份与见证解析接入点：`provenance.resolve|witness|compare`。
pub mod provenance_components {
    pub use crate::adapters::provenance_components::*;
}
#[cfg(feature = "jseries_components")]
/// J 系列研究裁决接入点（J2–J8）：quantization / prune / tokenizer / scaling /
/// merge / param_budget / representation。全部为 L0/L1/index 级纯算术。
pub mod jseries_components {
    pub use crate::adapters::jseries_components::*;
}
#[cfg(feature = "spectral_components")]
/// K 系列研究裁决接入点（K9）：`spectral.reference` / `spectral.deviation`。
/// 解析谱参照是公式数据 + kind 注册；本组件不读 payload、不加载模型。
pub mod spectral_components {
    pub use crate::adapters::spectral_components::*;
}
#[cfg(feature = "numeric_components")]
/// K 系列研究裁决接入点（K0）：`numeric.bound`。
/// 归约误差界是公式数据 + kind 注册；本组件不读 payload、不加载模型。
pub mod numeric_components {
    pub use crate::adapters::numeric_components::*;
}
#[cfg(feature = "lowrank_components")]
/// K 系列研究裁决接入点（K2）：`lowrank.bound`。
pub mod lowrank_components {
    pub use crate::adapters::lowrank_components::*;
}
#[cfg(feature = "normdyn_components")]
/// K 系列研究裁决接入点（K4）：`normdyn.recurrence`。
pub mod normdyn_components {
    pub use crate::adapters::normdyn_components::*;
}
#[cfg(feature = "learning_components")]
/// K 系列研究裁决接入点（K8）：`learning.bound` / `learning.grade` / `learning.gap`。
pub mod learning_components {
    pub use crate::adapters::learning_components::*;
}
#[cfg(feature = "optimizer_components")]
/// K 系列研究裁决接入点（K7）：`optimizer.stability` / `optimizer.rate` / `optimizer.precondition`。
pub mod optimizer_components {
    pub use crate::adapters::optimizer_components::*;
}
#[cfg(feature = "attention_components")]
/// K 系列研究裁决接入点（K3）：`attention.{rope,resolution,saturation,linear_state,gqa}`。
pub mod attention_components {
    pub use crate::adapters::attention_components::*;
}
#[cfg(feature = "cost_components")]
/// K 系列研究裁决接入点（K5）：`cost.{op,io,fusion,checkpoint}`。
pub mod cost_components {
    pub use crate::adapters::cost_components::*;
}
#[cfg(feature = "equivalence_components")]
/// K 系列研究裁决接入点（K6）：`equivalence.{divergence,coverage}`。
pub mod equivalence_components {
    pub use crate::adapters::equivalence_components::*;
}
#[cfg(feature = "causal_effect_components")]
/// X 系列研究裁决接入点（X1）：`causal_effect.{patch_effect,path_effect,decompose,abstraction_check,circuit_faithfulness}`。
pub mod causal_effect_components {
    pub use crate::adapters::causal_effect_components::*;
}
#[cfg(feature = "context_task_components")]
/// X 系列研究裁决接入点（X2）：`context_task.{function_vector,function_vector_effect,induction_score,icl_shift}`。
pub mod context_task_components {
    pub use crate::adapters::context_task_components::*;
}
#[cfg(feature = "predictive_uncertainty_components")]
/// X 系列研究裁决接入点（X3）：`predictive_uncertainty.{semantic_entropy,decompose,calibration,conformal}`。
pub mod predictive_uncertainty_components {
    pub use crate::adapters::predictive_uncertainty_components::*;
}
#[cfg(feature = "training_dynamics_components")]
/// X 系列研究裁决接入点（X4）：`training_dynamics.{grok_lag,stability_track,collapse,spectral_summary}`。
/// 只读反映已测训练轨迹；不训练、不加载模型。
pub mod training_dynamics_components {
    pub use crate::adapters::training_dynamics_components::*;
}
#[cfg(feature = "train_components")]
/// 训练测量接入点：样本量、章级效应、配对推断、派生指标与原始状态方向。
pub mod train_components {
    pub use crate::adapters::train_components::*;
}
#[cfg(feature = "attribution_components")]
/// X 系列研究裁决接入点（X5）：`attribution.{influence,self_influence,integrated_gradients,localize}`。
pub mod attribution_components {
    pub use crate::adapters::attribution_components::*;
}
#[cfg(feature = "alignment_state_components")]
/// X 系列研究裁决接入点（X7）：`alignment_state.{direction,ablate,steer,conditional_gap}`。
pub mod alignment_state_components {
    pub use crate::adapters::alignment_state_components::*;
}
#[cfg(feature = "layerwise_prediction_components")]
/// X 系列研究裁决接入点（X8）：`layerwise_prediction.{logit_lens,tuned_lens,convergence}`。
/// lens 是估计器，不是因果声明。
pub mod layerwise_prediction_components {
    pub use crate::adapters::layerwise_prediction_components::*;
}
#[cfg(feature = "sparse_features_components")]
/// X 系列研究裁决接入点（X9）：`sparse_features.{encode,dictionary_metrics,feature_effect,identify}`。
pub mod sparse_features_components {
    pub use crate::adapters::sparse_features_components::*;
}
#[cfg(feature = "input_attribution_components")]
/// X 系列研究裁决接入点（X10）：`input_attribution.{saliency,integrated_gradients,occlusion,shapley}`。
pub mod input_attribution_components {
    pub use crate::adapters::input_attribution_components::*;
}
#[cfg(feature = "aderr_components")]
/// K 系列研究裁决接入点（K38）：`cost.ad_error`。
pub mod aderr_components {
    pub use crate::adapters::aderr_components::*;
}
#[cfg(feature = "krylov_components")]
/// K 系列研究裁决接入点（K39）：`compute.krylov_convergence`。
pub mod krylov_components {
    pub use crate::adapters::krylov_components::*;
}
#[cfg(feature = "fftcount_components")]
/// K 系列研究裁决接入点（K40）：`cost.fft_exact_count`。
pub mod fftcount_components {
    pub use crate::adapters::fftcount_components::*;
}
#[cfg(feature = "sketch_components")]
/// K 系列研究裁决接入点（K41）：`lowrank.sketch_complexity`。
pub mod sketch_components {
    pub use crate::adapters::sketch_components::*;
}
#[cfg(feature = "order_components")]
/// M 系列研究裁决接入点（M6）：`order.{frontier,antichain,dominance,structure}`。
pub mod order_components {
    pub use crate::adapters::order_components::*;
}
#[cfg(feature = "spectrum_components")]
/// M 系列研究裁决接入点（M16）：`spectrum.{laplacian,fiedler,cheeger}`。
pub mod spectrum_components {
    pub use crate::adapters::spectrum_components::*;
}
#[cfg(feature = "revision_components")]
/// M 系列研究裁决接入点（M13）：`revision.{agm,leximax,maxconsistent}`。
pub mod revision_components {
    pub use crate::adapters::revision_components::*;
}
#[cfg(feature = "sufficiency_components")]
/// M 系列研究裁决接入点（M4）：`sufficiency.{dpi,blackwell,fano}`。
pub mod sufficiency_components {
    pub use crate::adapters::sufficiency_components::*;
}
#[cfg(feature = "errorbudget_components")]
/// M 系列研究裁决接入点（M19）：`error_budget.{hash,concentration,yao}`。
pub mod errorbudget_components {
    pub use crate::adapters::errorbudget_components::*;
}
#[cfg(feature = "behavior_contract_components")]
/// langplane 研究裁决接入点（LP1）：`behavior.{project,witness}`。
pub mod behavior_contract_components {
    pub use crate::adapters::behavior_contract_components::*;
}
#[cfg(feature = "access_level_components")]
/// langplane 研究裁决接入点（LP3）：`access_level.answerable`。
pub mod access_level_components {
    pub use crate::adapters::access_level_components::*;
}

pub use adapters::adapter::{failure, operation, ready as operation_result_ready, ComponentAdapter};
pub use adapters::native_adapter::{NativeGroupExecutor, NativeGroupInvocation, NativeGroupSpec};
pub use adapters::worker_adapter::WorkerOperationSpec;
pub use atlas_assembly_contract::*;
pub use discovery::catalog::Catalog;
pub use discovery::provider::{schema_families, ComponentIndex, ComponentRecord, ProviderPort, SourceLevels};
pub use channels::compose::{compose, digest_typed, extract, inline, Resolver};
pub use shared_plan::{
    merge_shared_plans, run_shared_plan, run_shared_plan_with_cache_budget,
    run_shared_plan_with_options, run_shared_plan_with_options_and_bridge,
    run_shared_plan_with_worker_bridge, SharedNode, SharedPlan, SharedPlanResult, SharedStepResult,
    SharedWorkerExecutor, WorkerBridge, WorkerCall,
};
pub use schemars::schema_for;

/// JSON Schema for the portable composition definition.
pub fn composition_schema() -> schemars::schema::RootSchema {
    schema_for!(Composition)
}

/// JSON Schema for a shared typed-cell demand plan.
pub fn shared_plan_schema() -> schemars::schema::RootSchema {
    schema_for!(SharedPlan)
}

/// JSON Schema for a composition registered as an operation.
pub fn component_definition_schema() -> schemars::schema::RootSchema {
    schema_for!(CompositionDefinition)
}

/// JSON Schema for the uniform component invocation.
pub fn invocation_schema() -> schemars::schema::RootSchema {
    schema_for!(Invocation)
}

#[cfg(test)]
mod tests;
