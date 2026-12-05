//! 根据已有观测比较候选、安排实验并记录结果。
//!
//! 这个 crate 只做**编排**：假设空间怎么枚举、下一个实验怎么选、差分怎么算、
//! 结果怎么记。**不碰 torch、不碰 GPU、不写 worker**（EXPLORE §2）：
//! 干预原语在这里是**数据**，真正执行由 Python 侧的 `intervene` op 完成。
//!
//! 为什么差分算子要这么严：探索引擎的全部价值在「两次测量之差」上，
//! 而口径不同的两个读数相减出来的数**看起来完全正常**——它只是没有意义。
//! 静默相减是这里最贵的错误，所以口径闸必须拒绝并报错（EXPLORE §1.3）。
//!
//! 为什么调度器要带 seed：探索是长链路，每一步都落盘（EXPLORE §1.4），
//! 但「同 seed ⇒ 同序列」是回放的前提 —— 落盘了却复现不出来，轨迹就没有价值。
//! seed **只用来打破并列**，不做别的：所以同 seed 的序列可回放，
//! 而没有并列时 seed 不影响结果（可测、也可断言）。
//!
//! 依赖纪律：只允许 serde / serde_json / thiserror / atlas-core / atlas-store。
//! 需要的字节解码、base64 解码、PRNG 都在本文件内自己写，
//! 避免为了一个函数引一条新依赖、或者把「可回放」交给别人的实现细节。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod experiment;
mod measure;
mod primitives;
mod target;
mod scheduler;
mod types;

/// 端口契约的 JSON Schema 生成（只有契约注册表需要，见 Cargo.toml 的 `schema`）。
#[cfg(feature = "schema")]
pub mod schema;

#[cfg(test)]
mod tests;

pub use experiment::{Cost, Evidence, ExperimentRecord, InterventionRequest};
pub use measure::{
    delta, delta_delta, ensure_same_caliber, evaluate_delta, formula_bindings, recompute_delta,
    relative_change, scope_label,
    sign_consistency, Delta, Rank, Readout, RelativeChange, SignConsistency, SCHEMA_DELTA,
    SCHEMA_DELTA_SET, SCHEMA_READOUT, SCHEMA_RELATIVE, SCHEMA_SIGN_CONSISTENCY,
};
pub use primitives::{
    AblateTarget, AblateTargetKind, Primitive, PrimitiveKind, PrimitiveSet, TargetSelector,
};
pub use target::TargetCatalog;
pub use scheduler::{
    Budget, ExperimentOutcome, NextExperiment, Scheduler, SchedulerConfig, SchedulerState,
    SplitMix64, StopReason,
};
pub use types::{
    ExploreError, Factor, FactorRole, FactorValue, HypothesisPoint, HypothesisSpace, Result,
    SpreadStep, ENGINE_VERSION, NONE_MARKER, SUPPORTED_BITS,
};
