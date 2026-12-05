//! 投影判定：把 `atlas.field.probe/1` 转成逐 run × 算子的 `atlas.verdict/1`。
//!
//! 与 `gates`（probe + profile → 训练处方）不同：这里消费**投影场**，
//! 回答「这个算子在这个 run 上是否结构可达 / 容量够 / 是否与路径冲突」。
//! 两者都不训练模型，但输入证据不同，入口也不同。

pub mod field;
pub mod field_probe;
pub mod judge;
pub mod operator;
pub mod registry;
pub mod types;

pub use field::{module_energy, FieldArtifact, ReachStats, SCHEMA_FIELD_PROBE};
pub use field_probe::{FieldProbeArtifact, FieldProbeCorpus, FieldProbeModel, FieldProbeModule};
pub use judge::judge;
pub use operator::{field_role, OperatorKind, OperatorOrigin, OperatorSpec};
pub use registry::{
    OperatorEntry, OperatorRegistry, OperatorRegistryFile, SCHEMA_OPERATOR_REGISTRY,
};
pub use types::{
    Assumptions, CapacityEstimate, Coverage, CoverageValue, Identifiability, ModuleCoverage,
    ReachLayers, Thresholds, Verdict, VerdictConfidence, VerdictStatus, SCHEMA_VERDICT,
};
