//! `atlas.fusion.plan/1`：联合模型的结构规划。
//!
//! 输入是两份已测投影场与跨模型 CKA，输出接桥位置、结构覆盖上限、
//! 角色分工与接口函数类。它不训练、不预测收益，缺测量就落成 `needs_probe`。

pub mod plan;
pub mod types;

pub use plan::plan_fusion;
pub use types::{
    BridgeCandidate, CandidateStatus, FusionAssumptions, FusionCka, FusionModel, FusionPlan,
    FusionThresholds, InterfaceClass, Possibility, RegionCell, SelectedBridge, SensitivityRow,
    SiteRef, SCHEMA_FUSION_CKA, SCHEMA_FUSION_PLAN, SCHEMA_FUSION_THRESHOLDS,
};
