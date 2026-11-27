//! 观测计划 `atlas.observation_graph/1`：**要观测什么**。
//!
//! 一个观测计划是一组观测节点（[`ObservationNode`]）：每个节点声明一个观测
//! 算子（`op`，开放词表，例如 `observe.activation_norm`）、它触及的对象
//! （[`NodeTarget`]：模块 / 角色 / 路径）、它处于哪个阶段、结果要不要保留、
//! 以及它会产出哪些端口（[`ObservationPort`]）。
//!
//! 三条纪律：
//!
//! 1. **L2 必须离线可复算**：派生节点不访问真实对象，因此不得带 `target`，
//!    也不得是 `backward` 阶段 —— 否则它就不再是「已在手边的值」的算术。
//! 2. **L1 必须触及真实对象**：原始测量没有目标就是空转，必须有 `target`。
//! 3. **旁路是合法产物**：端口分为 primary / side / event / artifact；只有
//!    primary 需要被消费，其余三类是合法 sink（见 [`crate::closure`]）。
//!
//! 结构校验在 [`ObservationPlan::violations`]；图级闭包在
//! [`crate::closure_violations`]；结果状态推导在
//! [`ObservationPlan::status_of`]。三者刻意分开：结构问题、接线问题、
//! 「跑出来是什么」是三个不同的提问。
//!
//! 本模块按职责拆成若干子模块（开放词表 / 目标 / 策略 / 端口 / 节点 / 计划本体 /
//! 默认值 / 校验），但对外仍以 `crate::plan::Xxx` 的形式统一重导出。

mod defaults;
mod document;
mod enums;
mod node;
mod policy;
mod port;
mod target;
mod validate;

pub(crate) use defaults::{
    default_capture, default_level, default_phase, default_port_kind, default_progress,
};
pub use document::{ObservationPlan, ObservationProvenance};
pub use enums::{
    is_known_target_kind, CapturePolicy, ObservationMode, ObservationPhase, PortKind,
    RecordProgress, TargetKind,
};
pub use node::ObservationNode;
pub use policy::{CostSpec, SamplingPolicy, StateSpec};
pub use port::ObservationPort;
pub use target::NodeTarget;

// 结构类违规的 code（不以外露常量表示；图级规则常量在 [`crate::closure`]）。
pub(crate) const CODE_SCHEMA: &str = "schema.unsupported";
pub(crate) const CODE_ID: &str = "observe.id";
