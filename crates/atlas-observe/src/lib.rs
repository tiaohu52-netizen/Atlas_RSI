//! atlas-observe —— **观测契约**：`atlas.observation_graph/1` 与 `atlas.observation/1`。
//!
//! 计算语言（[`atlas_compute`]）描述「算什么」，后端协议（[`atlas_backend`]）
//! 描述「谁去算」。这个 crate 补第三块：**在训练 / 推理的真实执行里，什么时候
//! 对哪个对象读什么，读到了什么**。
//!
//! | kind | schema | 作用 |
//! | --- | --- | --- |
//! | `observation_graph` | `atlas.observation_graph/1` | 要观测什么：节点 / 目标 / 阶段 / 采样 / 状态 / 成本 |
//! | `observation` | `atlas.observation/1` | 观测到了什么：逐端口 value / unit / status / 溯源 |
//!
//! 四条纪律：
//!
//! 1. **旁路结果合法**：端口分 primary / side / event / artifact。只有 primary
//!    必须有消费方；诊断统计、事件信号、落盘附件不需要下游，见
//!    [`closure_violations`]。这与算术包的 `graph.orphan_value` 刻意不同。
//! 2. **缺就写缺**：`ok` 必须有值和单位；非 `ok` 必须写原因；流式中间态
//!    （`pending` / `running`）不能被折叠成 `missing`，见 [`ObservationPlan::status_of`]。
//! 3. **级别由来源决定**：L1 必须触及真实对象（有 `target`）；L2 必须离线可复算
//!    （无 `target`、不在 `backward`）；transform 只在 `pre` / `forward` 且不得写状态。
//! 4. **流式可复核**：[`StreamState`] 把状态 id / 版本 / 偏移 / 检查点摘要收在
//!    Rust 侧，纯计算、无 IO，用来回答「这条记录读的是我以为的那一版吗」。
//!
//! 依赖纪律：只复用 workspace 已有的 serde / serde_json / schemars / sha2 /
//! hex / thiserror，以及 atlas-core / atlas-compute / atlas-backend 的类型。
//! 不新增第三方依赖，不访问模型、不起子进程。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod closure;
pub mod observation;
pub mod plan;
pub mod schema;
pub mod stream;
pub mod violation;

pub use closure::{
    closure_violations, ClosureViolation, META_PRIMARY_OUTPUTS, RULE_COST, RULE_LEVEL, RULE_ORPHAN,
    RULE_SAMPLING, RULE_STATE, RULE_TARGET, RULE_TRANSFORM,
};
pub use observation::{
    find_port, Observation, ObservationProvenance, ObservationRecord, ObservationStatus,
    RecordProvenance, Window,
};
pub use plan::{
    is_known_target_kind, CapturePolicy, CostSpec, NodeTarget, ObservationMode, ObservationNode,
    ObservationPhase, ObservationPlan, ObservationPort, ObservationProvenance as PlanProvenance,
    PortKind, RecordProgress, SamplingPolicy, StateSpec, TargetKind,
};
pub use schema::{file_name, kind_of_schema, schema_of, SCHEMA_IDS, SCHEMA_KINDS};
pub use stream::StreamState;
pub use violation::Violation;

/// 观测计划的 schema 标识（执行侧观测图）。
///
/// 与 `atlas.observation_plan/1`（`atlas selfmeasure plan` 的自测量声明：模型
/// 自报「能算什么」）刻意分开：这里是「要在真实执行里观测什么」，由
/// `atlas observe check|plan|explain|record` 消费。
pub const SCHEMA_OBSERVATION_GRAPH: &str = "atlas.observation_graph/1";

/// 观测计划 schema 的**契约别名**（与 [`SCHEMA_OBSERVATION_GRAPH`] 同值）。
///
/// 语义上这就是「观测计划」，但 `atlas.observation_plan/1` 这个 wire 标识
/// （kind `observation_plan`）已由 atlas-selfmeasure 占用，含义是「模型自报
/// 能算什么」。两个 crate 若都声明同一个 schema id / kind，`atlas-registry`
/// 的「kind 与 schema id 唯一」不变量会被真实打破，两类产物会互相误判。
/// 所以本 crate 用 `atlas.observation_graph/1`，这里只给按任务契约名书写的
/// 调用方一个常量别名；**不要**用它去反查 kind（`kind_of_schema` 会返回
/// `None`，那正是 selfmeasure 的产物）。
pub const SCHEMA_OBSERVATION_PLAN: &str = SCHEMA_OBSERVATION_GRAPH;

/// 观测产物的 schema 标识。
pub const SCHEMA_OBSERVATION: &str = "atlas.observation/1";

/// 观测契约层的错误。
///
/// 校验本身不返回 `Result`：违规是**数据**（[`Violation`] / [`ClosureViolation`]），
/// 因为 `atlas check` 要把它们当 JSON 打印出来而不是崩掉。这个错误类型只覆盖
/// 「调用方式不成立」的那几种情况（流式推进溢出、摘要非法）。
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ObserveError {
    /// 流式状态的计数 / 版本溢出。
    #[error("流式状态溢出：{0}")]
    StreamOverflow(String),
    /// 检查点摘要格式非法。
    #[error("检查点摘要非法：{0}")]
    BadDigest(String),
    /// 产物不自洽（保留给需要 `Result` 的调用方）。
    #[error("观测产物不自洽：{0}")]
    Invalid(String),
}

impl ObserveError {
    /// 便捷构造：把一组违规拼成一条错误消息。
    pub fn from_violations(violations: &[String]) -> Self {
        Self::Invalid(violations.join("；"))
    }
}

#[cfg(test)]
mod tests;
