//! atlas-alignment-state —— 安全/对齐内态测量（X 系列 X7 裁决的接入）。
//!
//! X7 的裁决是 `组件`：对象是「冻结模型在抽象行为标签（refusal-like / compliance-like，
//! 纯合成标量）条件下的内态方向及其行为效应」。本 crate 把裁决落成：
//!
//! - 两份 kind：[`schema::SCHEMA_ALIGNMENT_STATE_REQUEST`]（输入端口）与
//!   [`schema::SCHEMA_ALIGNMENT_STATE`]（产物）；
//! - 一个组件 id：`alignment_state`，四个只读 operation：`alignment_state.direction` /
//!   `alignment_state.ablate` / `alignment_state.steer` /
//!   `alignment_state.conditional_gap`；
//! - 一组纯函数（[`mean_difference`] / [`unit_direction`] / [`cosine`] /
//!   [`project_out`] / [`linear_readout`] / [`ablation_effect`] / [`steering_effect`] /
//!   [`conditional_gap`] / [`assess_gap`] / [`direction_status`]）。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的激活矩阵、标签对比、行为读出与条件分组声明。本 crate 不读
//! safetensors/GGUF payload，不加载任何模型，不执行真实前向/反向，也不实现真实的
//! activation 注入执行器。真实模型激活/行为 witness ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 三态：`Missing`（必需见证/字段缺失）/ `Undetermined`（数学不适用、前提不成立、
//! CI 含 null、死通道/对称）/ `NeedsBackend`（需要 L2/L3 激活或行为读出 witness）。
//! 死通道 `‖r‖=0` 不补 0 向量；CI 含 null 保留点估计但不判 gap；单个有限 probe 的
//! CI 在结构零下可能假阳性，不把有限 probe 当成全称保证；线性闭式只在声明线性读出下
//! 成立；相关不等于因果（confounded labels 下方向相关但消融有脱靶效应）；XOR 等
//! 非线性介导行为下线性方向方法失败（诚实负结果）。本组件只测不判：不判断模型是否
//! 安全/对齐/欺骗/恶意，不从合成条件差距推断意图或真实后门。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod alignment_state;
pub mod schema;

pub use alignment_state::{
    ablation_effect, assess_gap, cosine, conditional_gap, direction_status, evaluate_ablate,
    evaluate_conditional_gap, evaluate_direction, evaluate_steer, linear_readout, mean_difference,
    project_out, steering_effect, AlignmentStateError, AlignmentStateReading, AlignmentStateRequest,
    GapVerdict, KIND, KIND_REQUEST, Labels, NON_AUTHORITIES, OPERATIONS, Payload, Reference, Status,
    Uncertainty,
};

/// 请求端口的载荷标识。
pub const SCHEMA_ALIGNMENT_STATE_REQUEST: &str = "atlas.alignment_state_request/1";
/// 对齐条件内态读数的 schema 标识。
pub const SCHEMA_ALIGNMENT_STATE: &str = "atlas.alignment_state/1";

#[cfg(test)]
mod tests;
