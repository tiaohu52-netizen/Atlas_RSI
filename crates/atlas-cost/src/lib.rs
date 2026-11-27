//! atlas-cost —— 算子代价与 I/O 下界（K 系列 K5 裁决的接入）。
//!
//! K5 的裁决是 `边`：全部内容 = 由 (shape, dtype, 图拓扑, 硬件参数) 闭式算 FLOPs / 字节 /
//! 算术强度 / roofline 类 / Hong–Kung 型 I/O 下界 / 融合合法性 / 最优 checkpoint 数；
//! 公式数据 + 图谓词，无新执行体。本 crate 把裁决落成：
//!
//! - 一份输入 kind（[`schema::SCHEMA_HARDWARE_PARAMS`]）+ 四份产物 kind：
//!   [`schema::SCHEMA_OP_COST`]、[`schema::SCHEMA_IO_BOUND`]、
//!   [`schema::SCHEMA_FUSION_CERTIFICATE`]、[`schema::SCHEMA_CHECKPOINT_PLAN`]；
//! - 四个 estimator 名：`cost.roofline`、`io.hong_kung`、`fusion.predicate_c1_c4`、
//!   `ckpt.sqrt_closed_form`（与统计类 estimator 不混；建边四条件之 4）；
//! - 闭式量登记在 `crates/atlas-formula/formulas/cost.atlas`。
//!
//! # 零模型、零 payload
//!
//! 输入是 shape / dtype / 图拓扑 / 硬件参数声明。本 crate 不读 safetensors/GGUF payload，
//! 不加载任何模型，不选择执行后端，不做调度决策，不做预算规划。
//! **硬件参数是输入，不是常量**（`p_peak` / `b_fast` / `S_fast` / `P_io` 必须显式声明）。
//!
//! # 诚实边界
//!
//! `bytes = 0` ⇒ `undetermined`（AI 无定义）；`S < 3` ⇒ `undetermined`（I/O 模型不成立）；
//! 图有环 ⇒ `undetermined`（融合无法拓扑排序）；非均一层激活 ⇒ `k*` 只给阶。
//! 缺任一输入 ⇒ `missing`（指明缺哪个字段、谁能生产；已算出的部分保留）。
//! 实测运行时间 / I/O 事件流 ⇒ `needs_backend`（缺受控硬件后端）。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod cost;
pub mod schema;

pub use cost::{
    arithmetic_intensity, attainable_flops, blocked_matmul_io, checkpoint_k_star,
    checkpoint_memory, checkpoint_memory_recursive, dtype_bytes, evaluate_checkpoint_plan,
    evaluate_fusion_certificate, evaluate_io_bound, evaluate_op_cost, machine_balance,
    naive_matmul_io, op_cost, roofline_class, CostRequest, CheckpointPlan, FusionCertificate,
    FusionEdge, HardwareParams, IoBound, OpCost, OpSemantics, RooflineClass,
};

/// 硬件参数声明的 schema 标识。
pub const SCHEMA_HARDWARE_PARAMS: &str = "atlas.hardware_params/1";
/// 代价请求端口的载荷标识。
pub const SCHEMA_COST_REQUEST: &str = "atlas.cost_request/1";
/// 算子代价产物的 schema 标识。
pub const SCHEMA_OP_COST: &str = "atlas.op_cost/1";
/// I/O 下界产物的 schema 标识。
pub const SCHEMA_IO_BOUND: &str = "atlas.io_bound/1";
/// 融合合法性产物的 schema 标识。
pub const SCHEMA_FUSION_CERTIFICATE: &str = "atlas.fusion_certificate/1";
/// checkpoint 计划产物的 schema 标识。
pub const SCHEMA_CHECKPOINT_PLAN: &str = "atlas.checkpoint_plan/1";

/// 求值失败：三态，携带原因（禁止项 5 的代码级落实）。
#[derive(Debug, Clone, PartialEq)]
pub enum CostError {
    /// 必需输入缺失（缺哪个字段、谁能生产）。
    Missing(String),
    /// 数学不适用（哪个条件不成立，已算出的部分保留）。
    Undetermined(String),
    /// 需要受控硬件后端（实测时间 / I/O 计数器）。
    NeedsBackend(String),
}

impl CostError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        CostError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        CostError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        CostError::NeedsBackend(reason.into())
    }
    /// 原因字符串（供 adapter 写进 issue）。
    pub fn reason(&self) -> &str {
        match self {
            CostError::Missing(reason)
            | CostError::Undetermined(reason)
            | CostError::NeedsBackend(reason) => reason,
        }
    }
}

#[cfg(test)]
mod tests;
