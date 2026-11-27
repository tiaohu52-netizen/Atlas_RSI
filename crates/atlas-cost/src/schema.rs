//! 算子代价与 I/O 下界契约的 JSON Schema 生成（`schema` feature 打开时编译）。
//!
//! 六份 kind 都由本 crate 的真实类型生成。与 K5 裁决一致：`atlas.hardware_params/1`
//! 与 `atlas.cost_request/1` 是输入，其余四份是读数产物。

use schemars::schema_for;
use serde_json::Value;

use crate::cost::{
    CheckpointPlan, CostRequest, FusionCertificate, HardwareParams, IoBound, OpCost,
};
use crate::{
    SCHEMA_CHECKPOINT_PLAN, SCHEMA_COST_REQUEST, SCHEMA_FUSION_CERTIFICATE,
    SCHEMA_HARDWARE_PARAMS, SCHEMA_IO_BOUND, SCHEMA_OP_COST,
};

/// 可导出的代价契约 kind。
pub const SCHEMA_KINDS: [&str; 6] = [
    "hardware_params",
    "cost_request",
    "op_cost",
    "io_bound",
    "fusion_certificate",
    "checkpoint_plan",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 6] = [
    ("hardware_params", SCHEMA_HARDWARE_PARAMS),
    ("cost_request", SCHEMA_COST_REQUEST),
    ("op_cost", SCHEMA_OP_COST),
    ("io_bound", SCHEMA_IO_BOUND),
    ("fusion_certificate", SCHEMA_FUSION_CERTIFICATE),
    ("checkpoint_plan", SCHEMA_CHECKPOINT_PLAN),
];

/// 由 schema id 反查 kind。
pub fn kind_of_schema(schema: &str) -> Option<&'static str> {
    SCHEMA_IDS
        .iter()
        .find(|(_, id)| *id == schema)
        .map(|(kind, _)| *kind)
}

/// 生成 schema；未知 kind 返回 `None`。
pub fn schema_of(kind: &str) -> Option<Value> {
    let schema = match kind {
        "hardware_params" => schema_for!(HardwareParams),
        "cost_request" => schema_for!(CostRequest),
        "op_cost" => schema_for!(OpCost),
        "io_bound" => schema_for!(IoBound),
        "fusion_certificate" => schema_for!(FusionCertificate),
        "checkpoint_plan" => schema_for!(CheckpointPlan),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("cost schema is JSON serializable"))
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
