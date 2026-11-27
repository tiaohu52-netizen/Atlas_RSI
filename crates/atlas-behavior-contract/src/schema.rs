//! 黑盒行为契约的 JSON Schema 生成（`schema` feature 打开时编译）。
//!
//! 每份 kind 都由本 crate 的真实类型生成（schemars），**不是**手写 draft-07。
//! LP1 的 `schema/atlas.behavior_contract.schema.json` 只是研究草案；注册形态以本文件为准。

use schemars::schema_for;
use serde_json::Value;

use crate::behavior_contract::{
    BehaviorContract, BehaviorProjection, IoWitness, WitnessReport, WitnessRequest,
};
use crate::{
    SCHEMA_BEHAVIOR_CONTRACT, SCHEMA_BEHAVIOR_PROJECTION, SCHEMA_IO_WITNESS,
    SCHEMA_WITNESS_REPORT, SCHEMA_WITNESS_REQUEST,
};

/// 可导出的黑盒行为契约 kind。
pub const SCHEMA_KINDS: [&str; 5] = [
    "behavior_contract",
    "behavior_projection",
    "behavior_witness_request",
    "behavior_witness_report",
    "io_witness",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 5] = [
    ("behavior_contract", SCHEMA_BEHAVIOR_CONTRACT),
    ("behavior_projection", SCHEMA_BEHAVIOR_PROJECTION),
    ("behavior_witness_request", SCHEMA_WITNESS_REQUEST),
    ("behavior_witness_report", SCHEMA_WITNESS_REPORT),
    ("io_witness", SCHEMA_IO_WITNESS),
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
        "behavior_contract" => schema_for!(BehaviorContract),
        "behavior_projection" => schema_for!(BehaviorProjection),
        "behavior_witness_request" => schema_for!(WitnessRequest),
        "behavior_witness_report" => schema_for!(WitnessReport),
        "io_witness" => schema_for!(IoWitness),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("behavior contract schema is JSON serializable"))
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
