//! 账本契约的 JSON Schema 生成。
//!
//! 唯一源头是 Rust 类型（`schemars`）；`atlas schema` 只负责落盘。
//! 每一种 kind 都必须能由产物里的 `schema` 字段反查回来，否则
//! `atlas check` 会把产物判成未知种类并降级。

use schemars::schema_for;
use serde_json::Value;

use crate::audit::{LedgerAudit, SCHEMA_LEDGER_AUDIT};
use crate::program::{ProgramLedger, SCHEMA_PROGRAM_LEDGER};
use crate::query::{
    QueryCandidates, QueryPlanArtifact, SCHEMA_QUERY_CANDIDATES, SCHEMA_QUERY_PLAN,
};
use crate::report::{SelfReportLedger, SCHEMA_SELF_REPORT};
use crate::role::{RoleArtifact, RoleBuildRequest, SCHEMA_ROLE, SCHEMA_ROLE_BUILD_REQUEST};

/// 可导出的账本契约类型。
pub const SCHEMA_KINDS: [&str; 7] = [
    "self_report",
    "role",
    "query_candidates",
    "query_plan",
    "program_ledger",
    "ledger_audit",
    "role_build_request",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 7] = [
    ("self_report", SCHEMA_SELF_REPORT),
    ("role", SCHEMA_ROLE),
    ("query_candidates", SCHEMA_QUERY_CANDIDATES),
    ("query_plan", SCHEMA_QUERY_PLAN),
    ("program_ledger", SCHEMA_PROGRAM_LEDGER),
    ("ledger_audit", SCHEMA_LEDGER_AUDIT),
    ("role_build_request", SCHEMA_ROLE_BUILD_REQUEST),
];

/// 由产物里的 `schema` 标识反查 kind。
pub fn kind_of_schema(schema: &str) -> Option<&'static str> {
    SCHEMA_IDS
        .iter()
        .find(|(_, id)| *id == schema)
        .map(|(kind, _)| *kind)
}

/// 生成 schema；未知 kind 返回 `None`。
pub fn schema_of(kind: &str) -> Option<Value> {
    match kind {
        "self_report" => serde_json::to_value(schema_for!(SelfReportLedger)).ok(),
        "role" => serde_json::to_value(schema_for!(RoleArtifact)).ok(),
        "query_candidates" => serde_json::to_value(schema_for!(QueryCandidates)).ok(),
        "query_plan" => serde_json::to_value(schema_for!(QueryPlanArtifact)).ok(),
        "program_ledger" => serde_json::to_value(schema_for!(ProgramLedger)).ok(),
        "ledger_audit" => serde_json::to_value(schema_for!(LedgerAudit)).ok(),
        "role_build_request" => serde_json::to_value(schema_for!(RoleBuildRequest)).ok(),
        _ => None,
    }
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
