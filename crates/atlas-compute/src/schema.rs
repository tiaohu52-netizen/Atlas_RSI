//! `atlas.compute` family（计算 / 结果 / 派发 / 查询 / 查询结果）的 JSON Schema 生成。
//!
//! 与其它 family 一样，schema 由类型生成，不允许手写；注册表通过
//! [`schema_of`] 取用。导出入口只有 `atlas schema --kind <kind>`。

use serde_json::Value;

use crate::compare::Comparison;
use crate::contract::{Computation, ComputationResult, Derivation};
use crate::dispatch::ComputationDispatch;
use crate::object::{ConditionObject, CorpusObject, ModelObject, TaskObject, VariableObject};
use crate::query::{Query, QueryResult};
use crate::shard::ComputationShard;
use crate::nla::{CertificateRequest, MethodTable, StabilityCertificate};
use crate::{
    SCHEMA_COMPARISON, SCHEMA_COMPUTATION, SCHEMA_COMPUTATION_DISPATCH,
    SCHEMA_COMPUTATION_RESULT, SCHEMA_COMPUTATION_SHARD, SCHEMA_CONDITION, SCHEMA_CORPUS,
    SCHEMA_MODEL, SCHEMA_NLA_CERTIFICATE_REQUEST, SCHEMA_NLA_METHOD_TABLE,
    SCHEMA_NLA_STABILITY_CERTIFICATE, SCHEMA_QUERY, SCHEMA_QUERY_RESULT, SCHEMA_TASK,
    SCHEMA_VARIABLE, SCHEMA_DERIVATION,
};

/// 本 crate 产出的 kind。
pub const SCHEMA_KINDS: [&str; 16] = [
    "computation",
    "computation_result",
    "computation_dispatch",
    "computation_shard",
    "comparison",
    "query",
    "query_result",
    "model",
    "corpus",
    "variable",
    "task",
    "condition",
    "derivation",
    "nla_certificate_request",
    "nla_stability_certificate",
    "nla_method_table",
];

/// kind → schema 标识。
pub const SCHEMA_IDS: [(&str, &str); 16] = [
    ("computation", SCHEMA_COMPUTATION),
    ("computation_result", SCHEMA_COMPUTATION_RESULT),
    ("computation_dispatch", SCHEMA_COMPUTATION_DISPATCH),
    ("computation_shard", SCHEMA_COMPUTATION_SHARD),
    ("comparison", SCHEMA_COMPARISON),
    ("query", SCHEMA_QUERY),
    ("query_result", SCHEMA_QUERY_RESULT),
    ("model", SCHEMA_MODEL),
    ("corpus", SCHEMA_CORPUS),
    ("variable", SCHEMA_VARIABLE),
    ("task", SCHEMA_TASK),
    ("condition", SCHEMA_CONDITION),
    ("derivation", SCHEMA_DERIVATION),
    ("nla_certificate_request", SCHEMA_NLA_CERTIFICATE_REQUEST),
    ("nla_stability_certificate", SCHEMA_NLA_STABILITY_CERTIFICATE),
    ("nla_method_table", SCHEMA_NLA_METHOD_TABLE),
];

/// schema id → kind：先查本 crate 当前的 `SCHEMA_IDS`，再查旧格式迁移表。
///
/// 只认旧 id 不够：注册表按合并表反查，crate 自己也必须能反查自己的 id，
/// 否则同一个产物在两条路径上会得到不同答案。
pub fn kind_of_schema(schema: &str) -> Option<&'static str> {
    if let Some((kind, _)) = SCHEMA_IDS.iter().find(|(_, id)| *id == schema) {
        return Some(kind);
    }
    crate::migrate::legacy_kind(schema)
}

/// 按 kind 生成 schema；未知 kind 返回 `None`。
pub fn schema_of(kind: &str) -> Option<Value> {
    match kind {
        "computation" => Some(serde_json::to_value(schemars::schema_for!(Computation)).ok()?),
        "computation_result" => {
            Some(serde_json::to_value(schemars::schema_for!(ComputationResult)).ok()?)
        }
        "computation_dispatch" => {
            Some(serde_json::to_value(schemars::schema_for!(ComputationDispatch)).ok()?)
        }
        "computation_shard" => {
            Some(serde_json::to_value(schemars::schema_for!(ComputationShard)).ok()?)
        }
        "comparison" => Some(serde_json::to_value(schemars::schema_for!(Comparison)).ok()?),
        "query" => Some(serde_json::to_value(schemars::schema_for!(Query)).ok()?),
        "query_result" => Some(serde_json::to_value(schemars::schema_for!(QueryResult)).ok()?),
        "model" => Some(serde_json::to_value(schemars::schema_for!(ModelObject)).ok()?),
        "corpus" => Some(serde_json::to_value(schemars::schema_for!(CorpusObject)).ok()?),
        "variable" => Some(serde_json::to_value(schemars::schema_for!(VariableObject)).ok()?),
        "task" => Some(serde_json::to_value(schemars::schema_for!(TaskObject)).ok()?),
        "condition" => Some(serde_json::to_value(schemars::schema_for!(ConditionObject)).ok()?),
        "derivation" => Some(serde_json::to_value(schemars::schema_for!(Derivation)).ok()?),
        "nla_certificate_request" => {
            Some(serde_json::to_value(schemars::schema_for!(CertificateRequest)).ok()?)
        }
        "nla_stability_certificate" => {
            Some(serde_json::to_value(schemars::schema_for!(StabilityCertificate)).ok()?)
        }
        "nla_method_table" => {
            Some(serde_json::to_value(schemars::schema_for!(MethodTable)).ok()?)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests;
