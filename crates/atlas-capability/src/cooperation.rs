//! Input, plan witnesses and the one shared execution of a goal-driven collaboration.
//! A route is not a measured value. Only a bound result cell can supply one.
//!
//! `held_inputs` 只用于规划层的「已持有输入」识别与引用契约校验：规划层把对应
//! schema 视为已持有，不为它重复规划生产者路线。按 `digest` 取回字节的物化由执行层
//! 完成，不在本模块。

pub use atlas_assembly_contract::TypedValue;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::artifacts::ArtifactRef;
use crate::{alternatives::AlternativeSearch, PlanReceipt};
mod law;
pub use law::{route_graph_key, shared_graph_keys, structural_violations};

pub const SCHEMA_COOPERATION_REQUEST: &str = "atlas.cooperation_request/1";
pub const SCHEMA_COOPERATION_REPORT: &str = "atlas.cooperation_report/1";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CooperationMode {
    Discover,
    Evaluate,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CooperationRequest {
    pub schema: String,
    pub mode: CooperationMode,
    /// Values have names as well as schemas: two matrices need not denote the same object.
    pub inputs: BTreeMap<String, TypedValue>,
    /// 调用方已在别处持有、本请求只按内容寻址引用的输入。
    ///
    /// 规划层据此把对应 `schema` 视为已持有，不为它重复规划生产者路线；
    /// held 内容的物化由执行层按 `digest` 完成，不在本模块。
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub held_inputs: BTreeMap<String, ArtifactRef>,
    pub targets: Vec<String>,
    pub max_solves: usize,
    pub max_routes: usize,
    /// Explicit removal experiment, not a soft preference. No underlying component is removed.
    #[serde(default)]
    pub omit_operations: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RouteOutcome {
    pub route_id: String,
    pub target: String,
    /// Root in the merged executable graph, absent when planning only.
    pub root: Option<String>,
    pub status: String,
    pub output: Option<TypedValue>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CooperationReport {
    pub schema: String,
    pub request: CooperationRequest,
    /// Binds the actual catalog, including the approved definitions used by planning.
    pub catalog_digest: String,
    pub search: AlternativeSearch,
    pub routes: Vec<RouteOutcome>,
    pub execution: Option<PlanReceipt>,
    pub report_digest: String,
}

/// Content identity for cooperation artifacts, using the shared workspace SHA primitive.
pub fn digest<T: Serialize>(value: &T) -> Result<String, String> {
    serde_json::to_vec(value).map(|b| atlas_digest::sha256_prefixed(&b)).map_err(|e| e.to_string())
}

/// 校验 `held_inputs`：名字去首尾空白后非空；名字与 inline `inputs` 键冲突即违规；
/// 逐条调用 [`ArtifactRef::violations`] 并以前缀（引用名与字段名）具名。
///
/// 返回空 `Vec` 表示全部通过；校验 fail-closed，绝不静默放行。
pub fn held_inputs_violations(request: &CooperationRequest) -> Vec<String> {
    let mut violations = Vec::new();
    for (name, artifact) in &request.held_inputs {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            violations.push(format!("held_inputs 名字 `{name}` 去首尾空白后为空"));
        }
        let conflicts = request.inputs.contains_key(name)
            || (!trimmed.is_empty() && request.inputs.keys().any(|key| key.trim() == trimmed));
        if conflicts {
            violations.push(format!("held_inputs `{name}` 与 inline inputs 的键冲突"));
        }
        for field_violation in artifact.violations() {
            violations.push(format!("held_inputs `{name}`: {field_violation}"));
        }
    }
    violations
}

/// 请求级校验入口，供调用方与后续规则使用。
///
/// 目前覆盖 `held_inputs` 的名字与逐字段引用契约；返回空 `Vec` 表示通过，
/// 违规信息一律具名、fail-closed。
pub fn cooperation_request_violations(request: &CooperationRequest) -> Vec<String> {
    held_inputs_violations(request)
}

#[cfg(test)]
mod tests;
