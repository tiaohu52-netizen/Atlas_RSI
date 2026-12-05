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

/// 协作请求的 schema 标识。
pub const SCHEMA_COOPERATION_REQUEST: &str = "atlas.cooperation_request/1";
/// 协作报告的 schema 标识。
pub const SCHEMA_COOPERATION_REPORT: &str = "atlas.cooperation_report/1";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
/// 协作的两种模式：`discover` 只搜索并规划路线，`evaluate` 继续求值到读数。
pub enum CooperationMode {
    /// 只搜索并规划路线，不求值。
    Discover,
    /// 规划后继续执行，产出各目标的值。
    Evaluate,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
/// 一次协作请求：模式、具名输入、已持有输入、目标与搜索预算。
pub struct CooperationRequest {
    /// 契约标识；本 crate 只接受协作请求自己的 schema。
    pub schema: String,
    /// 协作模式，决定这条请求是否执行到读数。
    pub mode: CooperationMode,
    /// Values have names as well as schemas: two matrices need not denote the same object.
    pub inputs: BTreeMap<String, TypedValue>,
    /// 调用方已在别处持有、本请求只按内容寻址引用的输入。
    ///
    /// 规划层据此把对应 `schema` 视为已持有，不为它重复规划生产者路线；
    /// held 内容的物化由执行层按 `digest` 完成，不在本模块。
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub held_inputs: BTreeMap<String, ArtifactRef>,
    /// 要求产出的目标 schema 列表；每条目标对应一条待规划的路线。
    pub targets: Vec<String>,
    /// 搜索阶段最多枚举多少个候选解；超出即停。
    pub max_solves: usize,
    /// 报告里最多保留多少条路线；超出即停。
    pub max_routes: usize,
    /// Explicit removal experiment, not a soft preference. No underlying component is removed.
    #[serde(default)]
    pub omit_operations: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
/// 一条路线在一次协作请求下的结果：目标、根节点、终态与输出。
pub struct RouteOutcome {
    /// 路线标识，在一次报告内唯一，用于把结果与搜索树里的节点对上。
    pub route_id: String,
    /// 该路线满足的目标 schema。
    pub target: String,
    /// Root in the merged executable graph, absent when planning only.
    pub root: Option<String>,
    /// 路线终态词，说明这条路线是产出了输出还是停在未定、缺输入或待后端。
    pub status: String,
    /// 路线执行出的值；只规划时不产出。
    pub output: Option<TypedValue>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
/// 一次协作的完整报告：请求、目录绑定、搜索记录、路线结果与执行收据。
pub struct CooperationReport {
    /// 契约标识；协作报告自己的 schema。
    pub schema: String,
    /// 被回答的那份请求，原样内联，报告与请求因此可逐字段对上。
    pub request: CooperationRequest,
    /// Binds the actual catalog, including the approved definitions used by planning.
    pub catalog_digest: String,
    /// 搜索阶段的备选枚举记录（候选解与剪枝理由）。
    pub search: AlternativeSearch,
    /// 每条目标对应的路线结果，按目标顺序排列。
    pub routes: Vec<RouteOutcome>,
    /// 执行阶段的计划收据；只规划时为 `None`。
    pub execution: Option<PlanReceipt>,
    /// 报告自身的内容摘要，使报告可作为不可变产物被引用。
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
