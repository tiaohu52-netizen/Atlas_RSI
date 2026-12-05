//! `execution`：适配器 manifest 自述的执行面，按它判定「这次能不能进执行路径」。
//!
//! 形状与 `atlas_runtime/adapters/base.py` 的 `execution_declaration` 同形，三个固定键：
//! `status`（`ready` = 能进执行路径 / `not_ready` = 进不去）、`surface`（这次能用的
//! 执行面）、`reason`（进不去时的原因）。Rust 侧只在这里读它：能力路由
//! （`capability.route` / `capability.negotiate`）与 `atlas capability` 面共用同一份判定，
//! 不各读各的。
//!
//! 自述「进不去」时按 `status` 与 `reason` 具名拒绝：不折成 `false` / `0` / 空，
//! 也不替适配器补一个它没给的原因。

use serde::Serialize;
use serde_json::Value;

use crate::{CapabilityGap, ProviderDecl, TargetQuantity};

/// 适配器 manifest 里执行面自述的键。
pub const EXECUTION_FIELD: &str = "execution";
/// 能进执行路径的状态词。
pub const EXECUTION_READY: &str = "ready";
/// 声明可用的状态词（与协商其余部分同一口径）。
const USABLE: [&str; 2] = ["ready", "ok"];
/// manifest 里没有 `execution` 块时的状态词。
pub const EXECUTION_UNDECLARED: &str = "undeclared";
/// 有 `execution` 块但没有可读 `status` 时的状态词。
pub const EXECUTION_MISSING_STATUS: &str = "missing_status";

/// 一份 manifest 的执行面判定：`status` / `surfaces` / `reason` 原样带出。
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ExecutionVerdict {
    /// `ready` / `not_ready` / `undeclared` / `missing_status` / 适配器给的任意状态词。
    pub status: String,
    /// 这次能用的执行面（自述里的面名列表）。
    pub surfaces: Vec<String>,
    /// 进不去时的原因；自述没给就留空缺（不补）。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 这份自述能不能进执行路径；`undeclared` / `missing_status` 都不是「能」。
    pub enterable: bool,
}

/// 读一份 manifest 的 `execution` 自述 ⇒ 判定。
pub fn execution_verdict(document: &Value) -> ExecutionVerdict {
    let block = match document.get(EXECUTION_FIELD) {
        Some(value) if !value.is_null() => value,
        _ => {
            return ExecutionVerdict {
                status: EXECUTION_UNDECLARED.into(),
                surfaces: Vec::new(),
                reason: Some(format!(
                    "manifest 没有 `{EXECUTION_FIELD}` 自述；未声明 ≠ 能进执行路径"
                )),
                enterable: false,
            }
        }
    };
    let Some(object) = block.as_object() else {
        return ExecutionVerdict {
            status: EXECUTION_MISSING_STATUS.into(),
            surfaces: Vec::new(),
            reason: Some(format!(
                "`{EXECUTION_FIELD}` 不是对象（读不出 status / surface / reason）"
            )),
            enterable: false,
        };
    };
    let status = object
        .get("status")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    if status.is_empty() {
        return ExecutionVerdict {
            status: EXECUTION_MISSING_STATUS.into(),
            surfaces: Vec::new(),
            reason: Some(format!(
                "`{EXECUTION_FIELD}` 没有 status 字段；未声明 ≠ 能进执行路径"
            )),
            enterable: false,
        };
    }
    let surfaces = object
        .get("surface")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    let reason = object
        .get("reason")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_string);
    ExecutionVerdict {
        status: status.to_string(),
        surfaces,
        reason,
        enterable: USABLE.contains(&status),
    }
}

/// provider 的 manifest 带出的执行面判定；provider 没给 manifest ⇒ `None`（没有自述可读）。
pub fn provider_execution_verdict(provider: &ProviderDecl) -> Option<ExecutionVerdict> {
    provider.declaration.as_ref().map(execution_verdict)
}

/// 这个目标量是否要走该 provider 声明的执行面。
///
/// 判据只用两方各自声明的事实：目标量要求的访问面，与适配器 `execution.surface`
/// 里自己列出的执行面。目标量没声明访问面时，只有它明确声明触达模型才走执行面。
fn needs_execution(verdict: &ExecutionVerdict, target: &TargetQuantity) -> bool {
    if target.requires_model_access == Some(false) {
        return false;
    }
    if target.required_surfaces.is_empty() {
        return target.requires_model_access == Some(true);
    }
    target
        .required_surfaces
        .iter()
        .any(|surface| verdict.surfaces.iter().any(|declared| declared == surface))
}

/// 自述「进不去」时的**具名**阻塞；能进 / 没自述 / 该目标不走执行面 ⇒ `None`。
pub fn execution_gap(provider: &ProviderDecl, target: &TargetQuantity) -> Option<CapabilityGap> {
    let verdict = provider_execution_verdict(provider)?;
    if verdict.enterable || !needs_execution(&verdict, target) {
        return None;
    }
    let detail = match (verdict.status.as_str(), verdict.reason.as_deref()) {
        (EXECUTION_MISSING_STATUS, Some(reason)) => format!(
            "适配器 `{}` 的 `{EXECUTION_FIELD}` 自述读不出可用状态：{reason}",
            provider.id
        ),
        (EXECUTION_MISSING_STATUS, None) => format!(
            "适配器 `{}` 的 `{EXECUTION_FIELD}` 自述读不出可用状态",
            provider.id
        ),
        (status, Some(reason)) => format!(
            "适配器 `{}` 自述不能进执行路径（`{EXECUTION_FIELD}.status={status}`）：{reason}",
            provider.id
        ),
        (status, None) => format!(
            "适配器 `{}` 自述不能进执行路径（`{EXECUTION_FIELD}.status={status}`）且没有给出 reason",
            provider.id
        ),
    };
    Some(CapabilityGap {
        kind: "blocked_declaration".into(),
        edge: format!(
            "provider:{}.{}.status={}",
            provider.id, EXECUTION_FIELD, verdict.status
        ),
        detail,
        unlock: format!(
            "让该适配器声明可执行的执行面（`{EXECUTION_FIELD}.status=ready`），或改用能进执行路径的适配器"
        ),
    })
}
