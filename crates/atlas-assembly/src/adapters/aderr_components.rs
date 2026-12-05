//! AD 舍入误差算术的组件接入（K 系列 K38 裁决接入）。
//!
//! K38 的裁决是 `边`：operation `cost.ad_error` 落在既有 `cost` 组件内，与 K5/K29/K35
//! 等同组件。本 adapter 声明该 operation，并把三态语义如实映射到组件协议状态。
//!
//! 边界：本组件不读任何 payload，不加载任何模型，不执行前向/反向。真实模型计算图与激活
//! ⇒ `needs_backend`（缺受控后端）。与 **K29** `cost.adcost`（AD **代价**）划界：本组件是
//! AD **舍入误差**算术，不是代价。
//!
//! 注册语义：`cost` 组件由 K5/K29/K35 等共同拥有，而 [`crate::discovery::catalog::Catalog`]
//! 在重新注册一个 owner 时会整组替换其路由。本 adapter 因此复用既有 [`CostComponents`]
//! 的声明并追加 `cost.ad_error`，使注册后既有 cost 路由不丢失；未识别的 operation 交回
//! 既有 cost adapter 处理。

use crate::adapters::adapter::{failure, operation, parse, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_aderr::{evaluate_aderr, AderrError, AderrRequest};
use serde_json::json;
use std::collections::BTreeMap;

/// AD 舍入误差组件（K38 接入；纯算术，不读 payload）。
pub struct AderrComponents;

impl ComponentAdapter for AderrComponents {
    fn component(&self) -> Component {
        // 复用既有 cost 声明并追加本 operation，避免整组替换时丢失 K5/K29/K35 路由。
        let mut component = crate::adapters::cost_components::CostComponents.component();
        component.operations.push(operation(
            "cost",
            "ad_error",
            &[(
                "request",
                atlas_aderr::SCHEMA_AD_ERROR_REQUEST,
                "per-operator condition numbers + unit roundoff u + n_ops + declared reverse factor; no payload read",
            )],
            (
                "bound",
                atlas_aderr::SCHEMA_AD_ERROR,
                "forward/reverse first-order rounding error bounds + optimal mode",
            ),
            true,
            None,
        ));
        component.non_authorities.push(
            "mixing the AD rounding error bound with the AD mode cost as one estimator".into(),
        );
        component
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        invoke(operation, inputs)
    }
}

/// 把 K38 的三态语义映射到组件协议状态。
fn aderr_status_of(error: &AderrError) -> ResultStatus {
    match error {
        AderrError::Missing(_) => ResultStatus::NeedsInput,
        AderrError::Undetermined(_) => ResultStatus::Undetermined,
        AderrError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn aderr_code_of(error: &AderrError) -> &'static str {
    match error {
        AderrError::Missing(_) => "aderr_input_missing",
        AderrError::Undetermined(_) => "aderr_undetermined",
        AderrError::NeedsBackend(_) => "aderr_backend_required",
    }
}

/// 把 [`AderrError`] 变成带原因与解锁条件的失败结果。
fn aderr_failure_of(operation: &Operation, error: AderrError) -> OperationResult {
    failure(
        operation,
        aderr_status_of(&error),
        aderr_code_of(&error),
        "request",
        error.reason(),
        "supply the declared condition/roundoff field or complete the named backend",
    )
}

/// Invoke one cost.ad_error operation; other cost operations fall through to the
/// existing cost adapter so the shared component keeps its full route set.
pub fn invoke(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
    match operation.id.as_str() {
        "cost.ad_error" => {
            let request = match parse::<AderrRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_aderr(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => aderr_failure_of(operation, error),
            }
        }
        _ => crate::adapters::cost_components::invoke(operation, inputs),
    }
}
