//! 多轴偏序的前沿与不可比结构（M 系列 M6 裁决接入）。
//!
//! M6 的裁决是 `组件`：对象是「给定调用方声明的候选集与轴读数，多轴偏序的全局不变量
//! （极大元前沿、反链、Dilworth 宽度、最小链分解、Mirsky 分层、线性扩展，以及
//! 『哪几对因真实权衡不可比 / 哪几对只因缺读数不可比』的二分）能否被结构化地求出」。
//! 本 adapter 把四份 operation 接成可调用端口，并把三态语义如实映射到组件协议状态。
//!
//! 边界：本组件不读任何候选 payload，不加载任何模型，不生成读数、不做单位换算、
//! 不判断可比性（只消费 digest 的字符串相等）。**轴集合由输入声明，不得硬编码两轴**。
//! 真实模型候选集与未声明的轴 ⇒ `undetermined` / `missing`。

use crate::adapters::adapter::{failure, operation, parse, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_order::{
    evaluate_order, OrderError, OrderRequest, VIEW_ANTICHAIN, VIEW_DOMINANCE, VIEW_FRONTIER,
    VIEW_STRUCTURE,
};
use serde_json::json;
use std::collections::BTreeMap;

/// 多轴偏序组件（M6 接入；纯序结构，不产出标量总分）。
pub struct OrderComponents;

impl ComponentAdapter for OrderComponents {
    fn component(&self) -> Component {
        Component {
            id: "order".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "order",
                    "frontier",
                    &[(
                        "request",
                        atlas_order::SCHEMA_ORDER_REQUEST,
                        "轴声明（id/direction/quantum/unit）+ 候选逐轴读数与口径摘要 + 切片预算；不读 payload",
                    )],
                    (
                        "report",
                        atlas_order::SCHEMA_ORDER_REPORT,
                        "全局极大元前沿 / 确定前沿 / 宽度双报（known_only 与含孤立）/ 孤立候选",
                    ),
                    true,
                    None,
                ),
                operation(
                    "order",
                    "antichain",
                    &[(
                        "request",
                        atlas_order::SCHEMA_ORDER_REQUEST,
                        "同一份请求；反链、Dilworth 宽度与最小链分解在切片偏序上求值",
                    )],
                    (
                        "report",
                        atlas_order::SCHEMA_ORDER_REPORT,
                        "最大反链证书 / 宽度 / 最小链分解 / Mirsky 分层 / 高度",
                    ),
                    true,
                    None,
                ),
                operation(
                    "order",
                    "dominance",
                    &[(
                        "request",
                        atlas_order::SCHEMA_ORDER_REQUEST,
                        "同一份请求；逐对支配 / 权衡 / 打平 / 未定二分",
                    )],
                    (
                        "report",
                        atlas_order::SCHEMA_ORDER_REPORT,
                        "逐对关系（含具名缺口与 scope 边界）/ 全局传递性 witness",
                    ),
                    true,
                    None,
                ),
                operation(
                    "order",
                    "structure",
                    &[(
                        "request",
                        atlas_order::SCHEMA_ORDER_REQUEST,
                        "同一份请求；完整结构与切片报告",
                    )],
                    (
                        "report",
                        atlas_order::SCHEMA_ORDER_REPORT,
                        "前沿 / 宽度双报 / 反链 / 链分解 / 分层 / 线性扩展 / 逐对关系 / 切片",
                    ),
                    true,
                    None,
                ),
            ],
            non_authorities: vec![
                "model execution".into(),
                "loading candidate payloads".into(),
                "generating or normalizing readings".into(),
                "deciding comparability (that reads digests, it does not compute them)".into(),
                "producing a scalar total score".into(),
                "ranking or recommending".into(),
                "arithmetic promotion between axes".into(),
                "implementing interval arithmetic".into(),
                "treating missing readings as incomparability".into(),
                "treating incomparability as missing readings".into(),
            ],
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        invoke(operation, inputs)
    }
}

/// 把 OrderError 的三态语义映射到组件协议状态。
fn status_of(error: &OrderError) -> ResultStatus {
    match error {
        OrderError::Missing(_) => ResultStatus::NeedsInput,
        OrderError::Undetermined(_) => ResultStatus::Undetermined,
        OrderError::NeedsBackend(_) => ResultStatus::NeedsComponent,
    }
}

fn code_of(error: &OrderError) -> &'static str {
    match error {
        OrderError::Missing(_) => "order_input_missing",
        OrderError::Undetermined(_) => "order_undetermined",
        OrderError::NeedsBackend(_) => "order_backend_required",
    }
}

/// 把 [`OrderError`] 变成带原因与解锁条件的失败结果。
fn failure_of(operation: &Operation, error: OrderError) -> OperationResult {
    failure(
        operation,
        status_of(&error),
        code_of(&error),
        "request",
        error.reason(),
        "supply the declared axis/candidate/reading field or complete the named backend",
    )
}

/// Invoke one order operation.
pub fn invoke(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
    let view = match operation.id.as_str() {
        "order.frontier" => VIEW_FRONTIER,
        "order.antichain" => VIEW_ANTICHAIN,
        "order.dominance" => VIEW_DOMINANCE,
        "order.structure" => VIEW_STRUCTURE,
        other => {
            return failure(
                operation,
                ResultStatus::Error,
                "unknown_operation",
                "operation",
                format!("unknown order operation {other}"),
                "use a declared order operation",
            )
        }
    };
    let request = match parse::<OrderRequest>(operation, inputs, "request") {
        Ok(request) => request,
        Err(result) => return result,
    };
    match evaluate_order(&request, view) {
        Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
        Err(error) => failure_of(operation, error),
    }
}
