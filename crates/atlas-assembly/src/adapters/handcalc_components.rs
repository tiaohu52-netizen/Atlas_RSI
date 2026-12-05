//! Hand-calc component operations: open, next, step, revalidate, close, narrow, check, show.
//!
//! The component is a **loop channel**, not a one-shot part call: `next`
//! keeps naming the next missing edge, `step` advances the loop, `revalidate`
//! reopens the invalidated edges and `check` recomputes the loop independently.
//!
//! Non-authorities are declared on the component itself: this component never
//! executes a model, never trains, never intervenes, never opens a network
//! connection, never runs an agent loop on its own, and never judges whether a
//! claim is true — a closure is only a **local** closure.

use crate::adapters::adapter::{failure, operation, parse, ready, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_handcalc::{
    HandcalcError, HandcalcOpenRequest, HandcalcRequest, HandcalcStore, SCHEMA_HANDCALC_CHECK_REPORT,
    SCHEMA_HANDCALC_LOOP, SCHEMA_HANDCALC_OPEN_REQUEST, SCHEMA_HANDCALC_REQUEST,
    SCHEMA_HANDCALC_RESULT,
};
use serde_json::json;
use std::collections::BTreeMap;

/// Hand-calc component.
pub struct HandcalcComponents;

fn store() -> Result<HandcalcStore, HandcalcError> {
    HandcalcStore::from_env()
}

fn error_result(
    operation: &Operation,
    error: HandcalcError,
) -> OperationResult {
    match error {
        HandcalcError::CloseRejected { message, remaining } => {
            let mut detail = message;
            for edge in &remaining {
                detail.push_str(&format!(
                    "\n- {}: {}",
                    atlas_handcalc::edges::edge_id(edge),
                    edge.instruction.lines().next().unwrap_or_default()
                ));
            }
            failure(
                operation,
                ResultStatus::Undetermined,
                "close_rejected",
                "loop",
                detail,
                "补齐列出的缺失边后重试 close；闭合只是局部闭合",
            )
        }
        HandcalcError::Usage(message) => failure(
            operation,
            ResultStatus::Error,
            "handcalc_usage",
            "request",
            message,
            "按 atlas.handcalc_request/1 的字段补齐请求",
        ),
        HandcalcError::Invalid(message) => failure(
            operation,
            ResultStatus::Error,
            "handcalc_invalid",
            "artifact",
            message,
            "产物不符合契约：按 atlas.handcalc_* 的字段修正",
        ),
        HandcalcError::NotFound(message) => failure(
            operation,
            ResultStatus::Error,
            "handcalc_not_found",
            "loop_id",
            message,
            "先 handcalc.open 或 handcalc.list 看已有的 loop",
        ),
        HandcalcError::Io(message) => failure(
            operation,
            ResultStatus::Error,
            "handcalc_io",
            "work_root",
            message,
            "检查 ATLAS_WORK 指向的目录是否可写",
        ),
    }
}

impl ComponentAdapter for HandcalcComponents {
    fn component(&self) -> Component {
        Component {
            id: "handcalc".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "handcalc",
                    "open",
                    &[(
                        "request",
                        SCHEMA_HANDCALC_OPEN_REQUEST,
                        "claim、预算与可选的义务台账（不声明闭合条件时第一条边是 declaration）",
                    )],
                    (
                        "loop",
                        SCHEMA_HANDCALC_LOOP,
                        "新建的手算 loop 清单",
                    ),
                    true,
                    None,
                ),
                operation(
                    "handcalc",
                    "next",
                    &[(
                        "request",
                        SCHEMA_HANDCALC_REQUEST,
                        "loop_id",
                    )],
                    (
                        "result",
                        SCHEMA_HANDCALC_RESULT,
                        "下一条缺失边与剩余边（没有边时 edge 为 null、closable 为真）",
                    ),
                    true,
                    None,
                ),
                operation(
                    "handcalc",
                    "step",
                    &[(
                        "request",
                        SCHEMA_HANDCALC_REQUEST,
                        "loop_id 与当前边的一份手算证据",
                    )],
                    (
                        "result",
                        SCHEMA_HANDCALC_RESULT,
                        "推进后的状态与新的下一条边",
                    ),
                    true,
                    None,
                ),
                operation(
                    "handcalc",
                    "revalidate",
                    &[(
                        "request",
                        SCHEMA_HANDCALC_REQUEST,
                        "loop_id、变更的 binding 与新的模型身份",
                    )],
                    (
                        "result",
                        SCHEMA_HANDCALC_RESULT,
                        "重验结论、被降级的条目与重新打开的边",
                    ),
                    true,
                    None,
                ),
                operation(
                    "handcalc",
                    "close",
                    &[(
                        "request",
                        SCHEMA_HANDCALC_REQUEST,
                        "loop_id",
                    )],
                    (
                        "result",
                        SCHEMA_HANDCALC_RESULT,
                        "局部闭合结果（不满足时拒绝并列出剩余边）",
                    ),
                    true,
                    None,
                ),
                operation(
                    "handcalc",
                    "narrow",
                    &[(
                        "request",
                        SCHEMA_HANDCALC_REQUEST,
                        "loop_id 与收窄理由",
                    )],
                    (
                        "result",
                        SCHEMA_HANDCALC_RESULT,
                        "记为 narrowed 的状态与保留的剩余边",
                    ),
                    true,
                    None,
                ),
                operation(
                    "handcalc",
                    "check",
                    &[(
                        "request",
                        SCHEMA_HANDCALC_REQUEST,
                        "loop_id",
                    )],
                    (
                        "report",
                        SCHEMA_HANDCALC_CHECK_REPORT,
                        "独立复算报告（不采信 loop.json 里的 status）",
                    ),
                    true,
                    None,
                ),
                operation(
                    "handcalc",
                    "show",
                    &[(
                        "request",
                        SCHEMA_HANDCALC_REQUEST,
                        "loop_id",
                    )],
                    (
                        "result",
                        SCHEMA_HANDCALC_RESULT,
                        "loop 清单、会话、义务台账与剩余边",
                    ),
                    true,
                    None,
                ),
            ],
            non_authorities: vec![
                "model execution".into(),
                "training".into(),
                "intervention".into(),
                "automatic agent loops".into(),
                "network access".into(),
                "judging whether a claim is true (a closure is only a local closure)".into(),
                "verifying that a hand-computed number is mathematically correct (only that it is declared, digest-bound and self-consistent)".into(),
            ],
        }
    }

    fn invoke(
        &self,
        operation: &Operation,
        inputs: &BTreeMap<String, TypedValue>,
    ) -> OperationResult {
        match operation.id.as_str() {
            "handcalc.open" => {
                let request = match parse::<HandcalcOpenRequest>(operation, inputs, "request") {
                    Ok(request) => request,
                    Err(result) => return result,
                };
                let store = match store() {
                    Ok(store) => store,
                    Err(error) => return error_result(operation, error),
                };
                match atlas_handcalc::open(&store, request) {
                    Ok(manifest) => ready(operation, json!(manifest), inputs),
                    Err(error) => error_result(operation, error),
                }
            }
            "handcalc.next" => {
                let request = match parse::<HandcalcRequest>(operation, inputs, "request") {
                    Ok(request) => request,
                    Err(result) => return result,
                };
                let store = match store() {
                    Ok(store) => store,
                    Err(error) => return error_result(operation, error),
                };
                match atlas_handcalc::next(&store, &request.loop_id) {
                    Ok(result) => ready(operation, json!(result), inputs),
                    Err(error) => error_result(operation, error),
                }
            }
            "handcalc.step" => {
                let request = match parse::<HandcalcRequest>(operation, inputs, "request") {
                    Ok(request) => request,
                    Err(result) => return result,
                };
                let store = match store() {
                    Ok(store) => store,
                    Err(error) => return error_result(operation, error),
                };
                match atlas_handcalc::step(&store, request) {
                    Ok(result) => ready(operation, json!(result), inputs),
                    Err(error) => error_result(operation, error),
                }
            }
            "handcalc.revalidate" => {
                let request = match parse::<HandcalcRequest>(operation, inputs, "request") {
                    Ok(request) => request,
                    Err(result) => return result,
                };
                let store = match store() {
                    Ok(store) => store,
                    Err(error) => return error_result(operation, error),
                };
                match atlas_handcalc::revalidate(&store, request) {
                    Ok(result) => ready(operation, json!(result), inputs),
                    Err(error) => error_result(operation, error),
                }
            }
            "handcalc.close" => {
                let request = match parse::<HandcalcRequest>(operation, inputs, "request") {
                    Ok(request) => request,
                    Err(result) => return result,
                };
                let store = match store() {
                    Ok(store) => store,
                    Err(error) => return error_result(operation, error),
                };
                match atlas_handcalc::close(&store, request) {
                    Ok(result) => ready(operation, json!(result), inputs),
                    Err(error) => error_result(operation, error),
                }
            }
            "handcalc.narrow" => {
                let request = match parse::<HandcalcRequest>(operation, inputs, "request") {
                    Ok(request) => request,
                    Err(result) => return result,
                };
                let store = match store() {
                    Ok(store) => store,
                    Err(error) => return error_result(operation, error),
                };
                match atlas_handcalc::narrow(&store, request) {
                    Ok(result) => ready(operation, json!(result), inputs),
                    Err(error) => error_result(operation, error),
                }
            }
            "handcalc.check" => {
                let request = match parse::<HandcalcRequest>(operation, inputs, "request") {
                    Ok(request) => request,
                    Err(result) => return result,
                };
                let store = match store() {
                    Ok(store) => store,
                    Err(error) => return error_result(operation, error),
                };
                match atlas_handcalc::check(&store, &request.loop_id) {
                    Ok(report) => ready(operation, json!(report), inputs),
                    Err(error) => error_result(operation, error),
                }
            }
            "handcalc.show" => {
                let request = match parse::<HandcalcRequest>(operation, inputs, "request") {
                    Ok(request) => request,
                    Err(result) => return result,
                };
                let store = match store() {
                    Ok(store) => store,
                    Err(error) => return error_result(operation, error),
                };
                match atlas_handcalc::show(&store, &request.loop_id) {
                    Ok(result) => ready(operation, json!(result), inputs),
                    Err(error) => error_result(operation, error),
                }
            }
            other => failure(
                operation,
                ResultStatus::Error,
                "unknown_operation",
                other,
                format!("未知操作 {other}"),
                "看 atlas component list 里 handcalc 组件声明的操作",
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_root(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("系统时钟必须晚于 Unix 纪元")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "atlas-handcalc-component-{tag}-{}-{}",
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&path).expect("create temp root");
        path
    }

    /// The component must expose the whole channel, not one part call.
    #[test]
    fn the_component_declares_the_whole_channel_and_its_non_authorities() {
        let component = HandcalcComponents.component();
        assert_eq!(component.id, "handcalc");
        let ids: Vec<&str> = component
            .operations
            .iter()
            .map(|operation| operation.id.as_str())
            .collect();
        for expected in [
            "handcalc.open",
            "handcalc.next",
            "handcalc.step",
            "handcalc.revalidate",
            "handcalc.close",
            "handcalc.narrow",
            "handcalc.check",
            "handcalc.show",
        ] {
            assert!(ids.contains(&expected), "组件必须声明操作 {expected}");
        }
        let joined = component.non_authorities.join(" | ");
        for expected in [
            "model execution",
            "training",
            "intervention",
            "automatic agent loops",
            "network access",
            "judging whether a claim is true",
            "mathematically correct",
        ] {
            assert!(
                joined.contains(expected),
                "组件必须声明非权威项 {expected}"
            );
        }
    }

    /// The catalog must expose the component to component invoke.
    #[test]
    fn the_catalog_exposes_the_handcalc_component() {
        let catalog = crate::Catalog::discover();
        let manifest = catalog.manifest();
        let names: Vec<&str> = manifest["components"]
            .as_array()
            .map(|items| {
                items
                    .iter()
                    .filter_map(|item| item.get("id").and_then(|id| id.as_str()))
                    .collect()
            })
            .unwrap_or_default();
        assert!(
            names.contains(&"handcalc"),
            "目录里必须能看到 handcalc 组件"
        );
    }

    /// open + next must work through the component route.
    #[test]
    fn the_component_opens_a_loop_and_names_the_next_edge() {
        let root = temp_root("open-next");
        let saved = std::env::var("ATLAS_WORK").ok();
        std::env::set_var("ATLAS_WORK", &root);
        let outcome = drive_open_and_next();
        if let Some(value) = saved {
            std::env::set_var("ATLAS_WORK", value);
        }
        let _ = fs::remove_dir_all(&root);
        outcome.expect("handcalc.open / handcalc.next");
    }

    fn drive_open_and_next() -> Result<(), String> {
        let adapter = HandcalcComponents;
        let component = adapter.component();
        let open_operation = component
            .operations
            .iter()
            .find(|operation| operation.id == "handcalc.open")
            .expect("handcalc.open");
        let next_operation = component
            .operations
            .iter()
            .find(|operation| operation.id == "handcalc.next")
            .expect("handcalc.next");
        let request = json!({
            "schema": SCHEMA_HANDCALC_OPEN_REQUEST,
            "id": "component-loop",
            "created_at": "2026-01-01T00:00:00Z",
            "claim": {
                "subject_id": "subject-1",
                "proposition_kind": "performance_claim",
                "statement": "手算通道能持续命名缺失边"
            },
            "budget": { "max_steps": 4, "max_revisions": 2, "used_steps": 0, "used_revisions": 0 }
        });
        let inputs = BTreeMap::from([(
            "request".to_string(),
            TypedValue {
                schema: SCHEMA_HANDCALC_OPEN_REQUEST.to_string(),
                value: request,
            },
        )]);
        let opened = adapter.invoke(open_operation, &inputs);
        assert_eq!(opened.status, ResultStatus::Ready);

        let request = json!({
            "schema": SCHEMA_HANDCALC_REQUEST,
            "loop_id": "component-loop"
        });
        let inputs = BTreeMap::from([(
            "request".to_string(),
            TypedValue {
                schema: SCHEMA_HANDCALC_REQUEST.to_string(),
                value: request,
            },
        )]);
        let next = adapter.invoke(next_operation, &inputs);
        assert_eq!(next.status, ResultStatus::Ready);
        let value = next.output.expect("output").value;
        let edge = value.get("edge").expect("next edge");
        assert_eq!(
            edge.get("kind").and_then(|kind| kind.as_str()),
            Some("declaration"),
            "没声明闭合条件时第一条边必须是 declaration"
        );
        Ok(())
    }
}
