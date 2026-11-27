//! T2-16：inquiry 必须对照**最终目录**（含批准组合），不是 discover 时刻的快照。
//!
//! 负例路径：后注册的 operation（批准组合走同一条注册路径）在刷新前对 inquiry.plan
//! 是 `unregistered_operation`；`refresh_inquiry_snapshot` 之后必须可见。
//! 本测试不执行模型、不读文件，只用目录数据与纯函数。

#![cfg(feature = "inquiry_components")]

use atlas_assembly::{
    operation, operation_result_ready, Catalog, Component, ComponentAdapter, CompositionDefinition,
    CompositionStep, InputValue, Operation, OperationResult, Port, TypedValue, TypedOutput,
};
use atlas_inquiry::{DeclaredStep, Inquiry, InquiryRequest};
use serde_json::json;
use std::collections::BTreeMap;

/// 一个在 discover 之后才注册的最小只读组件（模拟批准组合的注册时序）。
struct LateAdapter;

impl ComponentAdapter for LateAdapter {
    fn component(&self) -> Component {
        Component {
            id: "t".into(),
            version: "1".into(),
            operations: vec![operation(
                "t",
                "late",
                &[("x", "s.x", "测试输入")],
                ("y", "s.y", "测试输出"),
                true,
                None,
            )],
            non_authorities: vec![],
        }
    }

    fn invoke(
        &self,
        op: &Operation,
        inputs: &BTreeMap<String, TypedValue>,
    ) -> OperationResult {
        operation_result_ready(op, json!({"ok": true}), inputs)
    }
}

fn inquiry_with_step(operation_id: &str) -> Inquiry {
    Inquiry {
        id: "q1".into(),
        question_kind: "judge".into(),
        statement: "测试问题".into(),
        answer_form: "value".into(),
        required_evidence: "real_evidence".into(),
        steps: vec![DeclaredStep {
            id: "step1".into(),
            operation: operation_id.into(),
            serves: None,
            inputs: BTreeMap::new(),
            cost: BTreeMap::new(),
            required_evidence: None,
            stop_condition: None,
            predicted: None,
            required: true,
        }],
        ..Inquiry::default()
    }
}

fn plan_issues(catalog: &Catalog, operation_id: &str) -> Vec<String> {
    let request = InquiryRequest {
        inquiry: Some(inquiry_with_step(operation_id)),
        ..InquiryRequest::default()
    };
    let op = catalog
        .operation("inquiry.plan")
        .expect("inquiry.plan 必须已注册")
        .clone();
    let mut inputs = BTreeMap::new();
    inputs.insert(
        "request".to_string(),
        TypedValue {
            schema: "atlas.inquiry_request/1".into(),
            value: serde_json::to_value(&request).expect("request 序列化"),
        },
    );
    let result = catalog.invoke("inquiry.plan", &inputs);
    assert_eq!(
        result.status,
        atlas_assembly::ResultStatus::Ready,
        "inquiry.plan 应产出计划（缺陷在计划内部具名）：{:?}",
        result.issues
    );
    let value = result.output.expect("plan 输出").value;
    value
        .get("issues")
        .and_then(|issues| issues.as_array())
        .map(|items| {
            items
                .iter()
                .filter_map(|issue| issue.get("code").and_then(|code| code.as_str()))
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

#[test]
fn late_registered_operation_is_invisible_before_refresh_and_visible_after() {
    let mut catalog = Catalog::discover();
    catalog.register(LateAdapter);
    // 刷新前：discover 时刻的快照看不到后注册的 operation。
    let before = plan_issues(&catalog, "t.late");
    assert!(
        before.iter().any(|code| code == "unregistered_operation"),
        "刷新前必须具名未注册：{before:?}"
    );
    catalog.refresh_inquiry_snapshot();
    let after = plan_issues(&catalog, "t.late");
    assert!(
        !after.iter().any(|code| code == "unregistered_operation"),
        "刷新后不得再报未注册：{after:?}"
    );
}

#[test]
fn approved_composition_is_visible_to_inquiry_after_refresh() {
    let mut catalog = Catalog::discover();
    catalog.register(LateAdapter);
    // 批准组合：消费 t.late，声明类型化输出 s.y（与结晶注册同形）。
    let definition = CompositionDefinition {
        schema: "atlas.component_definition/1".into(),
        id: "comp.late".into(),
        version: "1".into(),
        inputs: vec![Port {
            name: "x".into(),
            schema: "s.x".into(),
            description: "组合公开输入".into(),
            required: true,
        }],
        steps: vec![CompositionStep {
            id: "s1".into(),
            operation: "t.late".into(),
            inputs: BTreeMap::from([(
                "x".to_string(),
                InputValue::Named {
                    name: "x".into(),
                    schema: "s.x".into(),
                },
            )]),
        }],
        outputs: vec!["s1".into()],
        locked_operations: BTreeMap::new(),
        typed_output: Some(TypedOutput {
            step: "s1".into(),
            schema: "s.y".into(),
        }),
    };
    catalog
        .register_composition(definition)
        .expect("组合注册必须通过静态校验");
    // 组合注册后、刷新前：inquiry 看不到（这正是 T2-16 修的缺口）。
    let before = plan_issues(&catalog, "comp.late");
    assert!(
        before.iter().any(|code| code == "unregistered_operation"),
        "刷新前组合必须对 inquiry 具名未注册：{before:?}"
    );
    catalog.refresh_inquiry_snapshot();
    let after = plan_issues(&catalog, "comp.late");
    assert!(
        !after.iter().any(|code| code == "unregistered_operation"),
        "刷新后组合必须可见：{after:?}"
    );
    // 既有 operation 不因刷新丢失。
    let existing = plan_issues(&catalog, "t.late");
    assert!(
        !existing.iter().any(|code| code == "unregistered_operation"),
        "刷新不得丢既有 operation：{existing:?}"
    );
}