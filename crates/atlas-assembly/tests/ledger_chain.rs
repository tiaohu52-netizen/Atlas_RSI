//! 决策账本链条：`ledger role` → `ledger report`（→ `query` → `ledger audit`）。
//!
//! 与 `prescribe_chain.rs` 同因：这三个命令此前只存在于 CLI 子命令表，`component compose`
//! 对它们回「unknown_operation」，于是 `ledger.audit`（已注册）的上游根本接不进来。

use atlas_assembly::*;
use serde_json::{json, Value};
use std::collections::BTreeMap;

/// 最小角色卡声明：模型 / 语料身份 + 空变量 / 任务 / 数据点。
fn role_declaration() -> Value {
    json!({
        "schema": "atlas.role/1",
        "model": "hf:test/model",
        "corpus": "en_general",
        "cond_threshold": 100.0,
        "variables": [],
        "tasks": [],
        "data": [],
    })
}

#[test]
fn ledger_build_role_and_build_report_are_registered() {
    let catalog = Catalog::discover();
    for operation in ["ledger.build_role", "ledger.build_report", "ledger.build_program"] {
        assert!(
            catalog.operation(operation).is_some(),
            "{operation} 必须注册，否则 ledger.audit 的上游接不进来"
        );
    }
    let build_role = catalog.operation("ledger.build_role").unwrap();
    assert_eq!(build_role.output.schema, "atlas.role/1");
    let build_report = catalog.operation("ledger.build_report").unwrap();
    assert_eq!(build_report.output.schema, "atlas.self_report/1");
}

#[test]
fn the_ledger_role_to_report_chain_composes() {
    let mut role_inputs = BTreeMap::new();
    role_inputs.insert(
        "request".into(),
        inline(
            "atlas.role_build_request/1",
            json!({
                "schema": "atlas.role_build_request/1",
                "artifacts": [role_declaration()],
                "cond_threshold": 100.0,
                "replicas": ["seed:0"],
            }),
        ),
    );
    let mut report_inputs = BTreeMap::new();
    report_inputs.insert(
        "role".into(),
        InputValue::Step {
            step: "role".into(),
            pointer: String::new(),
            schema: "atlas.role/1".into(),
        },
    );
    report_inputs.insert("cross_model".into(), inline("atlas.value.bool/1", json!(false)));
    let result = compose(
        &Catalog::discover(),
        None,
        &Composition {
            schema: "atlas.assembly.composition/1".into(),
            id: "ledger.role_to_report".into(),
            inputs: BTreeMap::new(),
            steps: vec![
                CompositionStep {
                    id: "role".into(),
                    operation: "ledger.build_role".into(),
                    inputs: role_inputs,
                },
                CompositionStep {
                    id: "report".into(),
                    operation: "ledger.build_report".into(),
                    inputs: report_inputs,
                },
            ],
            outputs: vec!["report".into()],
        },
    );
    assert!(result.complete, "{:#?}", result.steps);
    let report = result.outputs.get("report").expect("账本要留在组合输出里");
    assert_eq!(report.schema, "atlas.self_report/1");
}

#[test]
fn role_build_request_refuses_an_empty_input_list() {
    let request = json!({
        "schema": "atlas.role_build_request/1",
        "artifacts": [],
        "replicas": [],
    });
    let parsed: atlas_ledger::RoleBuildRequest =
        serde_json::from_value(request).expect("能解析");
    let error = parsed.build().expect_err("空输入必须拒收");
    assert!(error.to_string().contains("角色卡输入为空"), "{error}");
}

#[test]
fn report_source_validation_refuses_having_none() {
    assert!(
        atlas_ledger::validate_report_source(false, false).is_err(),
        "role 与 extra 都不能少"
    );
    assert!(atlas_ledger::validate_report_source(true, false).is_ok());
    assert!(atlas_ledger::validate_report_source(false, true).is_ok());
}
