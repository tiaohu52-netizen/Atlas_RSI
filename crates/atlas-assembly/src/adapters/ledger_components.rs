//! Ledger and role calculations; no training-side authority.

use crate::adapters::adapter::{
    failed as failure, operation, operation_with_optional, parse, serialize, with_constraints,
    ComponentAdapter,
};
use crate::{Component, Operation, OperationResult, TypedValue};
use serde_json::Value;
use std::collections::BTreeMap;

/// Ledger and role families behind one adapter.
pub struct LedgerComponents;

impl ComponentAdapter for LedgerComponents {
    fn component(&self) -> Component {
        Component {
            id: "ledger".into(),
            version: "1".into(),
            operations: vec![
                operation("ledger", "plan_queries", &[("report", atlas_ledger::SCHEMA_SELF_REPORT, "self-report ledger"), ("candidates", atlas_ledger::SCHEMA_QUERY_CANDIDATES, "candidate measurements"), ("budget", atlas_assembly_contract::SCHEMA_VALUE_NUMBER, "explicit nonnegative budget")], ("plan", atlas_ledger::SCHEMA_QUERY_PLAN, "VoI/cost plan and unresolved decisions"), true, None),
                operation("ledger", "audit", &[("report", atlas_ledger::SCHEMA_SELF_REPORT, "self-report ledger"), ("role", atlas_ledger::SCHEMA_ROLE, "role artifact"), ("query", atlas_ledger::SCHEMA_QUERY_PLAN, "query plan"), ("program", atlas_ledger::SCHEMA_PROGRAM_LEDGER, "program ledger")], ("audit", atlas_ledger::SCHEMA_LEDGER_AUDIT, "evidence audit with skipped items"), true, None),
                operation("role", "compute", &[("input", atlas_role::SCHEMA_IMPACT_INPUT, "paired measured role impacts")], ("impacts", atlas_role::SCHEMA_IMPACT, "paired priority and BH q"), true, None),
                operation("ledger", "build_role", &[("request", atlas_ledger::SCHEMA_ROLE_BUILD_REQUEST, "角色卡输入（单份构建 / 多份聚合）+ 可选条件阈值与来源清单")], ("role", atlas_ledger::SCHEMA_ROLE, "三索引角色卡"), true, None),
                with_constraints(
                    operation_with_optional(
                        "ledger",
                        "build_report",
                        &[],
                        &[
                            ("role", atlas_ledger::SCHEMA_ROLE, "角色卡来源；给它就从中生成"),
                            ("extra", atlas_ledger::SCHEMA_SELF_REPORT, "既有账本；与 role 同给时合并，单独给时归一化"),
                            ("cross_model", atlas_assembly_contract::SCHEMA_VALUE_BOOL, "是否做跨模型降级"),
                        ],
                        ("report", atlas_ledger::SCHEMA_SELF_REPORT, "自告知账本"),
                        true,
                        None,
                    ),
                    &[("at_least_one", &["role", "extra"])],
                ),
                operation("ledger", "build_program", &[("ledger", atlas_ledger::SCHEMA_PROGRAM_LEDGER, "程序账本声明（reach_floor 等可为空）")], ("program", atlas_ledger::SCHEMA_PROGRAM_LEDGER, "程序账本"), true, None),
            ],
            non_authorities: vec!["training".into(), "automatic evidence promotion".into(), "turning absent reports into pass".into()],
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        invoke(operation, inputs)
    }
}

/// Invoke a ledger or role operation.
pub fn invoke(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
    let result: Result<Value, OperationResult> = match operation.id.as_str() {
        "ledger.plan_queries" => (|| {
            let report = parse::<atlas_ledger::SelfReportLedger>(operation, inputs, "report")?;
            let candidates = parse::<atlas_ledger::QueryCandidates>(operation, inputs, "candidates")?;
            let budget = parse::<f64>(operation, inputs, "budget")?;
            serialize(atlas_ledger::plan_queries(&report, &candidates, budget).map_err(|error| failure(operation, error.to_string()))?)
        })(),
        "ledger.audit" => (|| {
            let report = parse::<atlas_ledger::SelfReportLedger>(operation, inputs, "report")?;
            let role = parse::<atlas_ledger::RoleArtifact>(operation, inputs, "role")?;
            let query = parse::<atlas_ledger::QueryPlanArtifact>(operation, inputs, "query")?;
            let program = parse::<atlas_ledger::ProgramLedger>(operation, inputs, "program")?;
            serialize(atlas_ledger::audit(Some(&report), Some(&role), Some(&query), Some(&program)))
        })(),
        "ledger.build_role" => (|| {
            let request = parse::<atlas_ledger::RoleBuildRequest>(operation, inputs, "request")?;
            serialize(request.build().map_err(|error| failure(operation, error.to_string()))?)
        })(),
        "ledger.build_report" => (|| {
            let role = match inputs.get("role") {
                Some(_) => Some(parse::<atlas_ledger::RoleArtifact>(operation, inputs, "role")?),
                None => None,
            };
            let extra = match inputs.get("extra") {
                Some(_) => Some(parse::<atlas_ledger::SelfReportLedger>(operation, inputs, "extra")?),
                None => None,
            };
            atlas_ledger::validate_report_source(role.is_some(), extra.is_some())
                .map_err(|error| failure(operation, error.to_string()))?;
            let cross_model = match inputs.get("cross_model") {
                Some(_) => parse::<bool>(operation, inputs, "cross_model")?,
                None => false,
            };
            let mut ledger = match &role {
                Some(role) => atlas_ledger::report::from_role(role)
                    .map_err(|error| failure(operation, error.to_string()))?,
                None => extra.clone().expect("来源校验已保证非空"),
            };
            if role.is_some() {
                if let Some(extra) = &extra {
                    ledger
                        .merge(extra.clone())
                        .map_err(|error| failure(operation, error.to_string()))?;
                }
            } else {
                ledger
                    .normalize()
                    .map_err(|error| failure(operation, error.to_string()))?;
            }
            if cross_model {
                ledger
                    .apply_cross_model()
                    .map_err(|error| failure(operation, error.to_string()))?;
            }
            serialize(ledger)
        })(),
        "ledger.build_program" => (|| {
            let mut ledger = parse::<atlas_ledger::ProgramLedger>(operation, inputs, "ledger")?;
            if inputs.contains_key("reach_floor") {
                ledger.reach_floor = parse::<f64>(operation, inputs, "reach_floor")?;
            }
            serialize(atlas_ledger::program::build(ledger).map_err(|error| failure(operation, error.to_string()))?)
        })(),
        "role.compute" => (|| {
            let input = parse::<atlas_role::ImpactInput>(operation, inputs, "input")?;
            serialize(atlas_role::compute(&input).map_err(|error| failure(operation, error.to_string()))?)
        })(),
        _ => return failure(operation, "unknown ledger operation"),
    };
    match result {
        Ok(value) => crate::adapters::adapter::ready(operation, value, inputs),
        Err(result) => result,
    }
}