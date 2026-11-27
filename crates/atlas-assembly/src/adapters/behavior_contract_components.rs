//! 黑盒行为契约（`atlas-behavior-contract`）接入唯一入口：契约 → 投影 / 见证。
//!
//! 两个操作都是纯判定，不执行模型：
//! - `behavior.project`：把契约的访问面 + 目标量投影成 `atlas.capability_request/1`
//!   片段（status 在边界把 `available` 归一化为 `ready`），喂给既有
//!   `capability.negotiate`；本地四态结论只演示数据流，**真实 verdict 属 negotiate**。
//! - `behavior.witness`：对声明的断言应用四态诚实协议，产 `atlas.io_witness/1`。
//!   本组件不执行模型：残差 / 谓词值由 adapter/backend 用公式语言求值后喂入；
//!   未声明 adapter/backend ⇒ `needs_backend`（带离线 shape/unit 检查）。
//!
//! 本文件不含模型格式名、家族名或访问面名单：面、层级、dtype、unit 全部来自输入声明。
//!
//! 非权威：不执行模型、不评估公式语言、不替代 `capability.negotiate`；
//! `supported_on_probes` 只表示有限探针的 bounded evidence，**永不**表示 `proved`。

use crate::adapters::adapter::{failure, operation, parse, ready, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_behavior_contract::{
    project, witness_contract, BehaviorContract, WitnessRequest, SCHEMA_BEHAVIOR_CONTRACT,
    SCHEMA_BEHAVIOR_PROJECTION, SCHEMA_WITNESS_REPORT, SCHEMA_WITNESS_REQUEST,
};
use serde_json::json;
use std::collections::BTreeMap;

/// 黑盒行为契约组件。
pub struct BehaviorContractComponents;

impl ComponentAdapter for BehaviorContractComponents {
    fn component(&self) -> Component {
        Component {
            id: "behavior".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "behavior",
                    "project",
                    &[(
                        "contract",
                        SCHEMA_BEHAVIOR_CONTRACT,
                        "黑盒行为契约：访问面 + 端口 + 状态操作 + 断言 + 目标量（全开放词表）",
                    )],
                    (
                        "projection",
                        SCHEMA_BEHAVIOR_PROJECTION,
                        "逐量四态结论 + atlas.capability_request/1 片段（status 已归一化）",
                    ),
                    true,
                    None,
                ),
                operation(
                    "behavior",
                    "witness",
                    &[(
                        "request",
                        SCHEMA_WITNESS_REQUEST,
                        "契约 + 预计算的逐探针残差/谓词值 + adapter 可用性声明；不执行模型",
                    )],
                    (
                        "report",
                        SCHEMA_WITNESS_REPORT,
                        "逐断言 atlas.io_witness/1：supported_on_probes / refuted / undetermined / needs_backend",
                    ),
                    true,
                    None,
                ),
            ],
            non_authorities: vec![
                "model execution".into(),
                "loading tensor payloads".into(),
                "evaluating the formula language (transform/relation/predicate/tolerance)".into(),
                "replacing capability.negotiate; behavior.project only feeds it".into(),
                "declaring a forall claim proved by finite probes".into(),
                "assuming an undeclared or unavailable access surface".into(),
                "defaulting a missing tolerance to 0".into(),
            ],
        }
    }

    fn invoke(
        &self,
        operation: &Operation,
        inputs: &BTreeMap<String, TypedValue>,
    ) -> OperationResult {
        let result = match operation.id.as_str() {
            "behavior.project" => parse::<BehaviorContract>(operation, inputs, "contract")
                .map(|contract| json!(project(&contract))),
            "behavior.witness" => parse::<WitnessRequest>(operation, inputs, "request")
                .map(|request| json!(witness_contract(&request))),
            other => Err(failure(
                operation,
                ResultStatus::Error,
                "unknown_operation",
                other,
                format!("`{other}` 不在 behavior 组件的操作表"),
                "使用 catalog 声明的 operation id（behavior.project / behavior.witness）",
            )),
        };
        match result {
            Ok(value) => ready(operation, value, inputs),
            Err(failure) => failure,
        }
    }
}
