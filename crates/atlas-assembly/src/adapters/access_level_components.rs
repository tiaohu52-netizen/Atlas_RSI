//! 访问层级 / 能力类型演算（`atlas-access-level`）接入唯一入口。
//!
//! 操作 `access_level.answerable` 是纯类型演算，不执行模型：
//! - 层级 → 可答性：每个层级声明它可产的 schema kind；层级可用 ⇒ 那些 schema 可产，
//!   否则全部阻塞并点名。
//! - 层级 → capability 面名：每个层级声明它的面名，演算产物带一条
//!   `atlas.capability_request/1` 片段（status 已归一化），喂给既有 `capability.negotiate`。
//!
//! 层级开放（G1）：层级名是 `String`，不是闭合枚举；层级强度由调用方声明的 `implies`
//! 数据给出，本组件不预设任何拓扑。
//!
//! 本文件不含模型格式名、家族名或层级名单：层级、面、schema 全部来自输入声明。
//!
//! 非权威：不执行模型、不加载 payload、不替代 `capability.negotiate`；
//! 未声明 / 不可用层级 ⇒ `undetermined`，不默认可用。

use crate::adapters::adapter::{failure, operation, parse, ready, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_access_level::{
    evaluate_access_levels, AccessLevelRequest, SCHEMA_ACCESS_LEVEL, SCHEMA_ACCESS_LEVEL_REPORT,
};
use serde_json::json;
use std::collections::BTreeMap;

/// 访问层级类型演算组件。
pub struct AccessLevelComponents;

impl ComponentAdapter for AccessLevelComponents {
    fn component(&self) -> Component {
        Component {
            id: "access_level".into(),
            version: "1".into(),
            operations: vec![operation(
                "access_level",
                "answerable",
                &[(
                    "request",
                    SCHEMA_ACCESS_LEVEL,
                    "声明的访问层级（开放名）+ 面名 + 可产 schema + implies + 目标量",
                )],
                (
                    "report",
                    SCHEMA_ACCESS_LEVEL_REPORT,
                    "逐层级可答性 + 逐目标量结论 + atlas.capability_request/1 片段",
                ),
                true,
                None,
            )],
            non_authorities: vec![
                "model execution".into(),
                "loading tensor payloads".into(),
                "inventing access levels, surfaces or producible schemas the caller did not declare".into(),
                "closing the level vocabulary into a hardcoded enum".into(),
                "replacing capability.negotiate; this operation only feeds it".into(),
            ],
        }
    }

    fn invoke(
        &self,
        operation: &Operation,
        inputs: &BTreeMap<String, TypedValue>,
    ) -> OperationResult {
        let result = match operation.id.as_str() {
            "access_level.answerable" => parse::<AccessLevelRequest>(operation, inputs, "request")
                .map(|request| json!(evaluate_access_levels(&request))),
            other => Err(failure(
                operation,
                ResultStatus::Error,
                "unknown_operation",
                other,
                format!("`{other}` 不在 access_level 组件的操作表"),
                "使用 catalog 声明的 operation id（access_level.answerable）",
            )),
        };
        match result {
            Ok(value) => ready(operation, value, inputs),
            Err(failure) => failure,
        }
    }
}
