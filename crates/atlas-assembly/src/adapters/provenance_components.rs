//! 身份与见证解析（`atlas-provenance`）接入唯一入口：引用 → 身份 / 强度 / 见证 / 歧义。
//!
//! - `provenance.resolve`：按 subject 对逐条出身份与判定；适用维度（corpus /
//!   condition / 任意声明维度）缺任一侧时整体 `undetermined`，逐 subject 判定仍保留。
//! - `provenance.witness`：对调用方给的内容或已声明摘要出一条可复算见证。
//!   内核拒绝出见证时（没有来源、算法表里没有可实现的摘要长度、多来源摘要冲突）
//!   如实返回 `undetermined` 并保留内核原话，**不产出一条空身份顶替**。
//! - `provenance.compare`：两侧已解析身份的直接比较，含分片级逐条判定。
//!
//! 判定纪律留在内核里，本文件不重复实现：同名不证明同一、短摘要不升级为完整权重
//! 身份、缺见证只 `unknown`、冲突见证全部保留。摘要算法的完整长度是输入数据
//! （`digest_algorithms`），源码里没有算法名字表，也没有任何模型名/家族名。

use crate::adapters::adapter::{failure, operation, parse, ready, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_provenance::{
    compare, resolve, witness, CompareRequest, ResolveRequest, WitnessRequest, SCHEMA_COMPARE_REQUEST,
    SCHEMA_COMPARISON, SCHEMA_REQUEST, SCHEMA_RESOLUTION, SCHEMA_WITNESS, SCHEMA_WITNESS_REQUEST,
};
use serde_json::json;
use std::collections::BTreeMap;

/// 身份、见证与跨产物比较组件。
pub struct ProvenanceComponents;

impl ComponentAdapter for ProvenanceComponents {
    fn component(&self) -> Component {
        Component {
            id: "provenance".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "provenance",
                    "resolve",
                    &[(
                        "request",
                        SCHEMA_REQUEST,
                        "subject 对、产物文档与取值路径、摘要算法表、既有见证、适用维度（全部输入声明）",
                    )],
                    (
                        "resolution",
                        SCHEMA_RESOLUTION,
                        "逐 subject 身份 + 判定（same/different/unknown/incomparable）；缺维度时整体 undetermined",
                    ),
                    true,
                    None,
                ),
                operation(
                    "provenance",
                    "witness",
                    &[(
                        "request",
                        SCHEMA_WITNESS_REQUEST,
                        "要出见证的 subject、摘要算法表与见证来源（内容或已声明摘要）",
                    )],
                    (
                        "witness",
                        SCHEMA_WITNESS,
                        "一条可复算见证及其强度分级；内核拒绝时保留原因，不出空身份",
                    ),
                    true,
                    None,
                ),
                operation(
                    "provenance",
                    "compare",
                    &[(
                        "request",
                        SCHEMA_COMPARE_REQUEST,
                        "两侧已解析的 atlas.identity/1、摘要算法表与相关见证",
                    )],
                    (
                        "comparison",
                        SCHEMA_COMPARISON,
                        "整体与分片级判定、依据与缺什么才能升级；冲突见证全部留下",
                    ),
                    true,
                    None,
                ),
            ],
            non_authorities: vec![
                "model execution".into(),
                "deciding which artifact is better".into(),
                "treating a matching name as matching identity".into(),
                "upgrading a short digest to full weight identity".into(),
                "borrowing a similar-looking past record when a witness is missing".into(),
                "choosing the more credible one among conflicting witnesses".into(),
            ],
        }
    }

    fn invoke(
        &self,
        operation: &Operation,
        inputs: &BTreeMap<String, TypedValue>,
    ) -> OperationResult {
        let result = match operation.id.as_str() {
            "provenance.resolve" => parse::<ResolveRequest>(operation, inputs, "request")
                .map(|request| json!(resolve(&request))),
            "provenance.compare" => parse::<CompareRequest>(operation, inputs, "request")
                .map(|request| json!(compare(&request))),
            "provenance.witness" => (|| {
                let request = parse::<WitnessRequest>(operation, inputs, "request")?;
                match witness(&request) {
                    Ok(record) => Ok(json!(record)),
                    Err(reason) => Err(failure(
                        operation,
                        ResultStatus::Undetermined,
                        "no_witness",
                        "request.sources",
                        reason,
                        "补上可核对的见证来源（内容或已声明摘要），或在 digest_algorithms 里声明本组件已实现的摘要长度",
                    )),
                }
            })(),
            other => Err(failure(
                operation,
                ResultStatus::Error,
                "unknown_operation",
                other,
                format!("`{other}` 不在 provenance 组件的操作表"),
                "使用 catalog 声明的 operation id",
            )),
        };
        match result {
            Ok(value) => ready(operation, value, inputs),
            Err(failure) => failure,
        }
    }
}
