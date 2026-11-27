//! `normalize` 组件（设计 §4）：IR 定义 → 规范形与内容摘要。
//!
//! 这是 §2.3「估计器身份 = 定义的内容摘要，名字只作展示」的**生产者**：可比性判定
//! （`atlas_core::definition::estimator_admission`）要求两侧都有摘要，而摘要是公式
//! AST 的规范化哈希——只有看得见公式库的这一层能算出来。本适配层只做路由：
//! 解析请求、调用 `atlas-formula` 的规范化、把结果按端口契约序列化。
//!
//! 确定性、只读、不执行模型、不读权重：同一份输入在任何进程里得到同一份摘要，
//! 这是它能在比较层当判据的前提。

use crate::adapters::adapter::{failure, operation, parse, ready, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_core::normalized::{
    NormalizeRequest, SCHEMA_NORMALIZED_DEFINITION, SCHEMA_NORMALIZE_REQUEST,
};
use atlas_formula::normalize::normalize;
use serde_json::json;
use std::collections::BTreeMap;

/// Definition canonicalization component.
pub struct NormalizeComponents;

impl ComponentAdapter for NormalizeComponents {
    fn component(&self) -> Component {
        Component {
            id: "normalize".into(),
            version: "1".into(),
            operations: vec![operation(
                "normalize",
                "definition",
                &[
                    (
                        "request",
                        SCHEMA_NORMALIZE_REQUEST,
                        "待规范化的 IR 定义文本、要选出的定义名、是否连同分发公式库一起算",
                    ),
                ],
                (
                    "digests",
                    SCHEMA_NORMALIZED_DEFINITION,
                    "每条定义的规范形文本与 sha256 内容摘要；引用另一条定义时写成被引者的摘要",
                ),
                true,
                None,
            )],
            non_authorities: vec![
                "model execution".into(),
                "deciding comparability (that reads digests, it does not compute them)".into(),
                "guessing an identity for a definition it cannot parse".into(),
                "normalizing a value or measurement (only definitions have identities here)".into(),
            ],
        }
    }

    fn invoke(
        &self,
        operation: &Operation,
        inputs: &BTreeMap<String, TypedValue>,
    ) -> OperationResult {
        match operation.id.as_str() {
            "normalize.definition" => {
                let request = match parse::<NormalizeRequest>(operation, inputs, "request") {
                    Ok(request) => request,
                    Err(result) => return result,
                };
                match normalize(&request) {
                    Ok(document) => ready(operation, json!(document), inputs),
                    Err(problem) => failure(
                        operation,
                        ResultStatus::Error,
                        "normalize_input_invalid",
                        "request",
                        problem.to_string(),
                        "give complete definitions: every referenced name must be defined in the \
                         shipped library or in this request; missing definitions are reported, \
                         never folded into a default",
                    ),
                }
            }
            _ => failure(
                operation,
                ResultStatus::Error,
                "unknown_operation",
                &operation.id,
                "operation is not implemented by this component",
                "use the current catalog",
            ),
        }
    }
}
