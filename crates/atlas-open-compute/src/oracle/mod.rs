//! Exact sparse-polynomial oracle for finite multilinear specimens.
//!
//! 本模块是「有限多线性样本」上的**精确稀疏多项式 oracle**：把声明的算子表达式编译成
//! 多项式、按声明的步骤序列迭代传播，再报告支撑集（最小语言）与见证。
//!
//! 按职责拆成下列子模块（**公开路径 `atlas_open_compute::oracle::evaluate` 一字不变**）：
//!
//! - [`limits`]：运算预算（点数 / 项数 / 位数 / 步数）与限幅检查；
//! - [`error`]：错误类型（无效输入 vs 预算超限）与预算错误构造；
//! - [`surface`]：样本面（轴、读出宽度、逐项系数）的解析与描述；
//! - [`coefficient`]：系数解析（JSON 数值或有理数文本）；
//! - [`polynomial`]：多项式代数（单项式 / 加乘 / 表达式 / 实例化）；
//! - [`protocol`]：协议层（步骤序列、目标、计划、求值表、错误报告）；
//! - [`study`]：研究主体（算子编译、迭代、支撑集与见证）。
//!
//! 拆分只搬代码：算法、常量、错误信息与既有断言一律未改。

use serde_json::Value;

use crate::contract::{ComputeRequest, ComputeResult, ComputeStatus};

const SCHEMA: &str = "atlas-specimen-oracle-study-v1";
const SPECIMEN_FORMAT: &str = "atlas-multilinear-specimen-v1";

mod coefficient;
mod error;
mod limits;
mod polynomial;
mod protocol;
mod study;
mod surface;

use protocol::failure_result;
use study::study;

/// Evaluate the exact minimal-measurement-language oracle.
pub fn evaluate(request: &ComputeRequest) -> ComputeResult {
    match study(request) {
        Ok(value) => {
            let mut provenance = request.provenance.clone();
            provenance.insert("backend".to_string(), Value::String("rust".to_string()));
            provenance.insert(
                "kernel".to_string(),
                Value::String("exact-sparse-polynomial".to_string()),
            );
            provenance.insert(
                "proof".to_string(),
                Value::Array(vec![
                    Value::String("Atlas.Specimen.evalCoeff_mobius".to_string()),
                    Value::String(
                        "Atlas.Specimen.Polynomial.decisive_iff_support_subset".to_string(),
                    ),
                    Value::String(
                        "Atlas.Specimen.Polynomial.exists_bool_counterexample".to_string(),
                    ),
                ]),
            );
            ComputeResult {
                request_id: request.id.clone(),
                provider_id: "atlas.structural.oracle".to_string(),
                capability: request.capability.clone(),
                status: ComputeStatus::Ready,
                value: Some(value),
                evidence_level: "P0".to_string(),
                provenance,
                issues: Vec::new(),
            }
        }
        Err(error) => failure_result(request, error),
    }
}
