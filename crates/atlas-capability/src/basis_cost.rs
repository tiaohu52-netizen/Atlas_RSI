//! 记录原始测量在各成本指标上的声明值。
//!
//! 测量基（[`MeasurementBasis`]）回答「最少测哪些 L1 tap 能覆盖目标」；本模块在其上
//! 标注**调用方声明的成本数据**（tap → 成本维，如显存 / 前向时间 / worker 兼容 /
//! evidence ceiling——维名与取值全是声明数据，核不硬编码维名、不聚合成标量、不替调用方
//! 排序）。成本面只登记**选中 tap** 的声明成本：缺声明的 tap 点名进 [`BasisCostFace::missing_taps`]
//! （R3「成本面缺失」缺口依据），不补 0、不猜。
//!
//! 产物内嵌测量基与声明成本，使规则 [`basis_cost_violations`] 能独立复算
//! `cost_face` / `missing_taps` / `complete`，手改任一结论即违例。本模块**不改测量基的
//! 选择算法**（仍按基数最小化），只叠加成本声明维；也不修改 `measurement_basis/1` 契约
//! （新 id，不给同 id 第二份形状）。

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::basis::{MeasurementBasis, SCHEMA_MEASUREMENT_BASIS};

/// schema id。
pub const SCHEMA_BASIS_COST_FACE: &str = "atlas.basis_cost_face/1";
/// 成本面请求 schema id（装配端口契约；请求体即 [`BasisCostRequest`]）。
pub const SCHEMA_BASIS_COST_REQUEST: &str = "atlas.basis_cost_request/1";

/// 成本面错误。
#[derive(Debug, Clone, PartialEq)]
pub enum BasisCostError {
    /// 输入非法。
    Invalid(String),
}

impl BasisCostError {
    /// 人话原因。
    pub fn reason(&self) -> &str {
        match self {
            Self::Invalid(message) => message,
        }
    }
}

/// 成本面请求：已求解的测量基 + 调用方声明的逐 tap 成本。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BasisCostRequest {
    /// 格式版本。
    pub schema: String,
    /// 已求解的测量基（提供选中 tap 集 `required_l1`）。
    pub basis: MeasurementBasis,
    /// 调用方声明的成本：tap schema → 成本维（开放映射，维名/取值由调用方声明）。
    #[serde(default)]
    pub costs: BTreeMap<String, Value>,
    /// 出处。
    pub provenance: String,
}

/// `atlas.basis_cost_face/1` 根对象：测量基的成本声明面（嵌入输入供独立复算）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BasisCostFace {
    /// 格式版本。
    pub schema: String,
    /// 内嵌测量基（复算依据）。
    pub basis: MeasurementBasis,
    /// 内嵌调用方声明成本（复算依据）。
    pub costs: BTreeMap<String, Value>,
    /// 选中 tap 的声明成本（必须等于复算：只含 `required_l1` 中有声明者）。
    pub cost_face: BTreeMap<String, Value>,
    /// 缺声明成本的选中 tap（排序去重；R3「成本面缺失」依据，必须等于复算）。
    pub missing_taps: Vec<String>,
    /// 成本面是否完整（每个选中 tap 都有声明成本；必须等于复算）。
    pub complete: bool,
    /// 出处。
    pub provenance: String,
}

/// 输入违例（生产者与规则共用，单一实现）：测量基 schema + 出处 + 成本 tap 名非空。
fn cost_face_input_violations(
    basis: &MeasurementBasis,
    costs: &BTreeMap<String, Value>,
    provenance: &str,
) -> Vec<String> {
    let mut out = Vec::new();
    if basis.schema != SCHEMA_MEASUREMENT_BASIS {
        out.push(format!(
            "basis schema 必须是 `{SCHEMA_MEASUREMENT_BASIS}`，得到 `{}`",
            basis.schema
        ));
    }
    if provenance.trim().is_empty() {
        out.push("provenance 不能为空".into());
    }
    for tap in costs.keys() {
        if tap.trim().is_empty() {
            out.push("costs 的 tap 名不能为空".into());
        }
    }
    out
}

/// 成本面纯计算：选中 tap 的声明成本 + 缺声明 tap（数据驱动，不补 0、不聚合标量）。
fn compute_cost_face(
    basis: &MeasurementBasis,
    costs: &BTreeMap<String, Value>,
) -> (BTreeMap<String, Value>, Vec<String>, bool) {
    let mut cost_face = BTreeMap::new();
    let mut missing = Vec::new();
    for tap in &basis.required_l1 {
        match costs.get(tap) {
            Some(cost) => {
                cost_face.insert(tap.clone(), cost.clone());
            }
            None => missing.push(tap.clone()),
        }
    }
    missing.sort();
    missing.dedup();
    let complete = missing.is_empty();
    (cost_face, missing, complete)
}

/// 成本面纯生产者：测量基 + 声明成本 → 成本面（可独立复算）。
pub fn basis_cost(req: BasisCostRequest) -> Result<BasisCostFace, BasisCostError> {
    let violations = cost_face_input_violations(&req.basis, &req.costs, &req.provenance);
    if !violations.is_empty() {
        return Err(BasisCostError::Invalid(violations.join("; ")));
    }
    let (cost_face, missing_taps, complete) = compute_cost_face(&req.basis, &req.costs);
    let report = BasisCostFace {
        schema: SCHEMA_BASIS_COST_FACE.into(),
        basis: req.basis,
        costs: req.costs,
        cost_face,
        missing_taps,
        complete,
        provenance: req.provenance,
    };
    let violations = basis_cost_violations(&report);
    if violations.is_empty() {
        Ok(report)
    } else {
        Err(BasisCostError::Invalid(violations.join("; ")))
    }
}

/// 成本面违例核（规则 `capability.basis_cost_face_sound`）：成本面 / 缺声明 / 完整性必须复算。
pub fn basis_cost_violations(r: &BasisCostFace) -> Vec<String> {
    let mut out = Vec::new();
    if r.schema != SCHEMA_BASIS_COST_FACE {
        out.push(format!(
            "schema 必须是 `{SCHEMA_BASIS_COST_FACE}`，得到 `{}`",
            r.schema
        ));
    }
    out.extend(cost_face_input_violations(&r.basis, &r.costs, &r.provenance));
    let (cost_face, missing_taps, complete) = compute_cost_face(&r.basis, &r.costs);
    if r.cost_face != cost_face {
        out.push("cost_face 与选中 tap 的声明成本复算不一致（只登记选中且有声明者）".into());
    }
    if r.missing_taps != missing_taps {
        out.push(format!(
            "missing_taps {:?} 与缺声明成本复算 {:?} 不一致",
            r.missing_taps, missing_taps
        ));
    }
    if r.complete != complete {
        out.push(format!("complete={} 与成本面完整性复算 {complete} 不一致", r.complete));
    }
    out
}

#[cfg(test)]
mod tests;
