//! 根据已声明的质量指标比较规律。
//!
//! 指标来自支持记录、反例或可用的迁移偏差。范围宽度由调用方提供。
//! 比较结果保留 Pareto 前沿、反链、宽度、分层和逐对支配关系。

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use atlas_order::{
    evaluate_order, CandidateDecl, OrderError, OrderRequest, ReadingDecl, SCHEMA_ORDER_REQUEST,
    VIEW_ANTICHAIN, VIEW_DOMINANCE, VIEW_FRONTIER, VIEW_STRUCTURE,
};

use crate::contract::{law_violations, provenance_violations, Law, Provenance};
use crate::ops::PropositionError;

/// 质量轴：支持证据数（方向由调用方声明，语义上越多越优）。
pub const AXIS_SUPPORT_COUNT: &str = "support_count";
/// 质量轴：证伪反例数（语义上越少越优）。
pub const AXIS_COUNTEREXAMPLE_COUNT: &str = "counterexample_count";
/// 质量轴：锚点迁移偏差（语义上越少越优；无迁移则缺席）。
pub const AXIS_TRANSFER_DEVIATION: &str = "transfer_deviation";
/// 质量轴：适用域宽度（读数由调用方声明，不派生；语义上越宽越优）。
pub const AXIS_DOMAIN_WIDTH: &str = "domain_width";

/// schema id。
pub const SCHEMA_LAW_QUALITY_ORDER: &str = "atlas.law_quality_order/1";

/// 规律质量序请求 schema id（装配端口契约；请求体即 [`OrderLawsRequest`]）。
pub const SCHEMA_ORDER_LAWS_REQUEST: &str = "atlas.order_laws_request/1";

/// 轴声明与序报告再导出（供调用方构造请求 / 读取报告）。
pub use atlas_order::{AxisDecl, OrderReport};

/// `atlas.law_quality_order/1` 根对象：规律台账的多轴偏序结构（嵌入全部输入供独立复算）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LawQualityOrder {
    /// 格式版本。
    pub schema: String,
    /// 规律台账（候选集）。
    pub laws: Vec<Law>,
    /// 质量轴声明（方向 / 量子 / 单位由调用方给出）。
    pub axes: Vec<AxisDecl>,
    /// 声明的适用域宽度读数（规律 id → 宽度；不派生）。
    pub domain_widths: BTreeMap<String, f64>,
    /// 序视图（frontier / antichain / dominance / structure）。
    pub view: String,
    /// 切片枚举预算。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_slices: Option<u32>,
    /// 传递性检查预算。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub check_budget: Option<u32>,
    /// 序报告（必须等于从内嵌输入复算的结果）。
    pub report: OrderReport,
    /// 出处。
    pub provenance: Provenance,
}

/// 规律质量序请求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OrderLawsRequest {
    /// 规律台账。
    pub laws: Vec<Law>,
    /// 质量轴声明（非空、id 唯一、方向 max/min、量子有限 >0）。
    pub axes: Vec<AxisDecl>,
    /// 声明的适用域宽度读数（可选；缺省 ⇒ 该轴缺席）。
    #[serde(default)]
    pub domain_widths: BTreeMap<String, f64>,
    /// 序视图。
    pub view: String,
    /// 切片枚举预算（可选）。
    #[serde(default)]
    pub max_slices: Option<u32>,
    /// 传递性检查预算（可选）。
    #[serde(default)]
    pub check_budget: Option<u32>,
    /// 出处。
    pub provenance: Provenance,
}

/// 把排序组件的三态错误映射到命题组件错误（保留 needs_backend 区分）。
fn map_order_error(error: OrderError) -> PropositionError {
    match error {
        OrderError::Missing(m) => PropositionError::Missing(m),
        OrderError::Undetermined(u) => PropositionError::Undetermined(u),
        OrderError::NeedsBackend(b) => PropositionError::NeedsBackend(b),
    }
}

/// 按轴 id 从规律派生读数；域宽度取声明值，未识别的轴不派生（缺席 = scope 边界）。
fn reading_for(law: &Law, axis_id: &str, domain_widths: &BTreeMap<String, f64>) -> Option<f64> {
    match axis_id {
        AXIS_SUPPORT_COUNT => Some(law.support.len() as f64),
        AXIS_COUNTEREXAMPLE_COUNT => Some(law.counterexamples.len() as f64),
        AXIS_TRANSFER_DEVIATION => law.transfer.as_ref().map(|t| t.deviation),
        AXIS_DOMAIN_WIDTH => domain_widths.get(&law.id).copied(),
        _ => None,
    }
}

/// 由台账 + 轴 + 声明宽度构造序请求（生产者与规则共用，单一实现）。
fn build_order_request(
    laws: &[Law],
    axes: &[AxisDecl],
    domain_widths: &BTreeMap<String, f64>,
    max_slices: Option<u32>,
    check_budget: Option<u32>,
) -> OrderRequest {
    let candidates = laws
        .iter()
        .map(|law| {
            let readings = axes
                .iter()
                .filter_map(|axis| {
                    reading_for(law, &axis.id, domain_widths).map(|value| ReadingDecl {
                        axis: axis.id.clone(),
                        value,
                        caliber: None,
                    })
                })
                .collect();
            CandidateDecl { id: law.id.clone(), readings }
        })
        .collect();
    OrderRequest {
        schema: Some(SCHEMA_ORDER_REQUEST.into()),
        id: None,
        axes: axes.to_vec(),
        candidates,
        max_slices,
        check_budget,
        reference: None,
    }
}

/// 规律质量序纯生产者：台账 → 多轴偏序结构（无总分、无排名）。
pub fn order_laws(req: OrderLawsRequest) -> Result<LawQualityOrder, PropositionError> {
    let mut violations = Vec::new();
    for law in &req.laws {
        violations.extend(law_violations(law));
    }
    violations.extend(provenance_violations("provenance", &req.provenance));
    for (id, width) in &req.domain_widths {
        if !width.is_finite() {
            violations.push(format!("domain_widths[{id}] 必须是有限数"));
        }
    }
    if !violations.is_empty() {
        return Err(PropositionError::Invalid(violations.join("; ")));
    }
    let request = build_order_request(&req.laws, &req.axes, &req.domain_widths, req.max_slices, req.check_budget);
    let report = evaluate_order(&request, &req.view).map_err(map_order_error)?;
    let quality = LawQualityOrder {
        schema: SCHEMA_LAW_QUALITY_ORDER.into(),
        laws: req.laws,
        axes: req.axes,
        domain_widths: req.domain_widths,
        view: req.view,
        max_slices: req.max_slices,
        check_budget: req.check_budget,
        report,
        provenance: req.provenance,
    };
    let violations = law_quality_order_violations(&quality);
    if violations.is_empty() {
        Ok(quality)
    } else {
        Err(PropositionError::Invalid(violations.join("; ")))
    }
}

/// 质量序违例核（规则 `proposition.law_quality_order_sound`）：序报告必须由内嵌输入复算。
pub fn law_quality_order_violations(q: &LawQualityOrder) -> Vec<String> {
    let mut out = Vec::new();
    if q.schema != SCHEMA_LAW_QUALITY_ORDER {
        out.push(format!("schema 必须是 `{SCHEMA_LAW_QUALITY_ORDER}`，得到 `{}`", q.schema));
    }
    for (i, law) in q.laws.iter().enumerate() {
        for v in law_violations(law) {
            out.push(format!("laws[{i}]: {v}"));
        }
    }
    out.extend(provenance_violations("provenance", &q.provenance));
    for (id, width) in &q.domain_widths {
        if !width.is_finite() {
            out.push(format!("domain_widths[{id}] 必须是有限数"));
        }
    }
    if !matches!(q.view.as_str(), VIEW_FRONTIER | VIEW_ANTICHAIN | VIEW_DOMINANCE | VIEW_STRUCTURE) {
        out.push(format!(
            "view `{}` 未登记（frontier / antichain / dominance / structure）",
            q.view
        ));
    }
    let request = build_order_request(&q.laws, &q.axes, &q.domain_widths, q.max_slices, q.check_budget);
    match evaluate_order(&request, &q.view) {
        Err(error) => out.push(format!("无法由内嵌输入复算序报告：{}", error.reason())),
        Ok(recomputed) => {
            if q.report != recomputed {
                out.push("序报告与从内嵌台账+轴+宽度复算的结果不一致（前沿/反链/支配必须由序器官重算，无总分无排名）".into());
            }
        }
    }
    out
}

#[cfg(test)]
mod tests;