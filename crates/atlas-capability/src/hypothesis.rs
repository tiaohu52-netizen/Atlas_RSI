//! 根据提出的结构和已有测量，描述一个可检验的解释。
//!
//! 结果记录现象、对照、预测、所需的原始读数和可反驳条件。结构还未稳定时记为
//! `premature`，缺测量时为 `proposed`，所需测量齐全后为 `testable`。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// schema id。
pub const SCHEMA_SEMANTIC_HYPOTHESIS: &str = "atlas.semantic_hypothesis/1";

/// 语义假设请求 schema id（装配端口契约；请求体即 [`HypothesizeRequest`]）。
pub const SCHEMA_HYPOTHESIZE_REQUEST: &str = "atlas.hypothesize_request/1";

/// 结构未稳定：不开语义提案。
pub const HYPOTHESIS_PREMATURE: &str = "premature";
/// 结构稳定、待补 L1：语义提案。
pub const HYPOTHESIS_PROPOSED: &str = "proposed";
/// 结构稳定、L1 齐：可按可证伪条件检验。
pub const HYPOTHESIS_TESTABLE: &str = "testable";
/// 状态白名单。
pub const HYPOTHESIS_STATUSES: [&str; 3] =
    [HYPOTHESIS_PREMATURE, HYPOTHESIS_PROPOSED, HYPOTHESIS_TESTABLE];

/// 语义假设永远是提案，不是已确认发现。
pub const HYPOTHESIS_AUTHORITY: &str = "proposal";

/// `atlas.semantic_hypothesis/1` 根对象。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SemanticHypothesis {
    /// 格式版本。
    pub schema: String,
    /// 假设 id。
    pub id: String,
    /// 现象（被解释的观测）。
    pub phenomenon: String,
    /// 对照（控制条件）。
    pub control: String,
    /// 反事实预测（干预下会怎样）。
    pub counterfactual_prediction: String,
    /// 待补 L1 原始测量（非空 ⇒ 尚未可判）。
    #[serde(default)]
    pub pending_l1: Vec<String>,
    /// 可证伪条件（如何反驳）。
    pub falsifiable_condition: String,
    /// 替代解释（竞争假设）。
    #[serde(default)]
    pub alternative_explanations: Vec<String>,
    /// 结构提案指针（语义假设必须基于结构提案）。
    pub structure_ref: String,
    /// 结构提案是否稳定。
    pub structural_basis_stable: bool,
    /// 状态（[`HYPOTHESIS_STATUSES`] 之一，由结构稳定性 + 待补 L1 重算）。
    pub status: String,
    /// 权威：永远是 `proposal`（不得冒充新发现）。
    pub authority: String,
    /// 出处（session / 组件调用）。
    pub provenance: String,
}

/// 语义假设请求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct HypothesizeRequest {
    /// 假设 id。
    pub id: String,
    /// 现象。
    pub phenomenon: String,
    /// 对照。
    pub control: String,
    /// 反事实预测。
    pub counterfactual_prediction: String,
    /// 待补 L1。
    #[serde(default)]
    pub pending_l1: Vec<String>,
    /// 可证伪条件。
    pub falsifiable_condition: String,
    /// 替代解释。
    #[serde(default)]
    pub alternative_explanations: Vec<String>,
    /// 结构提案指针。
    pub structure_ref: String,
    /// 结构提案是否稳定。
    pub structural_basis_stable: bool,
    /// 出处。
    pub provenance: String,
}

/// 语义假设错误。
#[derive(Debug, Clone, PartialEq)]
pub enum HypothesisError {
    /// 输入非法。
    Invalid(String),
}

impl HypothesisError {
    /// 人话原因。
    pub fn reason(&self) -> &str {
        match self {
            HypothesisError::Invalid(m) => m,
        }
    }
}

/// 由结构稳定性 + 待补 L1 重算状态：未稳定 ⇒ premature，稳定有待补 ⇒ proposed，稳定 L1 齐 ⇒ testable。
pub fn recompute_status(structural_basis_stable: bool, pending_l1: &[String]) -> &'static str {
    if !structural_basis_stable {
        return HYPOTHESIS_PREMATURE;
    }
    if pending_l1.iter().any(|item| !item.trim().is_empty()) {
        HYPOTHESIS_PROPOSED
    } else {
        HYPOTHESIS_TESTABLE
    }
}

/// 语义假设纯生产者：校验 + 重算状态，权威永远 proposal。
pub fn hypothesize(req: HypothesizeRequest) -> Result<SemanticHypothesis, HypothesisError> {
    let hypothesis = SemanticHypothesis {
        schema: SCHEMA_SEMANTIC_HYPOTHESIS.into(),
        id: req.id,
        phenomenon: req.phenomenon,
        control: req.control,
        counterfactual_prediction: req.counterfactual_prediction,
        status: recompute_status(req.structural_basis_stable, &req.pending_l1).into(),
        pending_l1: req.pending_l1,
        falsifiable_condition: req.falsifiable_condition,
        alternative_explanations: req.alternative_explanations,
        structure_ref: req.structure_ref,
        structural_basis_stable: req.structural_basis_stable,
        authority: HYPOTHESIS_AUTHORITY.into(),
        provenance: req.provenance,
    };
    let violations = semantic_hypothesis_violations(&hypothesis);
    if violations.is_empty() {
        Ok(hypothesis)
    } else {
        Err(HypothesisError::Invalid(violations.join("; ")))
    }
}

/// 语义假设违例核（规则 `capability.semantic_hypothesis_sound`）：状态必须重算一致，不得冒充发现。
pub fn semantic_hypothesis_violations(h: &SemanticHypothesis) -> Vec<String> {
    let mut out = Vec::new();
    if h.schema != SCHEMA_SEMANTIC_HYPOTHESIS {
        out.push(format!(
            "schema 必须是 `{SCHEMA_SEMANTIC_HYPOTHESIS}`，得到 `{}`",
            h.schema
        ));
    }
    for (name, value) in [
        ("id", &h.id),
        ("phenomenon", &h.phenomenon),
        ("control", &h.control),
        ("counterfactual_prediction", &h.counterfactual_prediction),
        ("falsifiable_condition", &h.falsifiable_condition),
        ("structure_ref", &h.structure_ref),
        ("provenance", &h.provenance),
    ] {
        if value.trim().is_empty() {
            out.push(format!("{name} 不能为空"));
        }
    }
    if h.authority != HYPOTHESIS_AUTHORITY {
        out.push(format!(
            "语义假设 authority 必须是 `{HYPOTHESIS_AUTHORITY}`（不得冒充新发现），得到 `{}`",
            h.authority
        ));
    }
    if !HYPOTHESIS_STATUSES.contains(&h.status.as_str()) {
        out.push(format!("未知 status `{}`", h.status));
    }
    let recomputed = recompute_status(h.structural_basis_stable, &h.pending_l1);
    if h.status != recomputed {
        out.push(format!(
            "声明 status={} 与重算 {recomputed} 不一致（结构未稳定 ⇒ premature，不得冒充可判）",
            h.status
        ));
    }
    out
}

#[cfg(test)]
mod tests;