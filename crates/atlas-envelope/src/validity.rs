//! Conclusion validity after a declared model change.
//!
//! The engine only compares declared dependency facets, a declared change,
//! a declared bound and a declared margin. It never infers a numeric bound,
//! and an incomplete dependency record always falls back to re-measurement.

use crate::contract::*;
use crate::schema::{
    SCHEMA_CONCLUSION_RECORD, SCHEMA_MODEL_CHANGE, SCHEMA_REVALIDATION_REQUEST,
    SCHEMA_UPDATE_ASSESSMENT,
};
use serde_json::json;

/// Assess one conclusion after one declared model change.
pub fn assess(request: &RevalidationRequest) -> Result<UpdateAssessment, String> {
    if request.schema != SCHEMA_REVALIDATION_REQUEST {
        return Err(format!(
            "request schema 应为 {SCHEMA_REVALIDATION_REQUEST}，得到 {}",
            request.schema
        ));
    }
    let conclusion = &request.conclusion;
    let change = &request.change;
    if conclusion.schema != SCHEMA_CONCLUSION_RECORD {
        return Err(format!(
            "conclusion schema 应为 {SCHEMA_CONCLUSION_RECORD}，得到 {}",
            conclusion.schema
        ));
    }
    if change.schema != SCHEMA_MODEL_CHANGE {
        return Err(format!(
            "change schema 应为 {SCHEMA_MODEL_CHANGE}，得到 {}",
            change.schema
        ));
    }
    let base = |status: ValidityStatus,
                reasons: Vec<String>,
                overlap: Vec<String>,
                bound: Option<NumberRef>,
                margin: Option<NumberRef>| UpdateAssessment {
        schema: SCHEMA_UPDATE_ASSESSMENT.into(),
        id: format!("{}.assessment", request.id),
        conclusion: conclusion.id.clone(),
        status,
        reasons,
        overlap,
        bound,
        margin,
        request: request.clone(),
        caveat: "只使用声明依赖、声明变更、声明界与声明 margin；Atlas 不推断数值界，\
                 依赖记录不完整时必须重测。"
            .into(),
        provenance: json!({
            "component": "envelope",
            "operation": "envelope.revalidate",
            "conclusion": conclusion.id,
            "change": change.id,
            "change_kind": change.change_kind,
            "from": change.from,
            "to": change.to,
        }),
    };
    // from/to 是模型内容身份。任一未知时「有没有变」都无从判定，
    // 不能让它看起来像「没变」。
    let model_changed = !change.from.same_content(&change.to);
    if change.changed.is_empty() && !model_changed {
        return Ok(base(
            ValidityStatus::Undetermined,
            vec![
                "change 没有声明任何 changed facet，且 from/to 相同；没有变更可判定".into(),
            ],
            Vec::new(),
            None,
            None,
        ));
    }
    if change.from.is_unknown() || change.to.is_unknown() {
        return Ok(base(
            ValidityStatus::Undetermined,
            vec!["change.from/to 含 unknown 内容身份；不能据此主张旧结论仍有效".into()],
            Vec::new(),
            None,
            None,
        ));
    }
    if !conclusion.dependencies_complete {
        return Ok(base(
            ValidityStatus::MustRemeasure,
            vec![
                "conclusion.dependencies_complete=false；依赖不完整时不能沿用旧结论".into(),
            ],
            Vec::new(),
            None,
            None,
        ));
    }
    let mut overlap = Vec::new();
    for dependency in &conclusion.dependencies {
        let mut affected = false;
        for changed in &change.changed {
            if dependency.kind != changed.kind || dependency.id != changed.id {
                continue;
            }
            // 任一侧没声明内容身份就按「变了」处理：缺元数据不等于没变。
            let content_changed = match (&dependency.content, &changed.content) {
                (Some(left), Some(right)) => !left.same_content(right),
                _ => true,
            };
            if content_changed {
                affected = true;
                break;
            }
        }
        // from/to 是模型内容身份。即使调用方漏写 model facet，旧结论只要
        // 依赖旧模型内容（或内容未知），模型变化就必须算作相交。
        if !affected
            && model_changed
            && dependency.kind == "model"
            && dependency
                .content
                .as_ref()
                .map(|content| content.same_content(&change.from))
                .unwrap_or(true)
        {
            affected = true;
        }
        if affected {
            overlap.push(format!("{}:{}", dependency.kind, dependency.id));
        }
    }
    overlap.sort();
    overlap.dedup();
    if overlap.is_empty() {
        return Ok(base(
            ValidityStatus::Unaffected,
            vec![
                "依赖记录声明完整，且与 changed facets 无交集；结构上不受这次变更影响".into(),
            ],
            overlap,
            None,
            None,
        ));
    }
    let bound = change.declared_bound.clone();
    let margin = conclusion.margin.clone();
    let (Some(bound), Some(margin)) = (bound, margin) else {
        return Ok(base(
            ValidityStatus::MustRemeasure,
            vec![format!(
                "以下依赖与变更相交：{}；但没有同时声明 bound 与 margin，不能判断有界复用",
                overlap.join(", ")
            )],
            overlap,
            None,
            None,
        ));
    };
    if !bound.value.is_finite() || !margin.value.is_finite() {
        return Ok(base(
            ValidityStatus::Undetermined,
            vec!["bound/margin 含非有限值；不能据此判断有界复用".into()],
            overlap,
            Some(bound),
            Some(margin),
        ));
    }
    if bound.value < 0.0 || margin.value < 0.0 {
        return Ok(base(
            ValidityStatus::Undetermined,
            vec!["bound/margin 必须非负；负值不能证明结论仍有效".into()],
            overlap,
            Some(bound),
            Some(margin),
        ));
    }
    let units_match = match (&bound.unit, &margin.unit) {
        (None, None) => true,
        (Some(left), Some(right)) => units_comparable(left, right),
        _ => false,
    };
    if !units_match {
        return Ok(base(
            ValidityStatus::Undetermined,
            vec![format!(
                "bound 与 margin 的单位不可比（{:?} vs {:?}）；不静默换算",
                bound.unit, margin.unit
            )],
            overlap,
            Some(bound),
            Some(margin),
        ));
    }
    if bound.value <= margin.value {
        Ok(base(
            ValidityStatus::Bounded,
            vec![format!(
                "变更相交于 {}；声明界 {} <= 声明 margin {}，结论仍在声明范围内",
                overlap.join(", "),
                bound.value,
                margin.value
            )],
            overlap,
            Some(bound),
            Some(margin),
        ))
    } else {
        Ok(base(
            ValidityStatus::MustRemeasure,
            vec![format!(
                "变更相交于 {}；声明界 {} > 声明 margin {}，旧结论不能沿用",
                overlap.join(", "),
                bound.value,
                margin.value
            )],
            overlap,
            Some(bound),
            Some(margin),
        ))
    }
}
