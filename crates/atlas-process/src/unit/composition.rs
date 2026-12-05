//! `unit.compose`: additive composition with explicit residual accounting.
//!
//! `U_3 = U_1 + U_2` is a declared model, never a proof. The result always
//! carries `unexplained_residual`; an empty list means only that no residual
//! was found in the supplied scope.

use serde_json::{Map, Value};

use super::{
    result_binding_errors, UnitCompositionRequest, UnitCompositionResult, SCHEMA_UNIT_COMPOSITION,
    SCHEMA_UNIT_COMPOSITION_REQUEST,
};

fn base(request: &UnitCompositionRequest) -> UnitCompositionResult {
    let mut provenance = Map::new();
    provenance.insert(
        "composition".into(),
        Value::String(request.composition.id.clone()),
    );
    provenance.insert(
        "binding".into(),
        Value::String(request.composition.binding.clone()),
    );
    provenance.insert(
        "unit_a".into(),
        Value::String(request.unit_a.id.clone()),
    );
    provenance.insert(
        "unit_b".into(),
        Value::String(request.unit_b.id.clone()),
    );
    provenance.insert(
        "interaction_required".into(),
        Value::Bool(request.composition.interaction_required),
    );
    if let Some(frame) = &request.composition.frame {
        provenance.insert("frame".into(), Value::String(frame.clone()));
    }
    if let Some(coverage) = &request.composition.coverage {
        provenance.insert("coverage".into(), Value::String(coverage.clone()));
    }
    UnitCompositionResult {
        schema: SCHEMA_UNIT_COMPOSITION.into(),
        composition_id: request.composition.id.clone(),
        status: "undetermined".into(),
        value: None,
        components: Vec::new(),
        interaction: None,
        unexplained_residual: Vec::new(),
        warnings: Vec::new(),
        reason: None,
        provenance,
    }
}

fn fail(
    mut result: UnitCompositionResult,
    status: &str,
    reason: String,
    warnings: Vec<String>,
) -> UnitCompositionResult {
    result.status = status.into();
    result.reason = Some(reason);
    result.warnings.extend(warnings);
    result
}

/// Compose two unit responses additively. Source statuses, interface identity,
/// frame, bypasses and residual accounting are all explicit gates.
pub fn compose_units(request: &UnitCompositionRequest) -> UnitCompositionResult {
    let mut result = base(request);
    if request.schema != SCHEMA_UNIT_COMPOSITION_REQUEST {
        return fail(
            result,
            "error",
            format!(
                "schema 必须是 {SCHEMA_UNIT_COMPOSITION_REQUEST}，实际是 {}",
                request.schema
            ),
            Vec::new(),
        );
    }
    if request.composition.binding.trim().is_empty() {
        return fail(
            result,
            "undetermined",
            "composition.binding 为空；没有声明可加性假设".into(),
            Vec::new(),
        );
    }
    for (side, unit_result, unit) in [
        ("a", &request.result_a, &request.unit_a),
        ("b", &request.result_b, &request.unit_b),
    ] {
        let errors = result_binding_errors(unit_result, unit);
        if !errors.is_empty() {
            return fail(
                result,
                "undetermined",
                format!("result_{side} 与声明不一致：{}", errors.join("；")),
                Vec::new(),
            );
        }
    }
    if request.result_a.bypass_unresolved || request.result_b.bypass_unresolved {
        return fail(
            result,
            "bypass_unresolved",
            "至少一侧声明了未观测旁路；不能把它们相加".into(),
            Vec::new(),
        );
    }
    if request.result_a.status != "ok" || request.result_b.status != "ok" {
        return fail(
            result,
            "undetermined",
            format!(
                "来源结果不是 ok（a={} / b={}）；不能把 partial/undetermined 折叠为可组合",
                request.result_a.status, request.result_b.status
            ),
            Vec::new(),
        );
    }
    let (Some(response_a), Some(response_b)) = (&request.result_a.response, &request.result_b.response)
    else {
        return fail(
            result,
            "undetermined",
            "至少一侧缺 response；不补 0".into(),
            Vec::new(),
        );
    };
    if request.unit_a.observation_quantity != request.unit_b.observation_quantity {
        return fail(
            result,
            "interface_mismatch",
            "两个 unit 的 observation_quantity 不同；不能相加".into(),
            Vec::new(),
        );
    }
    if request.unit_a.observation_unit != request.unit_b.observation_unit {
        return fail(
            result,
            "interface_mismatch",
            "两个 unit 的 observation_unit 不同；没有隐式换算".into(),
            Vec::new(),
        );
    }
    if request.result_a.identity.estimator != request.result_b.identity.estimator {
        return fail(
            result,
            "interface_mismatch",
            format!(
                "两侧 estimator 不同（{} / {}）；不同估计量不得相加",
                request.result_a.identity.estimator, request.result_b.identity.estimator
            ),
            Vec::new(),
        );
    }

    let mut warnings = Vec::new();
    match request.composition.frame.as_deref() {
        Some(frame) => {
            let mut mismatch = Vec::new();
            let mut missing = Vec::new();
            for (label, unit) in [("a", &request.unit_a), ("b", &request.unit_b)] {
                match unit.input_domain.as_deref() {
                    Some(domain) if domain != frame => {
                        mismatch.push(format!("unit_{label} domain `{domain}` != frame `{frame}`"))
                    }
                    Some(_) => {}
                    None => missing.push(format!("unit_{label}.input_domain 缺失")),
                }
            }
            if !mismatch.is_empty() {
                return fail(
                    result,
                    "frame_mismatch",
                    format!("composition.frame 与 unit 域不一致：{}", mismatch.join("；")),
                    Vec::new(),
                );
            }
            if !missing.is_empty() {
                return fail(
                    result,
                    "undetermined",
                    format!(
                        "composition.frame 已声明，但无法核对：{}",
                        missing.join("；")
                    ),
                    Vec::new(),
                );
            }
        }
        None => match (
            request.unit_a.input_domain.as_deref(),
            request.unit_b.input_domain.as_deref(),
        ) {
            (Some(left), Some(right)) if left != right => {
                return fail(
                    result,
                    "frame_mismatch",
                    format!(
                        "两个 unit 的 input_domain 不同（`{left}` / `{right}`），且未声明 composition.frame"
                    ),
                    Vec::new(),
                );
            }
            (None, Some(_)) | (Some(_), None) => {
                return fail(
                    result,
                    "undetermined",
                    "一侧 input_domain 缺失；无法核对 frame".into(),
                    Vec::new(),
                );
            }
            (None, None) => warnings.push("frame 未声明；frame 等价未验证".into()),
            (Some(_), Some(_)) => {}
        },
    }
    if request.composition.coverage.is_none() {
        warnings.push("coverage 未声明；组合的覆盖范围未知".into());
    }
    if request.composition.interaction_required && request.interaction.is_none() {
        return fail(
            result,
            "undetermined",
            "composition 要求交互项，但 interaction 缺失".into(),
            warnings,
        );
    }
    if let Some(interaction) = request.interaction {
        if !interaction.is_finite() {
            return fail(
                result,
                "error",
                "interaction 不是有限值".into(),
                warnings,
            );
        }
    }

    let a = response_a.value;
    let b = response_b.value;
    let interaction = request.interaction;
    // 声明的可加模型：没有 interaction 项时组合值就是 a + b（契约见 total_observation）。
    let combined = match interaction {
        Some(value) => a + b + value,
        None => a + b,
    };
    if !combined.is_finite() {
        return fail(
            result,
            "error",
            "组合值不是有限数".into(),
            warnings,
        );
    }
    result.components = vec![a, b];
    result.interaction = interaction;

    match request.total_observation {
        Some(total) => {
            let Some(tolerance) = request.composition.residual_tolerance else {
                return fail(
                    result,
                    "undetermined",
                    "提供了 total_observation，但 residual_tolerance 未声明".into(),
                    warnings,
                );
            };
            if !tolerance.is_finite() || tolerance < 0.0 {
                return fail(
                    result,
                    "undetermined",
                    "residual_tolerance 必须是有限非负数".into(),
                    warnings,
                );
            }
            if !total.is_finite() {
                return fail(result, "error", "total_observation 不是有限值".into(), warnings);
            }
            let residual = total - combined;
            if residual.abs() > tolerance {
                result.unexplained_residual = vec![format!(
                    "total={total} 与组合值={combined} 的残差 {residual} 超出容差 {tolerance}"
                )];
                return fail(
                    result,
                    "undetermined",
                    "总观测与组合模型不一致；残差未解释".into(),
                    warnings,
                );
            }
            warnings.push("residual 已按声明的 total observation 核对".into());
        }
        None => {
            result.unexplained_residual = vec![
                "未提供 total observation；残差未评估".into(),
            ];
            warnings.push("additive value 是声明模型，不是对总观测的验证".into());
        }
    }
    result.value = Some(combined);
    result.status = "composable".into();
    result.warnings = warnings;
    result
}
