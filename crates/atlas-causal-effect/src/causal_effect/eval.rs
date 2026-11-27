//! 五个 operation 的求值器与通用读数构造。

use super::algebra::{assess, LinearMediation};
use super::types::*;
use crate::{SCHEMA_CAUSAL_EFFECT, SCHEMA_CAUSAL_EFFECT_REQUEST};

fn identity_of(request: &CausalEffectRequest) -> Identity {
    Identity {
        model: request.model.clone(),
        pathway: request.pathway.clone(),
        quantity: request.quantity.clone(),
        condition: request.condition.clone(),
        variable: request.variable.clone(),
        estimator: request.estimator.clone(),
        scope: request.scope.clone(),
        unit: request.unit.clone(),
    }
}

fn provenance_of(request: &CausalEffectRequest) -> Provenance {
    Provenance {
        estimator: request.estimator.clone(),
        pathway: request.pathway.clone(),
        condition: request.condition.clone(),
        variable: request.variable.clone(),
        seeds: request.seeds.clone(),
        artifacts: request.artifacts.clone(),
    }
}

fn reference_of(request: &CausalEffectRequest) -> Reference {
    match &request.control {
        Some(control) => Reference::Control {
            value: control.control_value,
            null_half_width: control.null_half_width,
        },
        None => Reference::Missing,
    }
}

fn uncertainty_of(request: &CausalEffectRequest) -> Uncertainty {
    match &request.control {
        Some(control) => Uncertainty::Ci95 {
            lo: control.ci_lo,
            hi: control.ci_hi,
            method: control.method.clone(),
        },
        None => Uncertainty::Undetermined,
    }
}

fn verdict_string(verdict: Verdict) -> &'static str {
    match verdict {
        Verdict::ExceedsNull => "exceeds_null",
        Verdict::Undetermined => "undetermined",
        Verdict::MissingReference => "missing_reference",
        Verdict::MissingValue => "missing_value",
    }
}

/// 把四元组裁定映射到读数状态。`ready != observed`；参照缺失停在 undetermined。
fn status_of_verdict(verdict: &Verdict) -> (&'static str, Option<String>) {
    match verdict {
        Verdict::ExceedsNull => ("ready", None),
        Verdict::Undetermined => (
            "undetermined",
            Some("ci_includes_zero_or_bound_missing: 四元组裁定为 undetermined".into()),
        ),
        Verdict::MissingReference => (
            "undetermined",
            Some("control_reference_missing: 无控制参照 ⇒ undetermined（不补 0）".into()),
        ),
        Verdict::MissingValue => (
            "missing",
            Some("value_not_computable: 读数不可达".into()),
        ),
    }
}

fn reading(
    operation: &str,
    request: &CausalEffectRequest,
    value: Option<f64>,
    status: &str,
    reason: Option<String>,
    estimand: &str,
    verdict: Option<Verdict>,
) -> CausalEffect {
    CausalEffect {
        schema: SCHEMA_CAUSAL_EFFECT.into(),
        operation: operation.into(),
        value,
        reference: reference_of(request),
        uncertainty: uncertainty_of(request),
        provenance: provenance_of(request),
        identity: identity_of(request),
        status: status.into(),
        reason,
        estimand: estimand.into(),
        verdict: verdict.map(|verdict| verdict_string(verdict).to_string()),
        total: None,
        direct: None,
        indirect: None,
        residual: None,
        n_interventions: None,
        tol: None,
        full_effect: None,
        circuit_effect: None,
    }
}

/// `causal_effect.patch_effect`：节点互换效应（闭式线性中介 `c*a*dx`）。
fn evaluate_patch_effect(
    operation: &str,
    request: &CausalEffectRequest,
) -> Result<CausalEffect, CausalEffectError> {
    if request.patch.is_none() {
        return Err(CausalEffectError::missing(
            "patch_spec_missing: patch_effect 需要显式 patch 声明（kind/source_node/base_input/source_input）",
        ));
    }
    let circuit = request.circuit.as_ref().ok_or_else(|| {
        CausalEffectError::needs_backend(
            "no declared linear circuit (a, b, c, dx): forward-with-patch executor required; no real model loaded",
        )
    })?;
    let mediation = LinearMediation {
        a: circuit.a,
        b: circuit.b,
        c: circuit.c,
    };
    let value = mediation.node_patch_mediator(circuit.dx);
    let readout = Readout {
        value: Some(value),
        reference: reference_of(request),
        uncertainty: uncertainty_of(request),
        provenance: provenance_of(request),
    };
    let verdict = assess(&readout);
    let (status, reason) = status_of_verdict(&verdict);
    Ok(reading(
        operation,
        request,
        Some(value),
        status,
        reason,
        "patch_effect",
        Some(verdict),
    ))
}

/// `causal_effect.path_effect`：路径特异效应（闭式线性中介 `c*a*dx`）。
fn evaluate_path_effect(
    operation: &str,
    request: &CausalEffectRequest,
) -> Result<CausalEffect, CausalEffectError> {
    if request.patch.is_none() {
        return Err(CausalEffectError::missing(
            "patch_spec_missing: path_effect 需要显式 patch 声明（kind/source_node/edge/base_input/source_input）",
        ));
    }
    let circuit = request.circuit.as_ref().ok_or_else(|| {
        CausalEffectError::needs_backend(
            "no declared linear circuit (a, b, c, dx): forward-with-patch executor required; no real model loaded",
        )
    })?;
    let mediation = LinearMediation {
        a: circuit.a,
        b: circuit.b,
        c: circuit.c,
    };
    let value = mediation.path_patch_mediator(circuit.dx);
    let readout = Readout {
        value: Some(value),
        reference: reference_of(request),
        uncertainty: uncertainty_of(request),
        provenance: provenance_of(request),
    };
    let verdict = assess(&readout);
    let (status, reason) = status_of_verdict(&verdict);
    Ok(reading(
        operation,
        request,
        Some(value),
        status,
        reason,
        "path_effect",
        Some(verdict),
    ))
}

/// `causal_effect.decompose`：`TE = NDE + NIE` 的交互余项。
fn evaluate_decompose(
    operation: &str,
    request: &CausalEffectRequest,
) -> Result<CausalEffect, CausalEffectError> {
    let effects = request.effects.as_ref().ok_or_else(|| {
        CausalEffectError::missing(
            "effects_missing: decompose 需要显式 total/direct/indirect 声明",
        )
    })?;
    let residual = effects.total - effects.direct - effects.indirect;
    let (status, reason) = match effects.interaction_tol {
        Some(tol) if residual.abs() <= tol => ("ready", None),
        Some(tol) => (
            "undetermined",
            Some(format!(
                "interaction_residual_exceeds_tol: |TE - NDE - NIE| = {} > tol = {}（存在交互余项，线性/无交互不变量不成立）",
                residual.abs(),
                tol
            )),
        ),
        None => (
            "undetermined",
            Some(
                "interaction_tol_missing: 未声明交互容差 ⇒ 无法判定不变量成立（不补 0）".into(),
            ),
        ),
    };
    let mut result = reading(
        operation,
        request,
        Some(residual),
        status,
        reason,
        "decompose",
        None,
    );
    result.total = Some(effects.total);
    result.direct = Some(effects.direct);
    result.indirect = Some(effects.indirect);
    result.residual = Some(residual);
    result.tol = effects.interaction_tol;
    Ok(result)
}

/// `causal_effect.abstraction_check`：互换干预精度 `IIA = mean[|Y_low - Y_high| <= tol]`。
fn evaluate_abstraction_check(
    operation: &str,
    request: &CausalEffectRequest,
) -> Result<CausalEffect, CausalEffectError> {
    let spec = request.abstraction.as_ref().ok_or_else(|| {
        CausalEffectError::needs_backend(
            "no declared low/high readouts: 对齐干预前向 + 高层因果模型重求值需要后端执行",
        )
    })?;
    if spec.low_readouts.is_empty() || spec.high_readouts.is_empty() {
        return Err(CausalEffectError::missing(
            "readouts_empty: 抽象对齐读数为空虚",
        ));
    }
    if spec.low_readouts.len() != spec.high_readouts.len() {
        return Err(CausalEffectError::undetermined(format!(
            "readout_length_mismatch: low = {} 但 high = {}",
            spec.low_readouts.len(),
            spec.high_readouts.len()
        )));
    }
    let n = spec.low_readouts.len();
    let faithful = spec
        .low_readouts
        .iter()
        .zip(spec.high_readouts.iter())
        .filter(|&(lo, hi)| (lo - hi).abs() <= spec.tol)
        .count();
    let iia = faithful as f64 / n as f64;
    let mut result = reading(
        operation,
        request,
        Some(iia),
        "ready",
        None,
        "abstraction_check",
        None,
    );
    result.n_interventions = Some(n as u32);
    result.tol = Some(spec.tol);
    Ok(result)
}

/// `causal_effect.circuit_faithfulness`：`faith = circuit_effect / full_effect`。
fn evaluate_circuit_faithfulness(
    operation: &str,
    request: &CausalEffectRequest,
) -> Result<CausalEffect, CausalEffectError> {
    let spec = request.faithfulness.as_ref().ok_or_else(|| {
        CausalEffectError::missing(
            "faithfulness_inputs_missing: 需要显式 full_effect / circuit_effect 声明",
        )
    })?;
    if spec.full_effect == 0.0 {
        return Err(CausalEffectError::undetermined(
            "full_effect_zero: 完整模型效应为 0 ⇒ 忠实度比值无定义（不补 0）",
        ));
    }
    let faith = spec.circuit_effect / spec.full_effect;
    let mut result = reading(
        operation,
        request,
        Some(faith),
        "ready",
        None,
        "circuit_faithfulness",
        None,
    );
    result.full_effect = Some(spec.full_effect);
    result.circuit_effect = Some(spec.circuit_effect);
    Ok(result)
}

/// 由 operation id 与请求产出因果效应读数。
pub fn evaluate_causal_effect(
    operation: &str,
    request: &CausalEffectRequest,
) -> Result<CausalEffect, CausalEffectError> {
    match operation {
        "causal_effect.patch_effect" => evaluate_patch_effect(operation, request),
        "causal_effect.path_effect" => evaluate_path_effect(operation, request),
        "causal_effect.decompose" => evaluate_decompose(operation, request),
        "causal_effect.abstraction_check" => evaluate_abstraction_check(operation, request),
        "causal_effect.circuit_faithfulness" => {
            evaluate_circuit_faithfulness(operation, request)
        }
        other => Err(CausalEffectError::undetermined(format!(
            "unknown_operation: {other} 未登记（只有 patch_effect / path_effect / decompose / \
             abstraction_check / circuit_faithfulness）"
        ))),
    }
}

/// 请求端口的载荷标识。
pub fn causal_effect_request_schema() -> &'static str {
    SCHEMA_CAUSAL_EFFECT_REQUEST
}
