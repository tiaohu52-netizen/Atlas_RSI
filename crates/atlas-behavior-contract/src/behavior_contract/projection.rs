//! 契约投影：contract -> capability_request 片段与本地四态结论。

use serde_json::{json, Map, Value};

use super::checks::{find_surface, is_usable_status, normalize_status};
use super::types::*;
use crate::SCHEMA_BEHAVIOR_PROJECTION;

/// 把契约投影成 `atlas.capability_request/1` 片段，并给出本地四态结论。
///
/// 本地结论只演示数据流；**真实 verdict 属 `capability.negotiate`**（G6）。
pub fn project(contract: &BehaviorContract) -> BehaviorProjection {
    let verdicts: Vec<TargetProjection> = contract
        .targets
        .iter()
        .map(|target| project_target(contract, target))
        .collect();
    let capability_request = to_capability_request(contract, &verdicts);
    let status = overall_projection_status(&verdicts);
    BehaviorProjection {
        schema: SCHEMA_BEHAVIOR_PROJECTION.into(),
        id: format!("{}.projection", contract.id),
        contract: contract.id.clone(),
        verdicts,
        capability_request,
        status,
        reason: None,
        provenance: json!({
            "estimator": "behavior.project",
            "source": "declared_access_surfaces",
            "synthetic_only": true,
            "zero_model": true,
            "note": "本地投影只演示数据流；真实 verdict 属 capability.negotiate",
        }),
    }
}

/// 投影单个目标量。
pub fn project_target(contract: &BehaviorContract, target: &Target) -> TargetProjection {
    let quantity = target.quantity.clone();
    let required_level = target.required_level.clone();
    if target.identifiability.as_deref() == Some("unidentifiable") {
        return TargetProjection {
            quantity,
            status: "undetermined".into(),
            required_level: Some(required_level),
            evidence_ceiling: "none".into(),
            gaps: vec![ProjectionGap {
                kind: "unidentifiable".into(),
                edge: format!("quantity:{}", target.quantity),
                detail: "declared unidentifiable; definition retained".into(),
                unlock: "none (definition retained)".into(),
            }],
        };
    }
    if target.requires_model_access == Some(false) {
        return TargetProjection {
            quantity,
            status: "answerable".into(),
            required_level: Some(required_level),
            evidence_ceiling: "L0_arithmetic".into(),
            gaps: Vec::new(),
        };
    }
    let Some(surface) = find_surface(contract, &required_level) else {
        return TargetProjection {
            quantity,
            status: "undetermined".into(),
            required_level: Some(required_level.clone()),
            evidence_ceiling: "none".into(),
            gaps: vec![ProjectionGap {
                kind: "undeclared_surface".into(),
                edge: format!("surface:{}", required_level),
                detail: "access level not declared (not assumed available)".into(),
                unlock: format!("declare surface {}", required_level),
            }],
        };
    };
    if is_usable_status(&surface.status) {
        return TargetProjection {
            quantity,
            status: "answerable".into(),
            required_level: Some(required_level),
            evidence_ceiling: surface
                .evidence_grades
                .first()
                .cloned()
                .unwrap_or_else(|| "none".into()),
            gaps: Vec::new(),
        };
    }
    TargetProjection {
        quantity,
        status: "undetermined".into(),
        required_level: Some(required_level.clone()),
        evidence_ceiling: "none".into(),
        gaps: vec![ProjectionGap {
            kind: "missing_surface".into(),
            edge: format!("surface:{}({})", required_level, surface.status),
            detail: "required access surface not usable; internal unobservable".into(),
            unlock: format!("provide adapter exposing {}", required_level),
        }],
    }
}

/// 产出 `atlas.capability_request/1` 片段（status 在边界归一化）。
pub fn to_capability_request(
    contract: &BehaviorContract,
    verdicts: &[TargetProjection],
) -> CapabilityRequestFragment {
    CapabilityRequestFragment {
        schema: "atlas.capability_request/1".into(),
        id: format!("{}.negotiate", contract.id),
        question: Some("which target quantities are answerable for this black box?".into()),
        targets: contract
            .targets
            .iter()
            .map(|target| FragmentTarget {
                quantity: target.quantity.clone(),
                required_surfaces: vec![target.required_level.clone()],
                requires_model_access: target.requires_model_access,
                identifiability: target.identifiability.clone(),
            })
            .collect(),
        surfaces: contract
            .access
            .surfaces
            .iter()
            .map(|surface| FragmentSurface {
                surface: surface.surface.clone(),
                status: normalize_status(&surface.status),
                origin: surface.origin.clone(),
                evidence_grades: surface.evidence_grades.clone(),
            })
            .collect(),
        meta: {
            let mut meta = Map::new();
            meta.insert(
                "note".into(),
                Value::String(
                    "emitted by LP1 behavior contract; verdict computed by capability.negotiate"
                        .into(),
                ),
            );
            meta.insert(
                "lp1_local_projection".into(),
                serde_json::to_value(verdicts).unwrap_or(Value::Null),
            );
            meta
        },
    }
}

fn overall_projection_status(verdicts: &[TargetProjection]) -> String {
    if verdicts.is_empty() {
        return "undetermined".into();
    }
    let all_answerable = verdicts.iter().all(|v| v.status == "answerable");
    let all_undetermined = verdicts.iter().all(|v| v.status == "undetermined");
    if all_answerable {
        "answerable".into()
    } else if all_undetermined {
        "undetermined".into()
    } else {
        "partial".into()
    }
}
