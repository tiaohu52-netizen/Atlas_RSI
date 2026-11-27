//! 投影解的诊断、缺失测量与状态优先级。
//!
//! 优先级：结构排除 → 覆盖不足 → 路径冲突 → 缺交互 → Pareto → 结构覆盖。
//! 前一层失败不许用后一层高分补救。

use std::collections::BTreeSet;

use crate::verdict::OperatorKind;

use super::types::SolveThresholds;
use super::types::*;

/// 诊断：缺口、路径、组合、档位、预算。
pub(super) fn diagnose(
    candidates: &[CandidateCoverage],
    selection: &CoverSelection,
    interaction: &Option<MeasuredInteraction>,
    requirement: &Requirement,
    thresholds: &SolveThresholds,
    constraint: &CoverageConstraint,
) -> Vec<Diagnostic> {
    let mut out = Vec::new();
    let coverable: BTreeSet<&str> = candidates
        .iter()
        .filter(|item| item.selectable)
        .flat_map(|item| item.covered_roles.iter().map(String::as_str))
        .collect();
    for (role, share) in &selection.uncovered_roles {
        if coverable.contains(role.as_str()) {
            out.push(Diagnostic {
                kind: DiagnosticKind::UncoveredRole,
                subject: role.clone(),
                value: Some(*share),
                message: format!("角色 {role} 有算子能覆盖，但未入选当前预算解"),
            });
        } else {
            out.push(Diagnostic {
                kind: DiagnosticKind::UnreachableRole,
                subject: role.clone(),
                value: Some(*share),
                message: format!("角色 {role} 没有任何候选算子覆盖"),
            });
        }
    }
    for candidate in candidates {
        if !selection.operators.contains(&candidate.operator) {
            continue;
        }
        if let Some(cos) = candidate.path_conflict {
            if cos < thresholds.path_conflict_floor {
                out.push(Diagnostic {
                    kind: DiagnosticKind::PathConflict,
                    subject: candidate.operator.clone(),
                    value: Some(cos),
                    message: format!(
                        "路径 cos {cos:.4} < 下限 {:.4}：loss 降不等于轨迹进",
                        thresholds.path_conflict_floor
                    ),
                });
            }
        }
        if candidate.capacity.is_none() {
            out.push(Diagnostic {
                kind: DiagnosticKind::CapacityUnmeasured,
                subject: candidate.operator.clone(),
                value: None,
                message: "选中算子的秩-r 容量未测；结构覆盖不等于可学".to_string(),
            });
        }
    }
    if let Some(item) = interaction {
        if item.delta_delta < 0.0 {
            out.push(Diagnostic {
                kind: DiagnosticKind::SubadditiveCombination,
                subject: item.components.join("+"),
                value: Some(item.delta_delta),
                message: format!(
                    "组合 ΔΔ = {:+.4}：低于可加预期，不能按单算子相加",
                    item.delta_delta
                ),
            });
        }
    } else if selection.operators.len() > 1 {
        out.push(Diagnostic {
            kind: DiagnosticKind::MissingInteraction,
            subject: selection.operators.join("+"),
            value: None,
            message: "多算子组合缺实测 ΔΔ；不能把可加预期当组合效应".to_string(),
        });
    }
    if (constraint.max_cost.is_some() || constraint.max_operators.is_some())
        && selection
            .uncovered_roles
            .keys()
            .any(|role| coverable.contains(role.as_str()))
    {
        out.push(Diagnostic {
            kind: DiagnosticKind::BudgetExcluded,
            subject: "constraint".to_string(),
            value: constraint.max_cost,
            message: "预算约束排除了可覆盖更多目标角色的算子".to_string(),
        });
    }
    for rung in &requirement.target_rungs {
        if rung != "R0" {
            out.push(Diagnostic {
                kind: DiagnosticKind::UnmeasuredRung,
                subject: rung.clone(),
                value: None,
                message: format!("目标档 {rung} 未测：投影场只有 R0 单步"),
            });
        }
    }
    for rung in &requirement.must_not_degrade {
        out.push(Diagnostic {
            kind: DiagnosticKind::GuardUnmeasured,
            subject: rung.clone(),
            value: None,
            message: format!("不许退化档 {rung} 未测：没有选中集合的分档损伤读数"),
        });
    }
    for candidate in candidates {
        if candidate.kind != OperatorKind::Support {
            continue;
        }
        if let Some(reach) = candidate.support_reach {
            if reach + 1e-12 < thresholds.support_floor {
                out.push(Diagnostic {
                    kind: DiagnosticKind::SupportUnreachable,
                    subject: candidate.operator.clone(),
                    value: Some(reach),
                    message: format!(
                        "支撑覆盖 {reach:.4} < 下限 {:.4}：OOV 不可达",
                        thresholds.support_floor
                    ),
                });
            }
        }
    }

    out
}

/// 汇总缺失测量。
pub(super) fn missing_measurements(
    candidates: &[CandidateCoverage],
    selection: &CoverSelection,
    interaction: &Option<MeasuredInteraction>,
    requirement: &Requirement,
) -> Vec<String> {
    let mut missing = vec![
        "reach_func".to_string(),
        "reach_supp".to_string(),
        "matched_null".to_string(),
    ];
    for candidate in candidates {
        for item in &candidate.missing_measurements {
            missing.push(item.clone());
        }
    }
    if selection.operators.len() > 1 && interaction.is_none() {
        missing.push(format!("delta_delta:{}", selection.operators.join("+")));
    }
    for rung in &requirement.target_rungs {
        if rung != "R0" {
            missing.push(format!("rung:{rung}"));
        }
    }
    for rung in &requirement.must_not_degrade {
        missing.push(format!("guard:{rung}"));
    }
    missing
}

/// 状态优先级：结构排除 → 覆盖不足 → 路径冲突 → 缺交互 → Pareto → 结构覆盖。
pub(super) fn status_of(
    candidates: &[CandidateCoverage],
    selection: &CoverSelection,
    interaction: &Option<MeasuredInteraction>,
    pareto: &[CoverOption],
    thresholds: &SolveThresholds,
) -> CoverStatus {
    let any_coverable = candidates.iter().any(|item| item.selectable);
    if !any_coverable {
        return CoverStatus::StructurallyExcluded;
    }
    if selection.coverage + 1e-9 < 1.0 {
        return CoverStatus::InsufficientCoverage;
    }
    let path_conflict = candidates.iter().any(|item| {
        selection.operators.contains(&item.operator)
            && item
                .path_conflict
                .is_some_and(|cos| cos < thresholds.path_conflict_floor)
    });
    if path_conflict {
        return CoverStatus::PathConflict;
    }
    if selection.operators.len() > 1 && interaction.is_none() {
        return CoverStatus::NeedsInteractionMeasurement;
    }
    if !pareto.is_empty() {
        return CoverStatus::Pareto;
    }
    CoverStatus::StructurallyCovered
}

pub(super) fn status_why(status: CoverStatus) -> &'static str {
    match status {
        CoverStatus::StructurallyCovered => "目标角色能量在结构覆盖内；仍缺函数/支撑层与 null",
        CoverStatus::InsufficientCoverage => {
            "候选集合只能覆盖部分目标能量：先补算子或升预算，不能训练"
        }
        CoverStatus::StructurallyExcluded => "没有注册算子能碰到目标角色：先换算子类，不能训练",
        CoverStatus::PathConflict => "选中算子与 A/B 路径冲突：不能只看 loss 下降",
        CoverStatus::NeedsInteractionMeasurement => "结构覆盖够，但组合缺实测 ΔΔ：先补联合探针",
        CoverStatus::Pareto => "多个覆盖/成本解互不支配：交用户裁定",
    }
}
