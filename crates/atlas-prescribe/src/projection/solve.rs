//! 投影问题求解编排：校验绑定、取数、调覆盖、接交互、落产物。
//!
//! 具体算法在 `cover` / `interaction` / `diagnose`，这里只负责顺序与契约。

use crate::fitness::FitnessMeasurement;
use crate::profile::CorpusProfile;
use crate::verdict::{FieldArtifact, OperatorRegistry};

use super::cover::{bucket_of, candidate_of, role_energies, select_cover};
use super::diagnose::{diagnose, missing_measurements, status_of, status_why};
use super::interaction::{interactions_from_measurement, matching_interaction};
use super::types::*;

/// 求解上下文：run 名、证据回执、时间与阈值。
#[derive(Debug, Clone)]
pub struct SolveContext<'a> {
    /// run 标识。
    pub run: &'a str,
    /// 创建时间。
    pub created_at: &'a str,
    /// 证据回执，原样写进产物。
    pub evidence: Vec<String>,
    /// 判定阈值。
    pub thresholds: SolveThresholds,
}

/// 求解一个投影问题。
pub fn solve(
    problem: &ProjectionProblem,
    field: &FieldArtifact,
    profile: Option<&CorpusProfile>,
    measurement: Option<&FitnessMeasurement>,
    registry: &OperatorRegistry,
    context: &SolveContext<'_>,
) -> Result<ProjectionSolution, String> {
    problem.validate(registry)?;
    field.validate()?;
    context.thresholds.validate()?;
    check_bindings(problem, field, profile, measurement)?;

    let role_energy = role_energies(field);
    let field_energy: f64 = role_energy.values().sum();
    let target_roles = &problem.requirement.target_roles;
    let target_energy: f64 = target_roles
        .iter()
        .map(|role| role_energy.get(bucket_of(role)).copied().unwrap_or(0.0))
        .sum();
    if target_energy <= 0.0 || !target_energy.is_finite() {
        return Err("需求目标角色在投影场里没有正的能量".to_string());
    }

    let candidates: Vec<CandidateCoverage> = problem
        .operators
        .iter()
        .map(|request| {
            candidate_of(
                request,
                field,
                profile,
                target_roles,
                registry,
                &role_energy,
                target_energy,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let interactions = measurement
        .map(|measurement| interactions_from_measurement(measurement, registry))
        .unwrap_or_default();

    let structural: Vec<&CandidateCoverage> =
        candidates.iter().filter(|item| item.selectable).collect();
    let (selection, pareto) = select_cover(
        problem,
        &structural,
        target_roles,
        &role_energy,
        target_energy,
    )?;
    let selected_ids: Vec<String> = selection.operators.clone();
    let interaction = if selected_ids.len() > 1 {
        matching_interaction(&selected_ids, &interactions)
    } else {
        None
    };

    let measure = CoverMeasure {
        basis: "structural_only".to_string(),
        denominator: "target_role_energy".to_string(),
        field_energy,
        target_energy,
        target_share: target_energy / field_energy,
        target_roles: target_roles.clone(),
        measured_rungs: vec!["R0".to_string()],
    };

    let diagnostics = diagnose(
        &candidates,
        &selection,
        &interaction,
        &problem.requirement,
        &context.thresholds,
        &problem.constraint,
    );
    let mut missing =
        missing_measurements(&candidates, &selection, &interaction, &problem.requirement);
    let status = status_of(
        &candidates,
        &selection,
        &interaction,
        &pareto,
        &context.thresholds,
    );
    let selected_interaction = interaction.clone();
    let selection = CoverSelection {
        interaction: selected_interaction,
        ..selection
    };

    missing.sort();
    missing.dedup();

    let mut why = Vec::new();
    why.push(format!(
        "目标角色 {} 占全场能量 {:.3}；覆盖口径 structural_only",
        target_roles.join(","),
        target_energy / field_energy
    ));
    why.push(format!(
        "选中 [{}]，覆盖 {:.4}，成本 {:.3}，{}",
        if selection.operators.is_empty() {
            "∅".to_string()
        } else {
            selection.operators.join("+")
        },
        selection.coverage,
        selection.cost,
        "精确枚举全部算子子集"
    ));
    why.push(status_why(status).to_string());
    if let Some(item) = &selection.interaction {
        why.push(format!(
            "组合 ΔΔ = {:+.4}（原始 delta_ce，来源 {}）",
            item.delta_delta, item.source
        ));
    }

    let assumptions = ProjectionAssumptions {
        metric: problem.objective.metric.clone(),
        objective_kind: problem.objective.kind.clone(),
        coverage_basis: "structural_only".to_string(),
        measured_rungs: vec!["R0".to_string()],
        path_conflict_floor: context.thresholds.path_conflict_floor,
        support_floor: context.thresholds.support_floor,
        constraint: problem.constraint.clone(),
    };

    Ok(ProjectionSolution {
        schema: SCHEMA_PROJECTION_SOLUTION.to_string(),
        run: context.run.to_string(),
        base: problem.base.id.clone(),
        base_weight_hash: problem.base.weight_hash.clone(),
        data: problem.data.id.clone(),
        data_fingerprint: problem.data.fingerprint.clone(),
        objective: problem.objective.clone(),
        requirement: problem.requirement.clone(),
        evidence_level: problem.evidence_level,
        measure,
        candidates,
        selection,
        pareto,
        interactions,
        diagnostics,
        missing_measurements: missing,
        evidence: context.evidence.clone(),
        assumptions,
        status,
        why,
        created_at: context.created_at.to_string(),
    })
}

/// 证据必须同模型、同语料；跨模型/跨语料不做求解。
fn check_bindings(
    problem: &ProjectionProblem,
    field: &FieldArtifact,
    profile: Option<&CorpusProfile>,
    measurement: Option<&FitnessMeasurement>,
) -> Result<(), String> {
    if problem.base.id != field.model.id {
        return Err(format!(
            "problem.base.id {:?} 与投影场模型 {:?} 不一致",
            problem.base.id, field.model.id
        ));
    }
    if problem.data.id != field.corpus.id {
        return Err(format!(
            "problem.data.id {:?} 与投影场语料 {:?} 不一致",
            problem.data.id, field.corpus.id
        ));
    }
    if let Some(profile) = profile {
        if profile.model_id != field.model.id {
            return Err(format!(
                "profile.model_id {:?} 与投影场模型 {:?} 不一致",
                profile.model_id, field.model.id
            ));
        }
        if profile.source.path != field.corpus.id {
            return Err(format!(
                "profile.source.path {:?} 与投影场语料 {:?} 不一致",
                profile.source.path, field.corpus.id
            ));
        }
    }
    if let Some(measurement) = measurement {
        measurement.validate()?;
        if measurement.model != field.model.id {
            return Err(format!(
                "measurement.model {:?} 与投影场模型 {:?} 不一致",
                measurement.model, field.model.id
            ));
        }
        if measurement.corpus != field.corpus.id {
            return Err(format!(
                "measurement.corpus {:?} 与投影场语料 {:?} 不一致",
                measurement.corpus, field.corpus.id
            ));
        }
    }
    Ok(())
}
