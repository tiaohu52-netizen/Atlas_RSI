//! `atlas.verdict/1` —— 每个 run × 算子落一个判定，禁止静默回退到“默认方法”。
//!
//! 判定顺序遵循五闸门：结构可达 → 容量（预算）→ 路径冲突 → 可辨识性 → Pareto。
//! **只有否定性判定可以在缺 null 时给出**（`structurally_excluded` /
//! `support_unreachable` / `capacity_limited` / `pareto`）；肯定性判定必须等
//! `reach_func` / `reach_supp` 与匹配 null，否则一律 `needs_probe`。

use crate::profile::CorpusProfile;

use super::field::{module_energy, FieldArtifact, ReachStats};
use super::operator::{field_role, OperatorKind, OperatorOrigin, OperatorSpec};
use super::types::*;

/// 判定一个 run × 算子。
pub fn judge(
    field: &FieldArtifact,
    spec: &OperatorSpec,
    profile: Option<&CorpusProfile>,
    thresholds: &Thresholds,
    run: &str,
    created_at: &str,
    context_evidence: &[String],
) -> Result<Verdict, String> {
    field.validate()?;
    thresholds.validate()?;
    if let Some(p) = profile {
        if p.source.path != field.corpus.id {
            return Err(format!(
                "profile 的语料 {} 与 field 的语料 {} 不一致：不能跨语料判支撑可达",
                p.source.path, field.corpus.id
            ));
        }
    }
    let stats = ReachStats::compute(field, spec.kind, &spec.target_roles, spec.measured_rank);
    let covered_roles: Vec<String> = spec.target_roles.iter().map(|r| r.to_string()).collect();
    let mut evidence = vec![
        format!("field:model={}", field.model.id),
        format!("field:corpus={}", field.corpus.id),
        format!(
            "field:target_energy_total={:.4}",
            field.summary.target_energy_total
        ),
        format!(
            "field:reachable_energy_frac_lora={:.4}",
            field.summary.reachable_energy_frac
        ),
    ];
    if spec.origin == OperatorOrigin::External {
        evidence.push(format!("registry:external={}", spec.id));
        evidence.extend(
            spec.evidence
                .iter()
                .map(|item| format!("registry:evidence={item}")),
        );
    }
    evidence.extend(context_evidence.iter().cloned());
    if !stats.role_energy.is_empty() {
        let parts: Vec<String> = stats
            .role_energy
            .iter()
            .filter(|(role, _)| role.as_str() != "head" && role.as_str() != "norm")
            .map(|(role, energy)| format!("{role}={energy:.3}"))
            .collect();
        evidence.push(format!("role_energy:{}", parts.join(",")));
    }
    let mut missing = vec!["R3_R4_path_field".to_string()];
    let mut why = Vec::new();
    let mut reach = ReachLayers::default();
    let mut capacity = None;
    let (coverage, status) = match spec.kind {
        OperatorKind::Support => {
            let supp = profile.and_then(|p| p.ngram.coverage.get("1").copied());
            reach.supp = supp;
            missing.push("reach_func".to_string());
            missing.push("matched_null".to_string());
            // 支撑可达率未测 ⇒ coverage 数值缺省（不是 0.0）：同一分支的文本写「未测」，
            // 数值也必须是未测，不能自相矛盾。
            match supp {
                None => {
                    missing.push("reach_supp".to_string());
                    why.push("没有语料画像或画像缺 1-gram coverage：支撑可达率未测".to_string());
                    (
                        Coverage {
                            value: CoverageValue::unmeasured(),
                            basis: OperatorKind::Support.coverage_basis().to_string(),
                            covered_roles: Vec::new(),
                            gaps: std::collections::BTreeMap::new(),
                        },
                        VerdictStatus::NeedsProbe,
                    )
                }
                Some(supp_value) if supp_value + 1e-12 < thresholds.support_floor => {
                    why.push(format!(
                        "留出 token 覆盖率 {supp_value:.4} < 支撑下限 {:.4}：OOV 不可达",
                        thresholds.support_floor
                    ));
                    (
                        Coverage {
                            value: CoverageValue::measured(supp_value),
                            basis: OperatorKind::Support.coverage_basis().to_string(),
                            covered_roles: Vec::new(),
                            gaps: std::collections::BTreeMap::new(),
                        },
                        VerdictStatus::SupportUnreachable,
                    )
                }
                Some(supp_value) => {
                    why.push(format!(
                        "支撑覆盖 {supp_value:.4} 达标，但没有随机表匹配 null，效应不可辨识"
                    ));
                    (
                        Coverage {
                            value: CoverageValue::measured(supp_value),
                            basis: OperatorKind::Support.coverage_basis().to_string(),
                            covered_roles: Vec::new(),
                            gaps: std::collections::BTreeMap::new(),
                        },
                        VerdictStatus::NeedsProbe,
                    )
                }
            }
        }
        OperatorKind::Tangent | OperatorKind::FunctionClass => {
            reach.struct_ = Some(stats.struct_reach);
            evidence.push(format!(
                "struct_reach={:.4} (roles: {})",
                stats.struct_reach,
                covered_roles.join(",")
            ));
            if !stats.gaps.is_empty() {
                let parts: Vec<String> = stats
                    .gaps
                    .iter()
                    .map(|(role, share)| format!("{role}={share:.4}"))
                    .collect();
                evidence.push(format!("gaps:{}", parts.join(",")));
            }
            if let Some(cap) = &stats.capacity {
                capacity = Some(CapacityEstimate {
                    metric: "eckart_young_rank".to_string(),
                    r: cap.r,
                    value: cap.value,
                    null_mean: cap.null_mean,
                });
                reach.budget = Some(stats.struct_reach * cap.value);
                evidence.push(format!(
                    "capacity:r={} best={:.4} null={:.4}",
                    cap.r, cap.value, cap.null_mean
                ));
            }
            if let Some(path) = stats.path_conflict {
                evidence.push(format!("path_conflict={path:.4}"));
            }
            let max_gap = stats
                .gaps
                .iter()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(role, share)| (role.clone(), *share));
            let excluded_by_total = stats.struct_reach + 1e-12 < thresholds.struct_floor;
            let excluded_by_gap = max_gap
                .as_ref()
                .map(|(_, share)| *share + 1e-12 >= thresholds.role_floor)
                .unwrap_or(false);
            let cov = Coverage {
                value: CoverageValue::measured(stats.struct_reach),
                basis: spec.kind.coverage_basis().to_string(),
                covered_roles: covered_roles.clone(),
                gaps: stats.gaps.clone(),
            };
            if excluded_by_total || excluded_by_gap {
                missing.push("reach_func".to_string());
                missing.push("reach_supp".to_string());
                if let Some((role, share)) = &max_gap {
                    why.push(format!(
                        "未覆盖角色 {role} 占目标能量 {:.1}%（≥ {:.1}%）：结构上到不了",
                        share * 100.0,
                        thresholds.role_floor * 100.0
                    ));
                }
                if excluded_by_total {
                    why.push(format!(
                        "结构覆盖 {:.4} < 下限 {:.4}",
                        stats.struct_reach, thresholds.struct_floor
                    ));
                }
                (cov, VerdictStatus::StructurallyExcluded)
            } else if spec.kind == OperatorKind::FunctionClass {
                missing.push("reach_func".to_string());
                missing.push("reach_supp".to_string());
                missing.push("matched_null".to_string());
                why.push(
                    "结构覆盖达标，但函数类最优拟合的 headroom 未测，不能判 covered".to_string(),
                );
                (cov, VerdictStatus::NeedsProbe)
            } else if let Some(cap) = &stats.capacity {
                missing.push("reach_func".to_string());
                missing.push("reach_supp".to_string());
                missing.push("rank_truncation_tax".to_string());
                if cap.value + 1e-12 < thresholds.capacity_floor {
                    why.push(format!(
                        "rank-{} 容量 {:.4} < 下限 {:.4}",
                        cap.r, cap.value, thresholds.capacity_floor
                    ));
                    (cov, VerdictStatus::CapacityLimited)
                } else if cap.value - cap.null_mean + 1e-12 < thresholds.capacity_null_gap {
                    why.push(format!(
                        "容量 {:.4} 与随机 {:.4} 的间隔 < {:.4}：不可辨识",
                        cap.value, cap.null_mean, thresholds.capacity_null_gap
                    ));
                    (cov, VerdictStatus::NotIdentifiable)
                } else if let Some(conflict) = stats
                    .path_conflict
                    .filter(|p| *p + 1e-12 < thresholds.path_conflict_floor)
                {
                    why.push(format!(
                        "路径冲突 {:.4} < 下限 {:.4}：loss 降与轨迹进冲突，交用户裁定",
                        conflict, thresholds.path_conflict_floor
                    ));
                    (cov, VerdictStatus::Pareto)
                } else {
                    missing.push("matched_null".to_string());
                    why.push(
                        "结构覆盖与容量达标，但缺匹配 null 与 reach_func/supp，不能判 covered"
                            .to_string(),
                    );
                    (cov, VerdictStatus::NeedsProbe)
                }
            } else {
                missing.push("reach_budget".to_string());
                why.push("容量未测或实测秩与算子预算不一致，无法判定预算内可达".to_string());
                (cov, VerdictStatus::NeedsProbe)
            }
        }
    };
    let target_field_roles: Vec<&str> = spec.target_roles.iter().map(|r| field_role(r)).collect();
    let total_role_energy: f64 = stats
        .role_energy
        .iter()
        .filter(|(role, _)| role.as_str() != "head" && role.as_str() != "norm")
        .map(|(_, energy)| *energy)
        .sum();
    let module_coverage: Vec<ModuleCoverage> = if spec.kind == OperatorKind::Support {
        Vec::new()
    } else {
        field
            .modules
            .iter()
            .filter_map(|m| {
                let energy = module_energy(m);
                if energy <= 0.0 {
                    return None;
                }
                Some(ModuleCoverage {
                    module: m.module.clone(),
                    role: m.role.clone(),
                    energy_share: if total_role_energy > 0.0 {
                        energy / total_role_energy
                    } else {
                        0.0
                    },
                    covered: target_field_roles.contains(&m.role.as_str()),
                })
            })
            .collect()
    };
    let assumptions = Assumptions {
        metric: "grad_rms_soft_ce".to_string(),
        rungs: vec!["R0".to_string()],
        rank: capacity.as_ref().map(|cap| cap.r).or(spec.measured_rank),
        struct_floor: thresholds.struct_floor,
        role_floor: thresholds.role_floor,
        capacity_floor: thresholds.capacity_floor,
        capacity_null_gap: thresholds.capacity_null_gap,
        path_conflict_floor: thresholds.path_conflict_floor,
        support_floor: thresholds.support_floor,
    };
    let confidence = match status {
        VerdictStatus::StructurallyExcluded => VerdictConfidence::High,
        VerdictStatus::CapacityLimited
        | VerdictStatus::NotIdentifiable
        | VerdictStatus::Pareto
        | VerdictStatus::SupportUnreachable => VerdictConfidence::Medium,
        VerdictStatus::Covered | VerdictStatus::NeedsProbe => VerdictConfidence::Low,
    };
    Ok(Verdict {
        schema: SCHEMA_VERDICT.to_string(),
        run: run.to_string(),
        operator: spec.id.to_string(),
        kind: spec.kind,
        reach,
        coverage,
        module_coverage,
        capacity,
        tax: None,
        path_conflict: stats.path_conflict,
        identifiability: Identifiability {
            band: None,
            status: "not_measured".to_string(),
        },
        verdict: status,
        confidence,
        evidence,
        missing_measurements: missing,
        assumptions,
        why,
        created_at: created_at.to_string(),
    })
}

#[cfg(test)]
mod tests;
