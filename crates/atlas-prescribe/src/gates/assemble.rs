//! 把候选与诚实字段组装成 `atlas.training_plan/1`。
//!
//! 推荐只从 `identifiable` 且效应为正的候选里选；硬失败的方法留在
//! `candidates` 里说明原因，不进入备选。缺测项与覆盖缺口分开记录：
//! 前者是「要补什么」，后者是「目标档位本身没测到」。

use crate::plan::{
    ArtifactRef, BaseRef, Budget, Candidate, CandidateStatus, Confidence, CorpusRef, EvidenceLevel,
    Honesty, Objective, PlanMeta, Provenance, Recommendation, References, TrainingPlan,
    SCHEMA_TRAINING_PLAN,
};
use crate::profile::SCHEMA_CORPUS_PROFILE;

use super::projection::ProjectionCheck;
use super::ScreenInput;

pub(crate) fn plan(
    input: ScreenInput<'_>,
    coverage_gap: f64,
    candidates: Vec<Candidate>,
    projection: Option<ProjectionCheck>,
) -> TrainingPlan {
    let ScreenInput {
        probe,
        objective,
        created_at,
        receipts,
        ideal,
        ideal_traj,
        ..
    } = input;

    // ---- 推荐：只从 identifiable 且效应为正的候选里选 ----
    let projection_blocked = projection.as_ref().is_some_and(|check| check.blocks);
    let mut identifiable_positive: Vec<&Candidate> = candidates
        .iter()
        .filter(|c| c.confidence == Confidence::Identifiable && c.selection_gain.effect > 0.0)
        .collect();
    identifiable_positive.sort_by(|a, b| {
        b.selection_gain
            .effect
            .partial_cmp(&a.selection_gain.effect)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let not_identifiable: Vec<String> = candidates
        .iter()
        .filter(|c| {
            c.status == CandidateStatus::Eligible && c.confidence != Confidence::Identifiable
        })
        .map(|c| c.method.clone())
        .collect();

    // Pareto：效应与可达率两个轴上互不支配的候选构成前沿。
    // 前沿多于一个 ⇒ 不替用户做价值判断，不出单一推荐（设计 §5.5）。
    let front = pareto_front(&identifiable_positive);
    let pareto = !projection_blocked && front.len() > 1;
    let recommended = if pareto || projection_blocked {
        None
    } else {
        identifiable_positive.first().map(|c| c.method.clone())
    };
    let mut alternatives: Vec<String> = if projection_blocked {
        Vec::new()
    } else if pareto {
        front.iter().map(|c| c.method.clone()).collect()
    } else {
        candidates
            .iter()
            .filter(|c| {
                c.status == CandidateStatus::Eligible && Some(&c.method) != recommended.as_ref()
            })
            .map(|c| c.method.clone())
            .collect()
    };
    alternatives.sort();

    let mut why = Vec::new();
    if projection_blocked {
        if let Some(check) = &projection {
            why.push(format!("投影解禁止推荐：{}", check.reasons.join("；")));
        }
    } else if pareto {
        why.push(format!(
            "{} 个可辨识候选在效应/可达率上互不支配，按设计交用户裁定",
            front.len()
        ));
    } else if let Some(m) = &recommended {
        why.push(format!("{m} 的可辨识效应为正"));
    } else {
        why.push("没有候选的效应同时越过零假设带且区间不跨 0".to_string());
    }
    if let Some(check) = &projection {
        if !check.blocks {
            why.push(format!(
                "投影解结构覆盖通过（{}），仍只到 structural_only",
                check.assessment.basis
            ));
        }
    }
    if coverage_gap > 0.0 {
        why.push(format!(
            "目标档位有 {:.0}% 未测（R3/R4），剖面结论只覆盖已测档",
            coverage_gap * 100.0
        ));
    }
    let mut missing: Vec<String> = objective
        .target_rungs
        .iter()
        .filter(|r| !super::MEASURED_RUNGS.contains(&r.as_str()))
        .map(|r| format!("rung:{r}"))
        .collect();
    // R3/R4 是 M1 的已知缺口：即使不在目标里，也必须出现在诚实字段中。
    missing.extend(super::UNMEASURED_RUNGS.iter().map(|r| format!("rung:{r}")));
    for (role, operator_missing) in [
        ("ssm-like", "method_candidate:ssm"),
        ("embed-like", "method_candidate:embed"),
    ] {
        let gap = candidates
            .iter()
            .filter_map(|c| c.reachability.gaps.get(role))
            .next()
            .copied();
        if let Some(share) = gap {
            missing.push(operator_missing.to_string());
            why.push(format!(
                "标准低秩目标到不了 {role} 层（占 t=0 目标能量 {:.1}%），五闸门没有对应方法候选（投影解中的算子另行评估）",
                share * 100.0
            ));
        }
    }
    if ideal.is_none() {
        missing.push("ideal_model".to_string());
    }
    if ideal_traj.is_none() {
        missing.push("ideal_traj".to_string());
    }
    missing.extend([
        "ngram_matched_null".to_string(),
        "lr_curvature".to_string(),
        "steps_headroom".to_string(),
        "delta_adapter_separate_probe".to_string(),
        "delta_delta_joint".to_string(),
    ]);
    if projection.is_none() {
        missing.push("projection_field".to_string());
    }
    if let Some(check) = &projection {
        missing.extend(check.missing.iter().cloned());
    }
    missing.sort();
    missing.dedup();

    let mut plan = TrainingPlan {
        schema: SCHEMA_TRAINING_PLAN.to_string(),
        meta: PlanMeta {
            created_at,
            evidence_level: EvidenceLevel::Corpus,
            atlas_version: env!("CARGO_PKG_VERSION").to_string(),
        },
        base: BaseRef {
            id: probe.model.id.clone(),
            weight_hash: probe.model.weight_hash.clone(),
            declaration: probe.model.declaration_hash.clone(),
        },
        corpus: CorpusRef {
            id: probe.corpus.id.clone(),
            chapters: probe.corpus.n_chapters,
            fingerprint: probe.corpus.fingerprint.clone(),
            profile: SCHEMA_CORPUS_PROFILE.to_string(),
        },
        objective: Objective {
            budget: Budget {
                vram_gib: objective.budget.vram_gib,
                minutes: objective.budget.minutes,
            },
            ..objective.clone()
        },
        references: References {
            ideal_model: match ideal {
                Some(ideal) => ArtifactRef {
                    artifact: crate::ideal::SCHEMA_IDEAL.to_string(),
                    ceiling_approx: match (
                        ideal.class.status == "available",
                        ideal.absolute.status == "available",
                    ) {
                        (true, true) => "linearized+empirical_ngram".to_string(),
                        (true, false) => "linearized".to_string(),
                        (false, true) => "empirical_ngram".to_string(),
                        (false, false) => "none".to_string(),
                    },
                    status: ideal.absolute.status.clone(),
                    note: Some(format!(
                        "absolute=empirical_ngram nll={:.4} nats/token bpc={} status={}; class={}; normalizer={}; digest={}",
                        ideal.absolute.nll_per_token,
                        ideal
                            .absolute
                            .bpc
                            .map(|v| format!("{v:.4}"))
                            .unwrap_or_else(|| "null".to_string()),
                        ideal.absolute.status,
                        if ideal.class.status == "available" {
                            format!(
                                "linearized nll={:.4}",
                                ideal.class.class_nll.unwrap_or(f64::NAN)
                            )
                        } else {
                            "coverage_gap".to_string()
                        },
                        ideal.deviance.normalizer,
                        ideal.digest
                    )),
                },
                None => ArtifactRef {
                    artifact: crate::ideal::SCHEMA_IDEAL.to_string(),
                    ceiling_approx: "empirical_ngram".to_string(),
                    status: "coverage_gap".to_string(),
                    note: Some("M1 只构造 n-gram 经验上限，未构造分布级理想模型".to_string()),
                },
            },
            ideal_traj: match ideal_traj {
                Some(traj) => ArtifactRef {
                    artifact: crate::ideal_traj::SCHEMA_IDEAL_TRAJ.to_string(),
                    ceiling_approx: "empirical_acceptable_set".to_string(),
                    status: traj.acceptable.status.clone(),
                    note: Some(format!(
                        "C: n={} mean_set={:.2} support={:.4} oov={:.4}; rungs={}; digest={}",
                        traj.acceptable.n_positions,
                        traj.acceptable.mean_set_size,
                        traj.acceptable.context_support_rate,
                        traj.acceptable.oov_target_rate,
                        traj
                            .rungs
                            .iter()
                            .map(|rung| format!("{}:{}", rung.rung, rung.status))
                            .collect::<Vec<_>>()
                            .join(","),
                        traj.digest
                    )),
                },
                None => ArtifactRef {
                    artifact: crate::ideal_traj::SCHEMA_IDEAL_TRAJ.to_string(),
                    ceiling_approx: "none".to_string(),
                    status: "coverage_gap".to_string(),
                    note: Some("未提供零训练理想轨迹：R0/R1/R2/R5 与档位校准缺失".to_string()),
                },
            },
            manifest: ArtifactRef {
                artifact: "atlas.freeze/1".to_string(),
                ceiling_approx: "none".to_string(),
                status: "coverage_gap".to_string(),
                note: Some("M1 用 probe/profile 回执代替冻结 manifest".to_string()),
            },
        },
        projection: projection.as_ref().map(|check| check.assessment.clone()),
        candidates,
        recommendation: Recommendation {
            method: recommended,
            why,
            alternatives,
            pareto,
            not_identifiable,
            missing_measurements: missing.clone(),
        },
        authority: crate::plan::default_authority(),
        honesty: Honesty {
            limitations: vec![
                "低秩 headroom 是 t=0 梯度子空间的 HVP 曲率线性化估计，不是类上限真值".to_string(),
                "跨 tokenizer 只用 bits-per-char 锚，token 级距离不可直接比".to_string(),
                "分档剖面是任务需求先验，不是训练后实测 Δ".to_string(),
                match (ideal.is_some(), ideal_traj.is_some()) {
                    (true, true) => "ideal_model 与 ideal_traj 已接入（绝对/类内上限 + 零训练 C + R0/R1/R2/R5 校准）；轨迹时间序列 D_traj,r(t)/ρ/κ 仍未测".to_string(),
                    (true, false) => "ideal_model 已接入（n-gram 绝对上限 + 线性化类内上限）；ideal_traj 未提供".to_string(),
                    (false, true) => "ideal_traj 已接入（零训练 C + R0/R1/R2/R5 校准，R3/R4 显式缺失）；ideal_model 未提供".to_string(),
                    (false, false) => "M1 未构造 ideal_model / ideal_traj 的完整滤链".to_string(),
                },
                "delta adapter 与 LoRA 同属低秩可加算子，M1 共用测量，未单独建候选".to_string(),
                "M1 的 Pareto 只比较效应与可达率两个轴，未使用完整分档剖面".to_string(),
                "null 是 t=0 梯度空间的随机低秩子空间 + 实验矩阵 seed 噪声，不是同预算训练的随机 realization".to_string(),
                match &projection {
                    Some(check) => format!(
                        "screen 只消费投影解的结构状态（{}）；候选方法排序仍来自 probe 五闸门，二者尚未统一为单一算子目标",
                        check.assessment.basis
                    ),
                    None => "未提供投影解：screen 只做 probe/profile 五闸门，逐模块覆盖未参与判定".to_string(),
                },
        "lora 的 task_region 是 t=0 目标梯度能量的覆盖比例（不是参数质量）；embed/ssm 目标能量以 gaps 落盘，不会补成 1.0".to_string(),
                "null 中心点 q50 用 seeds 均值近似，未取经验中位数".to_string(),
            ],
            missing_measurements: missing,
            coverage_gap,
        },
        provenance: Provenance {
            probe_batches: probe.gradient.n_batches,
            seeds: probe.gradient.null_seeds,
            receipts,
            digest: String::new(),
        },
    };
    plan.provenance.digest = crate::plan::content_digest(&plan);
    plan
}

/// `a` 在「效应、可达率」两轴上不劣于 `b`，且至少一轴严格更优。
fn dominates(a: &Candidate, b: &Candidate) -> bool {
    let (ae, ar) = (a.selection_gain.effect, a.reachability.task_region);
    let (be, br) = (b.selection_gain.effect, b.reachability.task_region);
    ae >= be && ar >= br && (ae > be || ar > br)
}

/// 非支配集：不被任何其他候选支配。
fn pareto_front<'a>(xs: &[&'a Candidate]) -> Vec<&'a Candidate> {
    let mut front: Vec<&'a Candidate> = xs
        .iter()
        .copied()
        .filter(|a| !xs.iter().any(|b| !std::ptr::eq(*a, *b) && dominates(b, a)))
        .collect();
    front.sort_by(|a, b| {
        b.selection_gain
            .effect
            .partial_cmp(&a.selection_gain.effect)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    front
}

#[cfg(test)]
mod tests;
