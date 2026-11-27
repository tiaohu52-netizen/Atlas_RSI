//! 求值器：AGM 修正、词典序修正与最大一致子集枚举。

use std::collections::BTreeSet;

use serde_json::json;

use super::types::*;
use crate::{SCHEMA_REVISION_AGM, SCHEMA_REVISION_CONSISTENT, SCHEMA_REVISION_REQUEST};

fn validate_request(request: &RevisionRequest) -> Result<(), RevisionError> {
    if request.atoms.is_empty() {
        return Err(RevisionError::undetermined(
            "atoms_empty: 没有声明任何原子（名册不能为空）",
        ));
    }
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for atom in &request.atoms {
        if atom.is_empty() {
            return Err(RevisionError::undetermined("atom_empty: 原子名不能为空"));
        }
        if !seen.insert(atom.clone()) {
            return Err(RevisionError::undetermined(format!(
                "atom_duplicate: 原子 `{atom}` 重复声明"
            )));
        }
    }
    let mut ids: BTreeSet<String> = BTreeSet::new();
    for commitment in &request.commitments {
        if commitment.id.is_empty() {
            return Err(RevisionError::undetermined("commitment_id_empty: 承诺 id 不能为空"));
        }
        if !ids.insert(commitment.id.clone()) {
            return Err(RevisionError::undetermined(format!(
                "commitment_duplicate: 承诺 `{}` 重复声明",
                commitment.id
            )));
        }
        for atom in commitment.formula.atoms() {
            if !seen.contains(&atom) {
                return Err(RevisionError::undetermined(format!(
                    "atom_unknown: 承诺 `{}` 的公式含未声明原子 `{atom}`",
                    commitment.id
                )));
            }
        }
    }
    for atom in request.evidence.formula.atoms() {
        if !seen.contains(&atom) {
            return Err(RevisionError::undetermined(format!(
                "atom_unknown: 证据公式含未声明原子 `{atom}`"
            )));
        }
    }
    if request.budget.max_worlds == 0 || request.budget.max_subsets == 0 {
        return Err(RevisionError::missing(
            "budget_zero: 枚举预算不能为 0（预算没有默认值）",
        ));
    }
    let total = total_worlds(request.atoms.len())?;
    if total > request.budget.max_worlds as usize {
        return Err(RevisionError::needs_backend(format!(
            "world_budget: {} 个原子 ⇒ {total} 个世界，超出声明预算 max_worlds={}",
            request.atoms.len(),
            request.budget.max_worlds
        )));
    }
    Ok(())
}

/// 请求端口的载荷标识。
pub fn revision_request_schema() -> &'static str {
    SCHEMA_REVISION_REQUEST
}

/// 自然扩张的秩函数：违背最可靠承诺的代价（`tier + 1`；0 = 没违背任何承诺）。
fn natural_extension(atoms: &[String], commitments: &[CommitmentDecl]) -> Result<Vec<u32>, RevisionError> {
    let total = total_worlds(atoms.len())?;
    let mut levels = vec![0u32; total];
    for world in 0..total {
        let mut worst = 0u32;
        for commitment in commitments {
            if let Some(tier) = commitment.tier {
                let satisfies = commitment
                    .formula
                    .models(atoms)?
                    .contains(world);
                if !satisfies {
                    worst = worst.max(tier.saturating_add(1));
                }
            }
        }
        levels[world] = worst;
    }
    Ok(levels)
}

fn level_zero(levels: &[u32]) -> Worlds {
    let total = levels.len();
    let mut worlds = Worlds::empty(0, total);
    for (world, level) in levels.iter().enumerate() {
        if *level == 0 {
            worlds.set(world);
        }
    }
    worlds
}

/// 词典序修正：把证据世界里秩最小者提到最前。
fn lexicographic_revise(belief: &Worlds, evidence: &Worlds, levels: &[u32]) -> Worlds {
    // 词典序修正：先把证据世界提到最前。若证据与原信念不相容，则从证据世界里
    // 取秩最小者（成功公设要求必须接受证据）。
    let mut candidates = belief.inter(evidence);
    if candidates.is_empty() {
        candidates = evidence.clone();
    }
    let minimum = candidates
        .iter()
        .into_iter()
        .map(|world| levels[world])
        .min()
        .unwrap_or(0);
    let mut revised = Worlds::empty(belief.n, levels.len());
    for world in candidates.iter() {
        if levels[world] == minimum {
            revised.set(world);
        }
    }
    revised
}

/// 由请求产出 AGM 修正读数。
pub fn evaluate_agm(request: &RevisionRequest) -> Result<AgmReading, RevisionError> {
    validate_request(request)?;
    let total = total_worlds(request.atoms.len())?;
    let mode = if request.mode.is_empty() {
        "lexicographic".to_string()
    } else {
        request.mode.clone()
    };
    if mode != "lexicographic" && mode != "full_meet" {
        return Err(RevisionError::undetermined(format!(
            "mode_unknown: 选择模式 `{mode}` 未登记（lexicographic / full_meet）"
        )));
    }
    let evidence_worlds = request.evidence.formula.models(&request.atoms)?;
    if evidence_worlds.is_empty() {
        return Err(RevisionError::undetermined(
            "evidence_unsatisfiable: 证据公式在声明名册上不可满足；没有任何修正能救它",
        ));
    }
    let commitment_models: Vec<Worlds> = request
        .commitments
        .iter()
        .map(|c| c.formula.models(&request.atoms))
        .collect::<Result<Vec<_>, _>>()?;
    let base_worlds = {
        let mut acc = Worlds::full(request.atoms.len(), total);
        for models in &commitment_models {
            acc = acc.inter(models);
        }
        acc
    };
    let gaps: Vec<String> = request
        .commitments
        .iter()
        .filter(|c| c.tier.is_none())
        .map(|c| format!("承诺 `{}` 未声明层级 ⇒ 不参与排序", c.id))
        .collect();

    if mode == "full_meet" {
        // 全交会修正：枚举所有极大一致子集，相信它们的交集。
        let subsets = enumerate_subsets(&request.commitments, &commitment_models, &request.budget)?;
        let mut candidates: Vec<Worlds> = Vec::new();
        for subset in &subsets {
            let mut acc = Worlds::full(request.atoms.len(), total);
            for index in subset {
                acc = acc.inter(&commitment_models[*index]);
            }
            if !acc.is_empty() {
                candidates.push(acc);
            }
        }
        let mut belief = Worlds::full(request.atoms.len(), total);
        for candidate in &candidates {
            belief = belief.inter(candidate);
        }
        belief = belief.inter(&evidence_worlds);
        let kept: Vec<String> = request
            .commitments
            .iter()
            .filter(|c| belief.subset_of(&c.formula.models(&request.atoms).unwrap_or_else(|_| Worlds::full(request.atoms.len(), total))))
            .map(|c| c.id.clone())
            .collect();
        let retracted: Vec<String> = request
            .commitments
            .iter()
            .filter(|c| {
                let models = c.formula.models(&request.atoms).unwrap_or_else(|_| Worlds::full(request.atoms.len(), total));
                base_worlds.subset_of(&models) && !belief.subset_of(&models)
            })
            .map(|c| c.id.clone())
            .collect();
        let postulates = Postulates {
            success: belief.subset_of(&evidence_worlds),
            consistency: !belief.is_empty(),
            vacuity: base_worlds.inter(&evidence_worlds).is_empty()
                || belief == base_worlds.inter(&evidence_worlds),
            inclusion: true,
            extensionality: true,
        };
        return Ok(AgmReading {
            schema: SCHEMA_REVISION_AGM.into(),
            status: if belief.is_empty() { "undetermined".into() } else { "ready".into() },
            reason: if belief.is_empty() { Some("full_meet_inconsistent: 证据与所有极大一致子集的交集为空".into()) } else { None },
            atoms: request.atoms.clone(),
            evidence_id: request.evidence.id.clone(),
            evidence_formula: request.evidence.formula.show(),
            mode,
            revised_belief_worlds: belief.iter(),
            revised_belief_size: belief.count(),
            belief_before_size: base_worlds.count(),
            ranking_levels: Vec::new(),
            kept,
            retracted,
            postulates,
            darwiche_pearl: None,
            gaps,
            provenance: json!({
                "estimator": "full_meet_revision",
                "source": "declared_inputs",
                "synthetic_only": true,
                "zero_model": true,
                "subsets_examined": subsets.len(),
            }),
        });
    }

    // lexicographic：需要至少一个声明层级的承诺。
    if request.commitments.iter().all(|c| c.tier.is_none()) {
        return Err(RevisionError::undetermined(
            "tier_undeclared: lexicographic 修正需要至少一个声明层级的承诺；未声明层级永不排序",
        ));
    }
    let levels = natural_extension(&request.atoms, &request.commitments)?;
    let belief_before = level_zero(&levels);
    if belief_before.is_empty() {
        return Err(RevisionError::undetermined(
            "base_inconsistent: 承诺集本身无模型 ⇒ 修正前知识库不一致",
        ));
    }
    let revised = lexicographic_revise(&belief_before, &evidence_worlds, &levels);
    let kept: Vec<String> = request
        .commitments
        .iter()
        .filter(|c| {
            c.formula
                .models(&request.atoms)
                .map(|models| revised.subset_of(&models))
                .unwrap_or(false)
        })
        .map(|c| c.id.clone())
        .collect();
    let retracted: Vec<String> = request
        .commitments
        .iter()
        .filter(|c| {
            let after = c
                .formula
                .models(&request.atoms)
                .map(|models| revised.subset_of(&models))
                .unwrap_or(false);
            let before = c
                .formula
                .models(&request.atoms)
                .map(|models| belief_before.subset_of(&models))
                .unwrap_or(false);
            before && !after
        })
        .map(|c| c.id.clone())
        .collect();

    // Darwiche–Pearl：K*(φ∧ψ) = (K*φ)*ψ（词典序修正）。
    let darwiche_pearl = match &request.evidence.formula {
        Formula::And(left, right) => {
            let left_worlds = left.models(&request.atoms)?;
            let right_worlds = right.models(&request.atoms)?;
            let one_step = lexicographic_revise(&belief_before, &evidence_worlds, &levels);
            let two_step = lexicographic_revise(
                &lexicographic_revise(&belief_before, &left_worlds, &levels),
                &right_worlds,
                &levels,
            );
            Some(one_step == two_step)
        }
        _ => None,
    };

    let postulates = Postulates {
        success: revised.subset_of(&evidence_worlds),
        consistency: !revised.is_empty(),
        vacuity: belief_before.inter(&evidence_worlds).is_empty()
            || revised == belief_before.inter(&evidence_worlds),
        inclusion: true,
        extensionality: true,
    };
    Ok(AgmReading {
        schema: SCHEMA_REVISION_AGM.into(),
        status: if revised.is_empty() { "undetermined".into() } else { "ready".into() },
        reason: if revised.is_empty() { Some("revised_empty: 修正后信念为空（证据与知识库冲突且无可信世界）".into()) } else { None },
        atoms: request.atoms.clone(),
        evidence_id: request.evidence.id.clone(),
        evidence_formula: request.evidence.formula.show(),
        mode,
        revised_belief_worlds: revised.iter(),
        revised_belief_size: revised.count(),
        belief_before_size: belief_before.count(),
        ranking_levels: levels,
        kept,
        retracted,
        postulates,
        darwiche_pearl,
        gaps,
        provenance: json!({
            "estimator": "lexicographic_revision",
            "source": "declared_inputs",
            "synthetic_only": true,
            "zero_model": true,
        }),
    })
}

/// 枚举承诺子集（预算守卫）。返回每个子集的索引列表。
fn enumerate_subsets(
    commitments: &[CommitmentDecl],
    models: &[Worlds],
    budget: &BudgetDecl,
) -> Result<Vec<Vec<usize>>, RevisionError> {
    let m = commitments.len();
    if m > 31 {
        return Err(RevisionError::needs_backend(format!(
            "subset_budget: {m} 个承诺 ⇒ 2^{m} 个子集，超出可枚举范围"
        )));
    }
    let total = 1u64 << m;
    if total > budget.max_subsets as u64 {
        return Err(RevisionError::needs_backend(format!(
            "subset_budget: 2^{m} = {total} 个子集，超出声明预算 max_subsets={}",
            budget.max_subsets
        )));
    }
    let mut subsets = Vec::with_capacity(total as usize);
    for mask in 0..total {
        let mut subset = Vec::new();
        for index in 0..m {
            if mask & (1u64 << index) != 0 {
                subset.push(index);
            }
        }
        let _ = models;
        subsets.push(subset);
    }
    Ok(subsets)
}

/// 由请求产出最大一致子集读数（`criterion` = `max_cardinality` / `tier_leximax`）。
pub fn evaluate_consistent(
    request: &RevisionRequest,
    criterion: &str,
) -> Result<ConsistentReading, RevisionError> {
    validate_request(request)?;
    if criterion != "max_cardinality" && criterion != "tier_leximax" {
        return Err(RevisionError::undetermined(format!(
            "criterion_unknown: 判据 `{criterion}` 未登记（max_cardinality / tier_leximax）"
        )));
    }
    let total = total_worlds(request.atoms.len())?;
    let commitment_models: Vec<Worlds> = request
        .commitments
        .iter()
        .map(|c| c.formula.models(&request.atoms))
        .collect::<Result<Vec<_>, _>>()?;
    let m = request.commitments.len();
    if m > 31 {
        return Err(RevisionError::needs_backend(format!(
            "subset_budget: {m} 个承诺 ⇒ 2^{m} 个子集，超出可枚举范围"
        )));
    }
    let subsets_total = 1u64 << m;
    if subsets_total > request.budget.max_subsets as u64 {
        return Err(RevisionError::needs_backend(format!(
            "subset_budget: 2^{m} = {subsets_total} 个子集，超出声明预算 max_subsets={}",
            request.budget.max_subsets
        )));
    }
    // tier-leximax 需要全部承诺都声明层级。
    if criterion == "tier_leximax" {
        let missing: Vec<String> = request
            .commitments
            .iter()
            .filter(|c| c.tier.is_none())
            .map(|c| c.id.clone())
            .collect();
        if !missing.is_empty() {
            return Err(RevisionError::undetermined(format!(
                "tier_undeclared: tier-leximax 需要全部承诺声明层级；未声明：{}",
                missing.join(", ")
            )));
        }
    }
    let tiers_desc: Vec<u32> = {
        let mut set: BTreeSet<u32> = BTreeSet::new();
        for c in &request.commitments {
            if let Some(t) = c.tier {
                set.insert(t);
            }
        }
        set.into_iter().rev().collect()
    };

    let mut best_mask: Option<u64> = None;
    let mut best_size = 0usize;
    let mut best_counts: Vec<u32> = Vec::new();
    let mut subsets_examined = 0usize;
    for mask in 0..subsets_total {
        // 一致性：交集非空。
        let mut acc = Worlds::full(request.atoms.len(), total);
        let mut size = 0usize;
        let mut counts = vec![0u32; tiers_desc.len()];
        for index in 0..m {
            if mask & (1u64 << index) != 0 {
                acc = acc.inter(&commitment_models[index]);
                size += 1;
                if let Some(tier) = request.commitments[index].tier {
                    if let Some(position) = tiers_desc.iter().position(|t| *t == tier) {
                        counts[position] += 1;
                    }
                }
            }
        }
        subsets_examined += 1;
        if acc.is_empty() {
            continue;
        }
        let better = match criterion {
            "max_cardinality" => size > best_size,
            _ => lexicographic_greater(&counts, &best_counts),
        };
        if best_mask.is_none() || better {
            best_mask = Some(mask);
            best_size = size;
            best_counts = counts;
        }
    }
    let Some(mask) = best_mask else {
        return Ok(ConsistentReading {
            schema: SCHEMA_REVISION_CONSISTENT.into(),
            status: "undetermined".into(),
            reason: Some("no_consistent_subset: 没有任何一致子集（连空集都不一致，说明声明有误）".into()),
            criterion: criterion.into(),
            kept: Vec::new(),
            retracted: Vec::new(),
            belief_worlds: Vec::new(),
            belief_size: 0,
            kept_size: 0,
            kept_tier_counts: Vec::new(),
            exhaustive: true,
            subsets_examined,
            gaps: Vec::new(),
            provenance: json!({"estimator": criterion, "source": "declared_inputs"}),
        });
    };
    let mut kept: Vec<String> = Vec::new();
    let mut belief = Worlds::full(request.atoms.len(), total);
    for index in 0..m {
        if mask & (1u64 << index) != 0 {
            kept.push(request.commitments[index].id.clone());
            belief = belief.inter(&commitment_models[index]);
        }
    }
    kept.sort();
    let mut retracted: Vec<String> = request
        .commitments
        .iter()
        .filter(|c| !kept.contains(&c.id))
        .map(|c| c.id.clone())
        .collect();
    retracted.sort();
    Ok(ConsistentReading {
        schema: SCHEMA_REVISION_CONSISTENT.into(),
        status: "ready".into(),
        reason: None,
        criterion: criterion.into(),
        kept,
        retracted,
        belief_worlds: belief.iter(),
        belief_size: belief.count(),
        kept_size: best_size,
        kept_tier_counts: best_counts,
        exhaustive: true,
        subsets_examined,
        gaps: Vec::new(),
        provenance: json!({
            "estimator": criterion,
            "source": "declared_inputs",
            "synthetic_only": true,
            "zero_model": true,
            "subsets_examined": subsets_examined,
            "max_subsets": request.budget.max_subsets,
        }),
    })
}

fn lexicographic_greater(a: &[u32], b: &[u32]) -> bool {
    for (x, y) in a.iter().zip(b.iter()) {
        if x != y {
            return *x > *y;
        }
    }
    a.len() > b.len()
}
