//! Recover the measured panel and the intervention grid from their declarations.

use super::{is_sha, panel};
use atlas_core::cooperative_edit::{CaseRole, CaseSplit, CooperativeStudy, EditRegion};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

fn overlaps(a: &EditRegion, b: &EditRegion) -> bool {
    a.parameter == b.parameter
        && a.rows[0] < b.rows[1]
        && b.rows[0] < a.rows[1]
        && a.cols[0] < b.cols[1]
        && b.cols[0] < a.cols[1]
}

fn interventions(report: &Value, study: &CooperativeStudy) -> Result<usize, String> {
    let search = &study.search;
    let scales: BTreeSet<_> = search
        .scales
        .iter()
        .map(|&s| if s == 0. { 0 } else { s.to_bits() })
        .collect();
    if search.scales.is_empty()
        || scales.len() != search.scales.len()
        || !search.scales.iter().all(|s| s.is_finite())
        || search.rank == 0
        || !(0.0..1.0).contains(&search.relative_cutoff)
        || search.max_order == 0
        || search.max_order > study.regions.len()
        || search
            .direction_operation
            .as_ref()
            .is_some_and(|s| s.trim().is_empty())
    {
        return Err("invalid declared search controls".into());
    }
    let mut elements = 0usize;
    let mut names = BTreeSet::new();
    for (i, r) in study.regions.iter().enumerate() {
        let area = r.rows[1]
            .checked_sub(r.rows[0])
            .and_then(|n| n.checked_mul(r.cols[1].checked_sub(r.cols[0])?))
            .filter(|n| *n > 0)
            .ok_or("invalid or unrepresentable declared rectangle")?;
        elements = elements
            .checked_add(area)
            .ok_or("sum of rectangle sizes overflowed")?;
        if r.id.trim().is_empty()
            || r.parameter.trim().is_empty()
            || !names.insert(&r.id)
            || study.regions[..i].iter().any(|prev| overlaps(prev, r))
        {
            return Err("unnamed, duplicate, or physically overlapping region declaration".into());
        }
    }
    if report["counters"]["editable_elements"].as_u64() != Some(elements as u64)
        || elements > study.budget.max_elements
    {
        return Err("editable element count differs from the declared rectangles".into());
    }
    // Count C(n,k) without enumerating all subsets or allocating from an untrusted budget.
    let (mut combinations, mut total) = (1u128, 0u128);
    for order in 1..=search.max_order {
        combinations = combinations
            .checked_mul((study.regions.len() + 1 - order) as u128)
            .ok_or("candidate count overflow")?
            / order as u128;
        total = total
            .checked_add(
                combinations
                    .checked_mul(scales.len() as u128)
                    .ok_or("candidate count overflow")?,
            )
            .ok_or("candidate count overflow")?;
        if total > study.budget.max_candidates as u128 {
            return Err("declared search exceeds its candidate budget".into());
        }
    }
    if report["candidates"].as_object().map(|m| m.len() as u128) != Some(total) {
        return Err(
            "observed candidates do not exhaust the declared region subsets and scales".into(),
        );
    }
    Ok(total as usize)
}

// One node per distinct token prefix; the same parent and next token is one causal edge.
fn child(nodes: &mut BTreeMap<(usize, u64), usize>, parent: usize, token: u64) -> usize {
    let fresh = nodes.len() + 1;
    *nodes.entry((parent, token)).or_insert(fresh)
}

fn probability_weights(weights: &[f64], paths: usize) -> bool {
    if weights.len() != paths || weights.iter().any(|w| !w.is_finite() || *w < 0.) {
        return false;
    }
    let (mut sum, mut error) = (0.0_f64, 0.0_f64);
    for &weight in weights {
        let next = sum + weight;
        error += if sum >= weight {
            (sum - next) + weight
        } else {
            (weight - next) + sum
        };
        sum = next;
    }
    (sum + error - 1.).abs() <= f64::EPSILON
}

pub(super) fn verify(report: &Value, study: &CooperativeStudy) -> Result<(), String> {
    if study.id.trim().is_empty()
        || study.source.trim().is_empty()
        || study.lineage.as_ref().is_some_and(|s| s.trim().is_empty())
    {
        return Err("missing study identity".into());
    }
    let src = &report["provenance"];
    if !src["generation_prefix"].as_str().is_some_and(is_sha)
        || !matches!(
            src["weight_digest_kind"].as_str(),
            Some("adapter_fingerprint" | "torch_state_sha256")
        )
    {
        return Err("missing generation prefix or model fingerprint kind".into());
    }
    if (study.references.is_some() && src["weight_digest_kind"] != "torch_state_sha256")
        || (src["weight_digest_kind"] == "torch_state_sha256"
            && ![&src["base_model_digest"], &src["weight_chain"]]
                .iter()
                .all(|s| s.as_str().is_some_and(is_sha)))
    {
        return Err("reference-bound study lacks full model identity".into());
    }
    let candidates = interventions(report, study)?;
    let mut nodes = BTreeMap::new();
    let mut edge_split = BTreeMap::new();
    let mut names = BTreeSet::new();
    let mut roles = [[false; 2]; 3];
    let mut prefixes: [BTreeSet<usize>; 4] = Default::default(); // fit, validation, audit, fit goals
    let mut naive = [0u128; 4]; // prefix applications without sharing
    let mut fit_count = 0;
    for case in &study.cases {
        let split = match case.split {
            CaseSplit::Fit => 0,
            CaseSplit::Validation => 1,
            CaseSplit::Audit => 2,
        };
        let goal = case.role == CaseRole::Goal;
        roles[split][usize::from(goal)] = true;
        if !names.insert(&case.id)
            || case.id.trim().is_empty()
            || case.group.trim().is_empty()
            || !case.weight.is_finite()
            || case.weight <= 0.
        {
            return Err("invalid or duplicate research case".into());
        }
        let prefix = case
            .input_ids
            .get(..=case.position)
            .ok_or("conditioning position outside input")?;
        let mut ordered: Vec<_> = case.accepted.iter().map(Vec::as_slice).collect();
        ordered.sort_unstable();
        if ordered.is_empty()
            || ordered[0].is_empty()
            || ordered.windows(2).any(|pair| pair[1].starts_with(pair[0]))
            || case
                .reference_weights
                .as_ref()
                .is_some_and(|w| !probability_weights(w, ordered.len()))
        {
            return Err(format!(
                "{}: invalid accepted trajectories or reference distribution",
                case.id
            ));
        }
        let root = prefix
            .iter()
            .fold(0, |node, &tok| child(&mut nodes, node, tok));
        for path in &case.accepted {
            naive[split] += path.len() as u128;
            if split == 0 && goal {
                naive[3] += path.len() as u128;
            }
            let mut node = root;
            for &tok in path {
                prefixes[split].insert(node);
                if split == 0 && goal {
                    prefixes[3].insert(node);
                }
                node = child(&mut nodes, node, tok);
                if edge_split
                    .insert(node, split)
                    .is_some_and(|old| old != split)
                {
                    return Err("teacher-forced edge shared between splits".into());
                }
            }
        }
        if split == 0 {
            fit_count += 1;
            panel::observed_loss(&report["observations"]["fit"]["base"][&case.id], case)?;
        }
    }
    if roles[0] != [true, true] || roles[1] != [true, true] || roles[2][0] != roles[2][1] {
        return Err("each measured partition requires goals and retained controls".into());
    }
    if report["observations"]["fit"]["base"]
        .as_object()
        .map(|m| m.len())
        != Some(fit_count)
    {
        return Err("fit baseline coverage differs from declared cases".into());
    }
    let n = prefixes.map(|p| p.len() as u128);
    let val_trials = 1 + candidates as u128;
    let exercised_audit = if report["audit"].is_null() { 0 } else { 2 };
    let forwards = n[0] + n[3] + val_trials * n[1] + exercised_audit * n[2];
    let planned = n[0] + n[3] + val_trials * n[1] + 2 * n[2];
    let shared =
        naive[0] + naive[3] + val_trials * naive[1] + exercised_audit * naive[2] - forwards;
    let counters = &report["counters"];
    if src["planned_forwards_upper_bound"].as_u64().map(u128::from) != Some(planned)
        || planned > study.budget.max_forwards as u128
        || counters["forwards"].as_u64().map(u128::from) != Some(forwards)
        || counters["shared_prefixes"].as_u64().map(u128::from) != Some(shared)
        || !counters["backwards"]
            .as_u64()
            .is_some_and(|calls| calls > 0 && u128::from(calls) <= n[3])
        || n[3] > study.budget.max_backwards as u128
    {
        return Err(
            "forward, backward, or shared-prefix counts disagree with the declared panels".into(),
        );
    }
    Ok(())
}
