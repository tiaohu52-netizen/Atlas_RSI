//! Replay the built-in direction; bind extension output to its actual guarded invocation.
use super::is_sha;
use atlas_assembly_contract::TypedValue;
use atlas_core::cooperative_edit::{CaseRole, CaseSplit, CooperativeStudy, EditRegion};
use atlas_recursion::rsi::cooperative_edit::{
    direction, Direction, DirectionRequest, DirectionStatus, SCHEMA_DIRECTION,
    SCHEMA_DIRECTION_REQUEST,
};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

fn typed_digest(schema: &str, value: &Value) -> Result<String, String> {
    atlas_capability::cooperation::digest(&TypedValue {
        schema: schema.into(),
        value: value.clone(),
    })
}

/// Check each acquired hidden row is attributed to its complete fit-retain prefix and its
/// invocation on that prefix. Two observations at equal positions can have different prefixes.
fn sources(value: &Value, study: &CooperativeStudy, nrows: usize) -> Result<(), String> {
    let records = value.as_array().ok_or("missing anchor source rows")?;
    if records.len() != nrows {
        return Err("hidden row and source counts differ".into());
    }
    let mut groups: BTreeMap<&[u64], Vec<&str>> = BTreeMap::new();
    for case in study
        .cases
        .iter()
        .filter(|c| c.split == CaseSplit::Fit && c.role == CaseRole::Retain)
    {
        let prefix = case
            .input_ids
            .get(..=case.position)
            .ok_or("fit anchor position outside its input")?;
        groups.entry(prefix).or_default().push(case.id.as_str());
    }
    let mut counts: BTreeMap<Vec<&str>, u64> = BTreeMap::new();
    let positions: BTreeMap<Vec<&str>, usize> = groups
        .iter()
        .map(|(p, ids)| (ids.clone(), p.len() - 1))
        .collect();
    for record in records {
        let cases = record["cases"]
            .as_array()
            .ok_or("missing hidden source case IDs")?
            .iter()
            .map(|id| id.as_str().ok_or("invalid hidden source case ID"))
            .collect::<Result<Vec<_>, _>>()?;
        let position = positions
            .get(&cases)
            .ok_or("hidden row has unknown, incomplete or non-fit source cases")?;
        let next = counts.entry(cases).or_default();
        *next += 1;
        if record["position"].as_u64() != Some(*position as u64)
            || record["invocation"].as_u64() != Some(*next)
        {
            return Err("hidden row position or module invocation is inconsistent".into());
        }
    }
    if counts.len() != groups.len() {
        return Err("missing fit-retain prefix in hidden source rows".into());
    }
    Ok(())
}

fn replay_one(row: &Value, r: &EditRegion, study: &CooperativeStudy) -> Result<(), String> {
    let expected = study
        .search
        .direction_operation
        .as_deref()
        .unwrap_or("recursion.edit_direction");
    let raw_req = &row["request"];
    let raw_out = &row["result"];
    let producer = &row["producer_provenance"];
    let req: DirectionRequest =
        serde_json::from_value(raw_req.clone()).map_err(|e| e.to_string())?;
    let out: Direction = serde_json::from_value(raw_out.clone()).map_err(|e| e.to_string())?;
    let [height, width] = [
        r.rows[1].checked_sub(r.rows[0]),
        r.cols[1].checked_sub(r.cols[0]),
    ];
    let (Some(h), Some(w)) = (height, width) else {
        return Err("reversed edit region".into());
    };
    if h == 0
        || w == 0
        || row["region"] != serde_json::to_value(r).map_err(|e| e.to_string())?
        || row["operation"] != expected
        || row["dtype"].as_str().map_or(true, str::is_empty)
        || !row["before_digest"].as_str().is_some_and(is_sha)
        || producer["invocation_guard"] != atlas_core::worker_protocol_format("pure_contracts")
        || producer["callback_operation"] != expected
        || producer["callback_input_digest"] != typed_digest(SCHEMA_DIRECTION_REQUEST, raw_req)?
        || producer["callback_output_digest"] != typed_digest(SCHEMA_DIRECTION, raw_out)?
    {
        return Err("region, parent storage, or guarded producer identity differs".into());
    }
    if req.schema != SCHEMA_DIRECTION_REQUEST
        || req.region != r.id
        || req.rank != study.search.rank
        || req.relative_cutoff != study.search.relative_cutoff
        || req.gradient.len() != h
        || req
            .gradient
            .iter()
            .chain(&req.preserve_rows)
            .any(|row| row.len() != w || !row.iter().all(|v| v.is_finite()))
        || out.schema != SCHEMA_DIRECTION
        || out.region != r.id
        || out.shape != [h, w]
        || out.protected_rows != req.preserve_rows.len()
        || out.terms.len() > req.rank.min(h).min(w)
        || (out.status == DirectionStatus::Ready) == out.terms.is_empty()
        || out.request_digest != atlas_capability::cooperation::digest(&req)?
        || out.terms.iter().any(|t| {
            !t.coefficient.is_finite()
                || t.u.len() != h
                || t.v.len() != w
                || !t.u.iter().chain(&t.v).all(|v| v.is_finite())
        })
    {
        return Err(
            "direction receipt disagrees with the input coordinates, rank, or factors".into(),
        );
    }
    sources(&row["protection_sources"], study, req.preserve_rows.len())?;
    if expected == "recursion.edit_direction" {
        if serde_json::to_value(direction(&req)?).map_err(|e| e.to_string())? != *raw_out {
            return Err("canonical projected direction differs from the supplied factors".into());
        }
    } else {
        // Extension code can choose different factors. The two measurements below still
        // follow from the same supplied gradient, hidden inputs and factors.
        let norm = req.gradient.iter().flatten().copied().fold(0., f64::hypot);
        let close = |x: f64, y: f64| {
            x.is_finite()
                && y.is_finite()
                && (x - y).abs()
                    <= (x.abs().max(y.abs()) + 1.)
                        * f64::EPSILON
                        * (8. + w as f64 + out.terms.len() as f64)
        };
        let response = out.protected_response(&req.preserve_rows)?;
        if !close(norm, out.gradient_frobenius)
            || out.projected_frobenius < 0.
            || !out.projected_frobenius.is_finite()
            || match (response, out.max_abs_protected_response) {
                (Some(measured), Some(claimed)) => claimed < 0. || !close(measured, claimed),
                (None, None) => false,
                _ => true,
            }
        {
            return Err(
                "extension gradient norm or measured retained-input response differs".into(),
            );
        }
    }
    Ok(())
}

pub(super) fn replay(report: &Value, study: &CooperativeStudy) -> Result<(), String> {
    let dirs = report["directions"]
        .as_object()
        .ok_or("missing region direction receipts")?;
    let names: BTreeSet<_> = study.regions.iter().map(|r| &r.id).collect();
    if names.len() != study.regions.len() || names != dirs.keys().collect() {
        return Err("direction coverage differs from declared regions".into());
    }
    for r in &study.regions {
        replay_one(&dirs[&r.id], r, study).map_err(|msg| format!("{}: {msg}", r.id))?;
    }
    Ok(())
}
