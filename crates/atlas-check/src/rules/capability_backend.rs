//! `backend.route_sound`: backend resolution replay and executability laws.

use crate::report::{violation, Violation};
use atlas_capability::{
    backend_request_violations, gap_edge, resolve_backend, BackendResolution,
    SCHEMA_BACKEND_RESOLUTION, SCHEMA_EXECUTABILITY_MAP, STATUS_ANSWERABLE, STATUS_NEEDS_BACKEND,
    STATUS_PARTIAL, STATUS_UNDETERMINED,
};
use serde_json::Value;
use std::collections::BTreeSet;

pub(crate) const ID_BACKEND_ROUTE_SOUND: &str = "backend.route_sound";
pub(crate) const TH_BACKEND_ROUTE_SOUND: &str =
    "路由结论必须等于同一请求+地图重放的结果，地图每行回收据，四态不升级（违例数 ≤ 0）";
pub(crate) const FIX_BACKEND_ROUTE_SOUND: &str =
    "用 capability.resolve_backend 重新求解；不要手改 status/proposals/uncovered/executed";

/// Verify a `atlas.backend_resolution/1` artifact by replaying it and checking
/// the executability rows it consumed.
pub(crate) fn check_backend_route_sound(value: &Value) -> Vec<Violation> {
    let resolution: BackendResolution = match serde_json::from_value(value.clone()) {
        Ok(resolution) => resolution,
        Err(error) => {
            return vec![violation(
                ID_BACKEND_ROUTE_SOUND,
                TH_BACKEND_ROUTE_SOUND,
                FIX_BACKEND_ROUTE_SOUND,
                &format!("无法按 {SCHEMA_BACKEND_RESOLUTION} 解析：{error}"),
            )]
        }
    };
    let mut messages = Vec::new();
    if resolution.schema != SCHEMA_BACKEND_RESOLUTION {
        messages.push(format!(
            "schema 必须是 {SCHEMA_BACKEND_RESOLUTION}，得到 {}",
            resolution.schema
        ));
    }
    messages.extend(backend_request_violations(&resolution.request));
    if resolution.map.schema != SCHEMA_EXECUTABILITY_MAP {
        messages.push(format!(
            "map.schema 必须是 {SCHEMA_EXECUTABILITY_MAP}，得到 {}",
            resolution.map.schema
        ));
    }
    let statuses = [
        STATUS_ANSWERABLE,
        STATUS_PARTIAL,
        STATUS_NEEDS_BACKEND,
        STATUS_UNDETERMINED,
    ];
    for (index, row) in resolution.map.rows.iter().enumerate() {
        let label = format!("map.rows[{index}]");
        for (field, text) in [
            ("code_version", &row.code_version),
            ("catalog_digest", &row.catalog_digest),
            ("environment", &row.environment),
            ("provider", &row.provider),
            ("operation", &row.operation),
            ("evidence", &row.evidence),
        ] {
            if text.trim().is_empty() {
                messages.push(format!("{label}.{field} 不能为空"));
            }
        }
        if !statuses.contains(&row.status.as_str()) {
            messages.push(format!("{label}.status `{}` 不在四态内", row.status));
        }
        for (dimension, cost) in &row.cost {
            if !cost.is_finite() || *cost < 0.0 {
                messages.push(format!("{label}.cost.{dimension} 必须是非负有限数"));
            }
        }
    }
    if !statuses.contains(&resolution.status.as_str()) {
        messages.push(format!("status `{}` 不在四态内", resolution.status));
    }
    if resolution.executed {
        messages.push("executed 必须为 false：解析不执行任何后端".into());
    }
    if resolution.approval_required != !resolution.proposals.is_empty() {
        messages.push("approval_required 必须等于「存在提案」".into());
    }
    let mut seen_proposals = BTreeSet::new();
    for proposal in &resolution.proposals {
        if !seen_proposals.insert(proposal.id.as_str()) {
            messages.push(format!("proposal id 重复 `{}`", proposal.id));
        }
        if proposal.evidence.trim().is_empty() {
            messages.push(format!("proposal `{}` 没有回收据", proposal.id));
        }
        if proposal.approval != "required" {
            messages.push(format!("proposal `{}` 的执行前状态必须是 required", proposal.id));
        }
        if proposal.executed {
            messages.push(format!("proposal `{}` 不得声称已执行", proposal.id));
        }
        if proposal.status == STATUS_UNDETERMINED {
            messages.push(format!("proposal `{}` 不得从未判定行导出", proposal.id));
        }
        if proposal.covers.is_empty() {
            messages.push(format!("proposal `{}` 没有覆盖任何缺口", proposal.id));
        }
    }
    // 四态真值表：answerable 必须全覆盖，partial 必须部分覆盖，
    // needs_backend 不得有任何 answerable 覆盖。
    let answerable_covers: BTreeSet<String> = resolution
        .proposals
        .iter()
        .filter(|proposal| proposal.status == STATUS_ANSWERABLE)
        .flat_map(|proposal| proposal.covers.iter().cloned())
        .collect();
    let covered = resolution
        .request
        .missing
        .iter()
        .filter(|gap| answerable_covers.contains(&gap_edge(gap)))
        .count();
    match resolution.status.as_str() {
        STATUS_ANSWERABLE if covered != resolution.request.missing.len() => {
            messages.push(format!(
                "status=answerable 但只有 {covered}/{} 个缺口有可执行覆盖",
                resolution.request.missing.len()
            ));
        }
        STATUS_PARTIAL if covered == 0 || covered == resolution.request.missing.len() => {
            messages.push(format!(
                "status=partial 但可执行覆盖为 {covered}/{}",
                resolution.request.missing.len()
            ));
        }
        STATUS_NEEDS_BACKEND if covered > 0 => {
            messages.push(format!("status=needs_backend 但已有 {covered} 个缺口可执行"));
        }
        STATUS_UNDETERMINED
            if !resolution.request.missing.is_empty()
                && !resolution
                    .gaps
                    .iter()
                    .any(|gap| gap.kind == "missing_evidence") =>
        {
            messages.push("status=undetermined 但既没有空缺口也没有缺证据行".into());
        }
        _ => {}
    }
    let replay = resolve_backend(&resolution.request, &resolution.map);
    if replay.status != resolution.status {
        messages.push(format!(
            "status={} 与重放 {} 不一致",
            resolution.status, replay.status
        ));
    }
    if replay.proposals != resolution.proposals {
        messages.push("proposals 与重放不一致".into());
    }
    if replay.uncovered != resolution.uncovered {
        messages.push("uncovered 与重放不一致".into());
    }
    if replay.gaps != resolution.gaps {
        messages.push("gaps 与重放不一致".into());
    }
    if replay.evidence_ceiling != resolution.evidence_ceiling {
        messages.push(format!(
            "evidence_ceiling={} 与重放 {} 不一致",
            resolution.evidence_ceiling, replay.evidence_ceiling
        ));
    }
    messages
        .into_iter()
        .map(|message| {
            violation(
                ID_BACKEND_ROUTE_SOUND,
                TH_BACKEND_ROUTE_SOUND,
                FIX_BACKEND_ROUTE_SOUND,
                &message,
            )
        })
        .collect()
}

#[cfg(test)]
mod tests;
