//! Catalog-bound half of `atlas check`. Offline receipt consistency cannot attest a computation.

use atlas_assembly::Catalog;
use atlas_capability::cooperation::{CooperationRequest, SCHEMA_COOPERATION_REPORT};
use atlas_check::{CheckEntry, CheckReport};
use atlas_recursion::rsi::specimen_lab::{
    cooperative, LabRequest, SCHEMA_SPECIMEN_LAB_REPORT, SCHEMA_SPECIMEN_LAB_REQUEST,
};
use atlas_store::Store;
use serde_json::Value;
use std::path::Path;

/// One approved catalog snapshot for the entire checked artifact, including arrays.
/// Unrelated artifacts and old labs without panels do not need catalog discovery.
pub(super) fn append(artifact: &Value, checks: &mut CheckReport, root: Option<&Path>) {
    let mut claims = Vec::new();
    collect(artifact, "$".into(), &mut claims);
    if claims.is_empty() {
        return;
    }
    let context = crate::catalog::discover().and_then(|(catalog, _)| {
        let store = root
            .filter(|path| path.is_dir())
            .map(Store::open)
            .transpose()
            .map_err(|error| crate::Fault::Runtime(error.to_string()))?;
        Ok((catalog, store))
    });
    let details = match context {
        Err(err) => vec![format!("无法取得当前已批准目录：{err}")],
        Ok((catalog, store)) => claims
            .into_iter()
            .filter_map(|(path, claim)| {
                replay(&catalog, store.as_ref(), claim)
                    .err()
                    .map(|reason| format!("{path}：{reason}"))
            })
            .collect(),
    };
    let ok = details.is_empty();
    checks.ok &= ok;
    checks.checks.push(CheckEntry {
        name: "live:cooperation.replay".into(),
        ok,
        details,
    });
}

enum Claim<'a> {
    Report(&'a Value),
    Panel { lab: &'a Value, recorded: &'a Value },
}

fn collect<'a>(value: &'a Value, path: String, claims: &mut Vec<(String, Claim<'a>)>) {
    let lab = match value.get("schema").and_then(Value::as_str) {
        Some(SCHEMA_COOPERATION_REPORT) => {
            claims.push((path, Claim::Report(value)));
            return;
        }
        // `component invoke` returns a typed result envelope, not the shortcut's bare value.
        Some(atlas_assembly::SCHEMA_OPERATION_RESULT) => {
            if let Some(output) = value.get("output") {
                let body = &output["value"];
                if output["schema"] == SCHEMA_COOPERATION_REPORT {
                    // The outer port still declares a report if its inner tag was removed.
                    claims.push((format!("{path}.output.value"), Claim::Report(body)));
                } else {
                    collect(body, format!("{path}.output.value"), claims);
                }
            }
            return;
        }
        Some(SCHEMA_SPECIMEN_LAB_REPORT) => value.get("request"),
        Some(SCHEMA_SPECIMEN_LAB_REQUEST) => Some(value),
        _ => {
            if let Some(items) = value.as_array() {
                for (i, item) in items.iter().enumerate() {
                    collect(item, format!("{path}[{i}]"), claims);
                }
            }
            return;
        }
    };
    if let Some(lab) = lab {
        if let Some(recorded) = lab.get("cooperation").filter(|panel| !panel.is_null()) {
            claims.push((path, Claim::Panel { lab, recorded }));
        }
    }
}

fn replay(catalog: &Catalog, store: Option<&Store>, claim: Claim<'_>) -> Result<(), String> {
    match claim {
        Claim::Report(recorded) => {
            let request = serde_json::from_value(recorded["request"].clone())
                .map_err(|err| format!("协作请求无效：{err}"))?;
            replay_report(catalog, store, &request, recorded)
        }
        Claim::Panel { lab, recorded } => {
            let lab: LabRequest =
                serde_json::from_value(lab.clone()).map_err(|err| err.to_string())?;
            let panel = lab.cooperation.as_ref().ok_or("缺少协作面板")?;
            // This checks every request against the physical case/config BEFORE invoking
            // one. IDs, not the position of a case within the panel, bind each report.
            cooperative::validate_panel(&lab, panel)?;
            for (index, case) in panel.cases.iter().enumerate() {
                replay_report(
                    catalog,
                    store,
                    &case.report.request,
                    &recorded["cases"][index]["report"],
                )
                .map_err(|reason| format!("case `{}`：{reason}", case.case_id))?;
            }
            Ok(())
        }
    }
}

fn replay_report(
    catalog: &Catalog,
    store: Option<&Store>,
    request: &CooperationRequest,
    recorded: &Value,
) -> Result<(), String> {
    let live = atlas_assembly::cooperate::run_with_store(catalog, request, store)?;
    if recorded["catalog_digest"].as_str() != Some(live.catalog_digest.as_str()) {
        return Err(format!(
            "catalog_digest 不匹配；当前已批准方法与组合的摘要为 {}",
            live.catalog_digest
        ));
    }
    let expected = serde_json::to_value(live).map_err(|err| err.to_string())?;
    // Compare the original JSON, not its deserialized projection (which could drop fields).
    if recorded != &expected {
        return Err(
            "报告与当前目录重放不一致；请用原请求重新生成，不要手改路线、root、回执或读数".into(),
        );
    }
    Ok(())
}
