//! 同类对象数组的逐项闸门与聚合。
//!
//! `atlas.fitness/1` 与 `atlas.verdict/1` 以数组落盘；数组不是新契约，
//! 只是同一种产物的多个条目。这里逐项复用 [`check_artifact`] 的三层闸，
//! 再按检查名聚合，任一元素失败则该项失败。

use serde_json::Value;

use crate::{check_artifact, CheckEntry, CheckReport};

/// 空数组没有可校验对象，直接判失败。
fn empty(kind: &str) -> CheckReport {
    CheckReport {
        ok: false,
        checks: vec![CheckEntry {
            name: format!("contract:{kind}"),
            ok: false,
            details: vec!["空数组产物：没有可校验的条目".to_string()],
        }],
    }
}

/// 逐项跑闸，按检查名聚合；不同 kind 的混排会在 `detect_kind` 里返回 `None`，
/// 这里只按调用方给的 kind 逐项校验。
pub(crate) fn check_array(kind: &str, items: &[Value]) -> CheckReport {
    if items.is_empty() {
        return empty(kind);
    }

    let reports: Vec<CheckReport> = items
        .iter()
        .map(|item| check_artifact(kind, item))
        .collect();
    let mut names: Vec<String> = Vec::new();
    for report in &reports {
        for entry in &report.checks {
            if !names.contains(&entry.name) {
                names.push(entry.name.clone());
            }
        }
    }

    let mut checks = Vec::with_capacity(names.len());
    for name in names {
        let mut ok = true;
        let mut details = Vec::new();
        for (index, report) in reports.iter().enumerate() {
            match report.checks.iter().find(|entry| entry.name == name) {
                Some(entry) if entry.ok => {}
                Some(entry) => {
                    ok = false;
                    details.extend(
                        entry
                            .details
                            .iter()
                            .map(|detail| format!("第 {index} 项：{detail}")),
                    );
                }
                None => {
                    ok = false;
                    details.push(format!("第 {index} 项缺检查 `{name}`（数组元素不同类）"));
                }
            }
        }
        checks.push(CheckEntry { name, ok, details });
    }
    let ok = checks.iter().all(|entry| entry.ok);
    CheckReport { ok, checks }
}
