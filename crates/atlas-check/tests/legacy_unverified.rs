//! 旧格式披露项不是通过：未做字段级校验的条目必须 `ok=false`，名字带 `:unverified`。
//!
//! 这几条以前不可能红：`atlas check` 对 legacy 产物贴一个 `legacy:recognized`（`ok:true`）
//! 就放行、退出码 0 —— 把「没有字段级判据」折成了「通过」。

use atlas_check::{check_artifact, CheckEntry, CheckReport};
use serde_json::json;

fn entry<'a>(report: &'a CheckReport, name: &str) -> &'a CheckEntry {
    report
        .checks
        .iter()
        .find(|check| check.name == name)
        .unwrap_or_else(|| panic!("缺少检查项 {name}；实际：{:?}", report.checks))
}

#[test]
fn legacy_without_field_contract_is_not_a_pass() {
    let report = check_artifact("legacy", &json!({"schema": "atlas.declaration/1"}));
    assert!(!report.ok, "未做字段级校验不能报通过：{:?}", report.checks);
    let disclosure = entry(&report, "legacy:unverified");
    assert!(!disclosure.ok, "披露项不是通过");
    assert!(
        disclosure.details.iter().any(|d| d.contains("未做字段级校验")),
        "{:?}",
        disclosure.details
    );
    assert!(
        report.checks.iter().all(|check| check.name != "legacy:recognized"),
        "旧名字会把披露项重新变成通过：{:?}",
        report.checks
    );
}

#[test]
fn downgraded_contract_entry_is_named_unverified() {
    let report = check_artifact("no_such_kind", &json!({}));
    let contract = entry(&report, "contract:no_such_kind:unverified");
    assert!(!contract.ok, "未执行不等于通过");
    assert!(
        contract.details.iter().any(|d| d.contains("未执行")),
        "{:?}",
        contract.details
    );
}