//! `atlas check --list-rules` 是「三层闸有多少条规则」的唯一可重算出口。
//!
//! 文档里的规则条数（总数 / lint / infer）以前只能靠读代码数出来；这里把 CLI 报出的
//! 清单与 `atlas-check` 的规则表对齐，数字过期就会失败。

mod common;

use common::{atlas, combined};

use std::collections::BTreeSet;

#[test]
fn listed_rules_are_the_engine_registry() {
    let output = atlas(&["check", "--list-rules"]);
    assert!(output.status.success(), "{}", combined(&output));
    let text = String::from_utf8_lossy(&output.stdout).to_string();
    let rows: Vec<&str> = text
        .lines()
        .filter(|line| !line.starts_with('#'))
        .collect();
    assert_eq!(
        rows.len(),
        atlas_check::rules().len(),
        "列出的规则数与 atlas-check 的规则表不一致：\n{text}"
    );

    let mut ids = BTreeSet::new();
    for row in &rows {
        let columns: Vec<&str> = row.split('\t').collect();
        assert_eq!(columns.len(), 3, "每行必须是 层 / 规则 id / 适用 kind：{row}");
        assert!(
            matches!(columns[0], "lint" | "infer"),
            "未知层 {row}"
        );
        assert!(ids.insert(columns[1].to_string()), "规则 id 重复：{row}");
    }
    for rule in atlas_check::rules() {
        assert!(ids.contains(&rule.id), "规则 `{}` 没出现在清单里", rule.id);
    }

    let summary = text.lines().last().unwrap_or_default();
    assert_eq!(
        summary,
        format!(
            "# 共 {} 条（lint {} / infer {}）",
            atlas_check::rules().len(),
            atlas_check::lint_rules().len(),
            atlas_check::infer_rules().len()
        ),
        "末行计数必须与两张表一致"
    );
}

#[test]
fn json_form_reports_the_same_counts() {
    let output = atlas(&["check", "--list-rules", "--json"]);
    assert!(output.status.success(), "{}", combined(&output));
    let text = String::from_utf8_lossy(&output.stdout).to_string();
    let payload: serde_json::Value = serde_json::from_str(&text).expect("--json 必须是合法 JSON");
    assert_eq!(
        payload["total"].as_u64(),
        Some(atlas_check::rules().len() as u64),
        "{text}"
    );
    assert_eq!(
        payload["layers"]["lint"].as_u64(),
        Some(atlas_check::lint_rules().len() as u64)
    );
    assert_eq!(
        payload["layers"]["infer"].as_u64(),
        Some(atlas_check::infer_rules().len() as u64)
    );
    assert_eq!(
        payload["rules"].as_array().map(|rows| rows.len()),
        Some(atlas_check::rules().len())
    );
}
