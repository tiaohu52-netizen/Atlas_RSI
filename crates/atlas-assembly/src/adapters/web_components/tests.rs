//! Tests for the web component.

use super::*;
use serde_json::json;
use std::collections::BTreeSet;

fn operation(id: &str) -> Operation {
    WebComponents
        .component()
        .operations
        .into_iter()
        .find(|operation| operation.id == id)
        .unwrap_or_else(|| panic!("组件必须声明操作 {id}"))
}

fn input(name: &str, schema: &str, value: Value) -> BTreeMap<String, TypedValue> {
    BTreeMap::from([(
        name.to_string(),
        TypedValue {
            schema: schema.to_string(),
            value,
        },
    )])
}

fn gap_row() -> Value {
    json!({
        "schema": SCHEMA_WEB_GAP,
        "source": "step",
        "subject": "任务 demo / 步骤 s1",
        "status": "needs_backend",
        "reason": "这一步需要的后端没有注册",
        "next_edge": "注册后端后重新执行这一步",
        "route": null,
        "evidence_ref": null
    })
}

fn validate_gaps(rows: Value) -> Value {
    let result = WebComponents.invoke(
        &operation("web.validate_gaps"),
        &input("gaps", SCHEMA_WEB_GAP, rows),
    );
    assert_eq!(result.status, ResultStatus::Ready, "校验本身必须成功返回报告");
    result.output.expect("output").value
}

fn validate_snapshot(snapshot: Value) -> Value {
    let result = WebComponents.invoke(
        &operation("web.validate_snapshot"),
        &input("snapshot", SCHEMA_WEB_SNAPSHOT, snapshot),
    );
    assert_eq!(result.status, ResultStatus::Ready);
    result.output.expect("output").value
}

fn codes(report: &Value) -> Vec<String> {
    report["violations"]
        .as_array()
        .expect("violations")
        .iter()
        .map(|item| item["code"].as_str().unwrap_or_default().to_string())
        .collect()
}

/// 1. web.panels 返回 6 个面板 id 唯一、sources/honesty/empty_state 非空。
#[test]
fn panels_declare_seven_unique_complete_panels() {
    let result = WebComponents.invoke(&operation("web.panels"), &BTreeMap::new());
    assert_eq!(result.status, ResultStatus::Ready);
    let value = result.output.expect("output").value;
    assert_eq!(value["schema"], SCHEMA_WEB_PANELS);
    let panels = value["panels"].as_array().expect("panels");
    assert_eq!(panels.len(), 7, "面板声明必须 7 个");
    let mut ids: Vec<&str> = panels
        .iter()
        .map(|panel| panel["id"].as_str().expect("panel id"))
        .collect();
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), 7, "面板 id 必须唯一");
    for expected in [
        "capability_map",
        "tasks",
        "timeline",
        "narration",
        "gaps",
        "handcalc",
        "actions",
    ] {
        assert!(
            panels.iter().any(|panel| panel["id"] == expected),
            "必须声明面板 {expected}"
        );
    }
    for panel in panels {
        assert!(
            !panel["sources"].as_array().expect("sources").is_empty(),
            "面板必须有来源"
        );
        assert!(
            !panel["honesty"].as_array().expect("honesty").is_empty(),
            "面板必须有诚实规则"
        );
        assert!(
            !panel["empty_state"].as_str().expect("empty_state").is_empty(),
            "面板必须有空状态"
        );
        assert!(!panel["title"].as_str().expect("title").is_empty());
        assert!(!panel["purpose"].as_str().expect("purpose").is_empty());
    }
}

/// 组件必须声明它不做的事。
#[test]
fn the_component_declares_its_non_authorities() {
    let component = WebComponents.component();
    assert_eq!(component.id, "web");
    let joined = component.non_authorities.join(" | ");
    for expected in [
        "model execution",
        "training",
        "intervention",
        "judging whether a claim is true",
        "rendering",
        "network access",
        "inventing readings",
    ] {
        assert!(joined.contains(expected), "组件必须声明非权威项 {expected}");
    }
}

/// 2. gap 行带数值字段 → 报违例。
#[test]
fn gap_rows_may_not_carry_numbers() {
    let mut row = gap_row();
    row["reading"] = json!(0.0);
    let report = validate_gaps(json!([row]));
    assert_eq!(report["ok"], false);
    assert!(codes(&report).contains(&"gap_carries_number".to_string()));
}

/// 3. gap 行 status = ok → 报违例。
#[test]
fn gap_status_may_not_be_ok() {
    let mut row = gap_row();
    row["status"] = json!("ok");
    let report = validate_gaps(json!([row]));
    assert_eq!(report["ok"], false);
    assert!(codes(&report).contains(&"gap_status_invalid".to_string()));
}

/// 4. gap 行 reason 为空 → 报违例。
#[test]
fn gap_reason_may_not_be_empty() {
    let mut row = gap_row();
    row["reason"] = json!("   ");
    let report = validate_gaps(json!([row]));
    assert_eq!(report["ok"], false);
    assert!(codes(&report).contains(&"gap_reason_empty".to_string()));
}

/// 5. 快照里把缺失字段写成 0 → 报违例。
#[test]
fn snapshot_may_not_write_a_missing_field_as_zero() {
    let report = validate_snapshot(json!({
        "panel": "tasks",
        "fields": [
            {"name": "mean_nll", "value": 0, "missing": true, "reason": "来源没有给这个读数"}
        ]
    }));
    assert_eq!(report["ok"], false);
    assert!(codes(&report).contains(&"snapshot_missing_masked_as_value".to_string()));
}

/// 6. n_forward=0 却带读数 → 报违例。
#[test]
fn snapshot_may_not_show_a_reading_when_nothing_was_executed() {
    let report = validate_snapshot(json!({
        "panel": "tasks",
        "n_forward": 0,
        "readings": [
            {"name": "mean_nll", "value": 1.2, "level": "L1"}
        ]
    }));
    assert_eq!(report["ok"], false);
    assert!(codes(&report).contains(&"snapshot_reading_without_execution".to_string()));
}

/// 7. narration 的 verified 与 evidence_digest 必须同时出现或同时缺席。
#[test]
fn narration_verified_and_digest_must_appear_together() {
    let report = validate_snapshot(json!({
        "panel": "narration",
        "narration": {"verified": true, "evidence_digest": null}
    }));
    assert_eq!(report["ok"], false);
    assert!(codes(&report).contains(&"snapshot_narration_verified_without_digest".to_string()));

    let report = validate_snapshot(json!({
        "panel": "narration",
        "narration": {"verified": false, "evidence_digest": "sha256:0000000000000000000000000000000000000000000000000000000000000000"}
    }));
    assert_eq!(report["ok"], false);
    assert!(codes(&report).contains(&"snapshot_narration_digest_without_verified".to_string()));
}


/// 8. 真实产物必须能被登记的类型接住。
///
/// 契约比产物更紧（误拒合法产物）和比产物更松（放行非法产物）同样不许：
/// 这条测试把组件自己产出的声明与两份报告、以及宿主提交的缺口行与快照，
/// 全部喂给登记的类型。
#[test]
fn the_real_artifacts_deserialize_into_the_registered_types() {
    // 面板声明：组件自己产出的那份。
    let result = WebComponents.invoke(&operation("web.panels"), &BTreeMap::new());
    assert_eq!(result.status, ResultStatus::Ready);
    let value = result.output.expect("output").value;
    let panels: WebPanels =
        serde_json::from_value(value).expect("面板声明符合 atlas.web_panels/1");
    assert_eq!(panels.schema, SCHEMA_WEB_PANELS);
    assert_eq!(panels.panels.len(), 7);

    // 缺口行：宿主提交的那一行。
    let gap: WebGap =
        serde_json::from_value(gap_row()).expect("缺口行符合 atlas.web_gap/1");
    assert_eq!(gap.schema, SCHEMA_WEB_GAP);
    assert_eq!(gap.source, WebGapSource::Step);
    assert_eq!(gap.status, WebGapStatus::NeedsBackend);

    // 缺口报告：组件自己产出的那份。
    let report = validate_gaps(json!([gap_row()]));
    let report: WebGapReport =
        serde_json::from_value(report).expect("缺口报告符合 atlas.web_gap_report/1");
    assert_eq!(report.schema, SCHEMA_WEB_GAP_REPORT);
    assert!(report.ok, "宿主提交的那一行缺口是合法的");
    assert!(report.violations.is_empty());

    // 快照：宿主提交的那一份。
    let snapshot = json!({
        "panel": "tasks",
        "fields": [
            {
                "name": "mean_nll",
                "value": null,
                "level": "L1",
                "reason": "来源没有给这个读数",
                "missing": true
            }
        ],
        "n_forward": 0,
        "readings": [],
        "narration": {"verified": false, "evidence_digest": null}
    });
    let parsed: WebSnapshot =
        serde_json::from_value(snapshot.clone()).expect("快照符合 atlas.web_snapshot/1");
    assert_eq!(parsed.panel, "tasks");

    // 快照报告：组件自己产出的那份。
    let report = validate_snapshot(snapshot);
    let report: WebSnapshotReport =
        serde_json::from_value(report).expect("快照报告符合 atlas.web_snapshot_report/1");
    assert_eq!(report.schema, SCHEMA_WEB_SNAPSHOT_REPORT);
    assert!(report.ok, "宿主提交的那一份快照是合法的");
}


/// 9. 每条来源都声明它是否需要参数：任务面板的两条逐条目来源是模板。
#[test]
fn sources_declare_the_parameters_they_need() {
    let result = WebComponents.invoke(&operation("web.panels"), &BTreeMap::new());
    assert_eq!(result.status, ResultStatus::Ready);
    let value = result.output.expect("output").value;
    let panels = value["panels"].as_array().expect("panels");
    let mut templates = 0;
    for panel in panels {
        for source in panel["sources"].as_array().expect("sources") {
            assert!(!source["path"].as_str().expect("path").is_empty());
            let parameters = source["parameters"]
                .as_array()
                .unwrap_or_else(|| panic!("来源 {} 没有声明 parameters", source["path"]));
            for name in parameters {
                assert!(
                    name.as_str().is_some_and(|name| !name.trim().is_empty()),
                    "参数名必须是非空字符串：{source}"
                );
            }
            if !parameters.is_empty() {
                templates += 1;
            }
        }
    }
    assert_eq!(templates, 2, "只有任务面板的两条逐条目来源是模板");
    let tasks = panels
        .iter()
        .find(|panel| panel["id"] == "tasks")
        .expect("tasks 面板");
    let paths: Vec<&str> = tasks["sources"]
        .as_array()
        .expect("sources")
        .iter()
        .filter(|source| source["parameters"].as_array().is_some_and(|names| !names.is_empty()))
        .filter_map(|source| source["path"].as_str())
        .collect();
    assert!(paths.iter().any(|path| path.starts_with("/api/task?")), "{paths:?}");
    assert!(paths.iter().any(|path| path.starts_with("/api/result/")), "{paths:?}");
    assert!(
        paths.iter().all(|path| !path.starts_with("/api/tasks")),
        "清单来源可以直接取址：{paths:?}"
    );
}

/// 10. parameters 是 atlas.web_panels/1 的一部分，不是 UI 私货。
#[test]
fn the_panels_schema_declares_the_parameters_field() {
    let schema = schema_of("web_panels").expect("schema");
    let text = serde_json::to_string(&schema).expect("schema json");
    assert!(
        text.contains("\"parameters\""),
        "atlas.web_panels/1 必须声明 parameters 字段"
    );
    let source = &schema["definitions"]["WebPanelSource"];
    let properties = source["properties"]
        .as_object()
        .expect("WebPanelSource 的属性");
    assert!(
        properties.contains_key("parameters"),
        "WebPanelSource 必须声明 parameters：{:?}",
        properties.keys().collect::<Vec<_>>()
    );
    let required = source["required"].as_array().expect("required");
    assert!(
        !required.iter().any(|name| name == "parameters"),
        "parameters 可以缺省：旧声明不带这个键也落在同一份契约里"
    );
}
/// 11. 没有 parameters 键的旧声明仍然落在同一份契约里。
#[test]
fn an_older_declaration_without_parameters_stays_readable() {
    let result = WebComponents.invoke(&operation("web.panels"), &BTreeMap::new());
    assert_eq!(result.status, ResultStatus::Ready);
    let mut value = result.output.expect("output").value;
    for panel in value["panels"].as_array_mut().expect("panels") {
        for source in panel["sources"].as_array_mut().expect("sources") {
            source.as_object_mut().expect("source").remove("parameters");
        }
    }
    let panels: WebPanels = serde_json::from_value(value).expect("旧声明必须仍然可读");
    assert_eq!(panels.panels.len(), 7);
    assert!(panels
        .panels
        .iter()
        .flat_map(|panel| &panel.sources)
        .all(|source| source.parameters.is_empty()));
}

/// 发起面板的 note 只写结构性事实：实测耗时由面板的 elapsed_ms 实时呈现，
/// 目录操作数随 worker 可用性变化，两者都不许写进已发布的文案。
#[test]
fn action_notes_state_structure_not_measurements() {
    let result = WebComponents.invoke(&operation("web.panels"), &BTreeMap::new());
    assert_eq!(result.status, ResultStatus::Ready);
    let value = result.output.expect("output").value;
    let rows = value["panels"]
        .as_array()
        .expect("panels")
        .iter()
        .find(|panel| panel["id"] == "actions")
        .and_then(|panel| panel["actions"].as_array())
        .expect("发起面板必须声明工具行");
    assert!(!rows.is_empty(), "发起面板必须至少声明一行");
    for row in rows {
        let tool = row["tool"].as_str().expect("tool");
        let note = row["note"].as_str().expect("note");
        let route = row["route"].as_str().expect("route");
        assert!(!note.is_empty(), "行 {tool} 必须给说明");
        assert!(!route.is_empty(), "行 {tool} 必须给命令行路线");
        assert!(
            !note.contains("实测约"),
            "行 {tool} 的 note 不许写实测耗时：耗时由面板的 elapsed_ms 实时呈现：{note}"
        );
        assert!(
            !note.contains("个目录操作"),
            "行 {tool} 的 note 不许硬编码目录操作数：它随 worker 可用性变化：{note}"
        );
        assert!(
            matches!(row["launch"].as_str(), Some("form" | "button" | "declared_only")),
            "行 {tool} 的 launch 必须是 form / button / declared_only 之一"
        );
    }
}

/// 两条 task 形工具的 route 必须逐个给出它公布的全部 action。
#[test]
fn task_shaped_routes_name_every_published_action() {
    let result = WebComponents.invoke(&operation("web.panels"), &BTreeMap::new());
    assert_eq!(result.status, ResultStatus::Ready);
    let value = result.output.expect("output").value;
    let rows = value["panels"]
        .as_array()
        .expect("panels")
        .iter()
        .find(|panel| panel["id"] == "actions")
        .and_then(|panel| panel["actions"].as_array())
        .expect("发起面板必须声明工具行");
    let expected: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::from([
        (
            "atlas_task",
            BTreeSet::from([
                "research", "evolve", "validate", "create", "queue", "run", "pause",
                "resume", "retry", "show", "list", "result",
            ]),
        ),
        (
            "atlas_pipeline",
            BTreeSet::from([
                "validate", "create", "queue", "run", "pause", "resume", "retry",
                "show", "list", "result",
            ]),
        ),
    ]);
    for row in rows {
        let tool = row["tool"].as_str().expect("tool");
        let Some(actions) = expected.get(tool) else {
            continue;
        };
        let route = row["route"].as_str().expect("route");
        let prefix = "atlas agent ";
        assert!(
            route.starts_with(prefix),
            "行 {tool} 的 route 必须以 `{prefix}` 开头：{route}"
        );
        let named: BTreeSet<&str> = route[prefix.len()..].split('|').collect();
        assert_eq!(
            &named, actions,
            "行 {tool} 的 route 必须逐个给出它公布的全部 action，不多不少"
        );
    }
}
