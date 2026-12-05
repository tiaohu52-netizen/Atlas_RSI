//! The web surface as an Atlas component: panel declarations, gap contract
//! validation and snapshot honesty checks.
//!
//! The component **declares and validates**; it never renders, never paints,
//! never reads a file and never invents a reading. The panel declaration is the
//! single source of truth for the workspace UI: the host reads it from the
//! catalog instead of carrying its own copy.
//!
//! Non-authorities are declared on the component itself: this component does
//! not execute a model, does not train, does not intervene, does not open a
//! network connection, does not judge whether a claim is true, and does not
//! render or paint anything.

use crate::adapters::adapter::{failure, operation, parse, ready, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

// The five web contracts live in the assembly contract crate, not here.

// atlas-assembly depends on atlas-registry, and the registry has to consume
// these types to register them; declaring the contract ids here would make a
// dependency cycle. The assembly contract crate is exactly the crate for
// this: the component and the registry both see it, and every schema id is
// declared in one crate only (discipline
// schema_ids_have_one_definition_crate).
//
// The component re-exports the ids, the word lists and the types, so
// atlas_assembly::web_components::SCHEMA_WEB_GAP keeps working for callers.
pub use atlas_assembly_contract::web_schema::{
    kind_of_schema, schema_of, WebGap, WebGapReport, WebPanels, WebSnapshot,
    WebSnapshotReport, WebGapSource, WebGapStatus, WebReadingLevel, WebViolation,
    GAP_SOURCES, GAP_STATUSES, READING_LEVELS, SCHEMA_IDS, SCHEMA_KINDS,
    SCHEMA_WEB_GAP, SCHEMA_WEB_GAP_REPORT, SCHEMA_WEB_PANELS, SCHEMA_WEB_SNAPSHOT,
    SCHEMA_WEB_SNAPSHOT_REPORT,
    WebPanelAction, WebPanelCost, WebPanelEffect, WebPanelLaunch,
};

mod actions;

/// The web component.
pub struct WebComponents;

impl ComponentAdapter for WebComponents {
    fn component(&self) -> Component {
        Component {
            id: "web".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "web",
                    "panels",
                    &[],
                    (
                        "panels",
                        SCHEMA_WEB_PANELS,
                        "面板声明（唯一权威来源）",
                    ),
                    true,
                    None,
                ),
                operation(
                    "web",
                    "validate_gaps",
                    &[("gaps", SCHEMA_WEB_GAP, "一组 gap 行（每行符合 atlas.web_gap/1）")],
                    (
                        "report",
                        SCHEMA_WEB_GAP_REPORT,
                        "逐条校验结果：ok 与违例清单",
                    ),
                    true,
                    None,
                ),
                operation(
                    "web",
                    "validate_snapshot",
                    &[(
                        "snapshot",
                        SCHEMA_WEB_SNAPSHOT,
                        "一个面板快照（fields / readings / narration）",
                    )],
                    (
                        "report",
                        SCHEMA_WEB_SNAPSHOT_REPORT,
                        "诚实不变量校验结果：ok 与违例清单",
                    ),
                    true,
                    None,
                ),
            ],
            non_authorities: vec![
                "model execution".into(),
                "training".into(),
                "intervention".into(),
                "judging whether a claim is true".into(),
                "rendering or painting (the component declares and validates; the host renders)".into(),
                "network access".into(),
                "inventing readings that no source produced".into(),
            ],
        }
    }

    fn invoke(
        &self,
        operation: &Operation,
        inputs: &BTreeMap<String, TypedValue>,
    ) -> OperationResult {
        match operation.id.as_str() {
            "web.panels" => ready(operation, panels_value(), inputs),
            "web.validate_gaps" => match parse::<Value>(operation, inputs, "gaps") {
                Ok(rows) => ready(operation, validate_gaps(&rows), inputs),
                Err(result) => result,
            },
            "web.validate_snapshot" => match parse::<Value>(operation, inputs, "snapshot") {
                Ok(snapshot) => ready(operation, validate_snapshot(&snapshot), inputs),
                Err(result) => result,
            },
            other => failure(
                operation,
                ResultStatus::Error,
                "unknown_operation",
                other,
                format!("未知操作 {other}"),
                "使用 web 组件声明的 operation id（web.panels / web.validate_gaps / web.validate_snapshot）",
            ),
        }
    }
}

/// The panel declaration this component makes.
fn panels_value() -> Value {
    json!({
        "schema": SCHEMA_WEB_PANELS,
        "panels": [
            capability_map_panel(),
            tasks_panel(),
            timeline_panel(),
            narration_panel(),
            gaps_panel(),
            handcalc_panel(),
            actions::panel(),
        ],
    })
}

fn capability_map_panel() -> Value {
    json!({
        "id": "capability_map",
        "title": "能力地图",
        "purpose": "一眼看清 Atlas 能做什么、不能做什么：组件、操作、可用性、端口契约与组件自己的非权威项。",
        "sources": [
            {
                "kind": "http",
                "method": "GET",
                "path": "/api/catalog", "parameters": [],
                "note": "目录快照：组件、操作、availability、non_authorities 与端口 schema。"
            }
        ],
        "honesty": [
            "本面板只转述目录声明，不产生任何新读数。",
            "availability 不是 ready 的操作按缺后端显示，不当作可用。",
            "non_authorities 必须原样显示：那是 Atlas 明确不做的事。",
            "层级口径：L1 = 来源原样读出；L2 = 宿主按声明规则投影；L3 = 宿主聚合；unknown = 来源没给，不得猜测。"
        ],
        "empty_state": "目录为空：当前没有可声明的能力。",
        "fields": [
            {"name": "component", "level": "L1", "nullable": false},
            {"name": "operations", "level": "L1", "nullable": false},
            {"name": "availability", "level": "L1", "nullable": true},
            {"name": "ports", "level": "L1", "nullable": true},
            {"name": "non_authorities", "level": "L1", "nullable": false}
        ]
    })
}

fn tasks_panel() -> Value {
    json!({
        "id": "tasks",
        "title": "任务与步骤",
        "purpose": "看任务、步骤、attempt 与它们的诚实状态：跑完了但没有读数的步骤必须显示为缺口。",
        "sources": [
            {"kind": "http", "method": "GET", "path": "/api/tasks", "parameters": [], "note": "任务清单与状态。"},
            {"kind": "http", "method": "GET", "path": "/api/task?id=", "parameters": ["id"], "note": "单个任务的步骤与 attempt 明细（参数 id 是任务 id，按条目取址）。"},
            {"kind": "http", "method": "GET", "path": "/api/result/<n>?id=", "parameters": ["n", "id"], "note": "一次 attempt 的产物原文（参数 n 是执行编号，id 是任务 id，按条目取址）。"}
        ],
        "honesty": [
            "n_forward = 0 或没有执行的产物显示为「未执行」，不显示任何读数。",
            "worker 回执声明 needs_backend / undetermined 的 attempt 按缺口显示，不折成 ok。",
            "预算用尽显示为 budget_exhausted：它既不是失败，也不是完成。",
            "缺失的字段显示为「—」，并在同一行给出原因与下一步；永远不显示为 0。",
            "带参数的来源逐条目填参数后取址：清单来源可以直接取址，面板不会用空参数请求模板来源。"
        ],
        "empty_state": "这个任务根还没有任务。",
        "fields": [
            {"name": "id", "level": "L1", "nullable": false},
            {"name": "goal", "level": "L1", "nullable": true},
            {"name": "status", "level": "L1", "nullable": true},
            {"name": "budget", "level": "L1", "nullable": true, "unit": "次"},
            {"name": "steps", "level": "L1", "nullable": true},
            {"name": "attempt", "level": "L2", "nullable": true},
            {"name": "reading", "level": "unknown", "nullable": true}
        ]
    })
}

fn timeline_panel() -> Value {
    json!({
        "id": "timeline",
        "title": "动态时间线",
        "purpose": "按序显示宿主已确认的模型事件帧；丢掉的观察窗口显示为缺口，不补齐。",
        "sources": [
            {
                "kind": "http",
                "method": "POST",
                "path": "/api/dynamics", "parameters": [],
                "body_schema": "游标 {stream, after, wait_ms}；stream 为 null 表示从头读",
                "body": {"stream": null, "after": 0, "wait_ms": 0},
                "note": "只读帧序列；宿主只接受本机凭据。"
            }
        ],
        "honesty": [
            "只显示宿主已确认的帧：没有的帧就是没有，不会补。",
            "lost 的观察窗口按缺口显示（missing），不当作空序列。",
            "reference_nll_nats 只是带层级的读数（level=unknown）：没有参照就不得当作结论。",
            "层观测缺失时显示 layer_note，不写 0。"
        ],
        "empty_state": "还没有动态帧。",
        "fields": [
            {"name": "seq", "level": "L1", "nullable": true},
            {"name": "time_ms", "level": "L1", "nullable": true},
            {"name": "action", "level": "L1", "nullable": true},
            {"name": "model", "level": "L1", "nullable": true},
            {"name": "session", "level": "L1", "nullable": true},
            {"name": "layers", "level": "L1", "nullable": true},
            {"name": "reference_nll_nats", "level": "unknown", "nullable": true}
        ]
    })
}

fn narration_panel() -> Value {
    json!({
        "id": "narration",
        "title": "转述卡",
        "purpose": "显示时间线里的转述卡：verified 徽章与 evidence_digest 必须同时出现。",
        "sources": [
            {
                "kind": "http",
                "method": "POST",
                "path": "/api/dynamics", "parameters": [],
                "body_schema": "游标 {stream, after, wait_ms}；stream 为 null 表示从头读",
                "body": {"stream": null, "after": 0, "wait_ms": 0},
                "note": "帧里的 narration 字段。"
            }
        ],
        "honesty": [
            "verified 与 evidence_digest 必须同时出现或同时缺席：宿主核对证据字节之后才标 verified。",
            "未验证的卡写「未验证」，不写「通过」，也不写「已确认」。",
            "转述卡是叙述不是结论：状态与精度取自证据本身。"
        ],
        "empty_state": "还没有转述卡。",
        "fields": [
            {"name": "subject", "level": "L1", "nullable": true},
            {"name": "title", "level": "L1", "nullable": true},
            {"name": "status", "level": "L1", "nullable": true},
            {"name": "precision", "level": "L1", "nullable": true},
            {"name": "verified", "level": "L1", "nullable": true},
            {"name": "evidence_digest", "level": "L1", "nullable": true},
            {"name": "next", "level": "L1", "nullable": true}
        ]
    })
}

fn gaps_panel() -> Value {
    json!({
        "id": "gaps",
        "title": "缺口",
        "purpose": "为什么没有读数：每个缺口行点名来源、原因与下一步。",
        "sources": [
            {"kind": "http", "method": "GET", "path": "/api/gaps", "parameters": [], "note": "聚合缺口行。"}
        ],
        "honesty": [
            "缺口行永远不带数值字段：没有读数就没有数字。",
            "status 只能是 needs_backend / undetermined / missing / error / budget_exhausted；ok 不是缺口。",
            "reason 必须非空；next_edge 与 route 至少给出一个，给不出就写明为什么给不出。",
            "某个来源坏掉时，该面板显示错误与一条 source=host 的缺口行，其余面板照常显示。"
        ],
        "empty_state": "当前没有缺口行。",
        "fields": [
            {"name": "source", "level": "L1", "nullable": false},
            {"name": "subject", "level": "L1", "nullable": false},
            {"name": "status", "level": "L1", "nullable": false},
            {"name": "reason", "level": "L1", "nullable": false},
            {"name": "next_edge", "level": "L1", "nullable": true},
            {"name": "route", "level": "L1", "nullable": true},
            {"name": "evidence_ref", "level": "L1", "nullable": true}
        ]
    })
}

fn handcalc_panel() -> Value {
    json!({
        "id": "handcalc",
        "title": "手算 loop",
        "purpose": "只读地看手算义务闭环：loop 清单、预算与下一条缺失边。",
        "sources": [
            {"kind": "http", "method": "GET", "path": "/api/handcalc", "parameters": [], "note": "loop 列表（id / status / budget / 下一条边）。"}
        ],
        "honesty": [
            "闭合只是局部闭合：相对于本 loop 声明的义务与证据，不是对命题为真的判断。",
            "没有下一条边时显示「—」，并写明那是局部闭合而不是结论。",
            "预算用尽显示为 budget_exhausted；被阻塞的边显示阻塞原因。"
        ],
        "empty_state": "工作根的 handcalc 目录下没有 loop。",
        "fields": [
            {"name": "id", "level": "L1", "nullable": false},
            {"name": "claim", "level": "L1", "nullable": true},
            {"name": "status", "level": "L1", "nullable": true},
            {"name": "budget", "level": "L1", "nullable": true, "unit": "步"},
            {"name": "next_edge", "level": "L1", "nullable": true}
        ]
    })
}

/// One violation of the gap or snapshot contract.
fn violation(code: &str, path: &str, message: impl Into<String>, unlock: impl Into<String>) -> Value {
    json!({
        "code": code,
        "path": path,
        "message": message.into(),
        "unlock": unlock.into(),
    })
}

/// A validation report.
fn report(schema: &str, violations: Vec<Value>) -> Value {
    json!({
        "schema": schema,
        "ok": violations.is_empty(),
        "violations": violations,
    })
}

/// The first number inside a value, with its path.
fn first_number(value: &Value, path: &str) -> Option<String> {
    match value {
        Value::Number(_) => Some(path.to_string()),
        Value::Array(items) => items
            .iter()
            .enumerate()
            .find_map(|(index, item)| first_number(item, &format!("{path}[{index}]"))),
        Value::Object(map) => map
            .iter()
            .find_map(|(key, item)| first_number(item, &format!("{path}.{key}"))),
        _ => None,
    }
}

/// A non-empty string field of a gap row.
fn text_field<'a>(row: &'a Value, name: &str) -> Option<&'a str> {
    row.get(name)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
}

/// Validate a set of gap rows against the gap contract.
fn validate_gaps(rows: &Value) -> Value {
    let mut violations = Vec::new();
    let Some(items) = rows.as_array() else {
        violations.push(violation(
            "gap_list_invalid",
            "gaps",
            "gaps 必须是一组 gap 行",
            "按 atlas.web_gap/1 逐行提交",
        ));
        return report(SCHEMA_WEB_GAP_REPORT, violations);
    };
    for (index, row) in items.iter().enumerate() {
        let path = format!("gaps[{index}]");
        let Some(object) = row.as_object() else {
            violations.push(violation(
                "gap_row_invalid",
                &path,
                "gap 行必须是一个对象",
                "按 atlas.web_gap/1 的字段提交",
            ));
            continue;
        };
        match object.get("schema").and_then(Value::as_str) {
            Some(SCHEMA_WEB_GAP) => {}
            Some(other) => violations.push(violation(
                "gap_schema_invalid",
                &format!("{path}.schema"),
                format!("schema 必须是 {SCHEMA_WEB_GAP}，收到 {other}"),
                "按 atlas.web_gap/1 修正 schema",
            )),
            None => violations.push(violation(
                "gap_schema_invalid",
                &format!("{path}.schema"),
                format!("gap 行必须声明 schema = {SCHEMA_WEB_GAP}"),
                "按 atlas.web_gap/1 补上 schema",
            )),
        }
        match object.get("source").and_then(Value::as_str) {
            Some(source) if GAP_SOURCES.contains(&source) => {}
            Some(other) => violations.push(violation(
                "gap_source_invalid",
                &format!("{path}.source"),
                format!("source {other} 不在词表里"),
                "source 只能是 task / step / attempt / live / handcalc / host",
            )),
            None => violations.push(violation(
                "gap_source_invalid",
                &format!("{path}.source"),
                "gap 行必须声明 source",
                "source 只能是 task / step / attempt / live / handcalc / host",
            )),
        }
        match object.get("status").and_then(Value::as_str) {
            Some(status) if GAP_STATUSES.contains(&status) => {}
            Some(other) => violations.push(violation(
                "gap_status_invalid",
                &format!("{path}.status"),
                format!("status {other} 不是缺口状态：ok 不是缺口"),
                "status 只能是 needs_backend / undetermined / missing / error / budget_exhausted",
            )),
            None => violations.push(violation(
                "gap_status_invalid",
                &format!("{path}.status"),
                "gap 行必须声明 status",
                "status 只能是 needs_backend / undetermined / missing / error / budget_exhausted",
            )),
        }
        if text_field(row, "subject").is_none() {
            violations.push(violation(
                "gap_subject_empty",
                &format!("{path}.subject"),
                "subject 不能为空：缺口必须说得清是什么缺了",
                "写清楚是哪个任务 / 步骤 / attempt / loop",
            ));
        }
        if text_field(row, "reason").is_none() {
            violations.push(violation(
                "gap_reason_empty",
                &format!("{path}.reason"),
                "reason 不能为空",
                "写清楚为什么没有读数",
            ));
        }
        if let Some(found) = first_number(row, &path) {
            violations.push(violation(
                "gap_carries_number",
                &found,
                "gap 行不得带数值字段：没有读数就没有数字",
                "把数值放回读数里，缺口行只留原因与下一步",
            ));
        }
        if text_field(row, "next_edge").is_none() && text_field(row, "route").is_none() {
            violations.push(violation(
                "gap_no_next_edge",
                &path,
                "next_edge 与 route 至少要有一个",
                "写下一步怎么关掉它；给不出就写明为什么给不出",
            ));
        }
    }
    report(SCHEMA_WEB_GAP_REPORT, violations)
}

/// Validate a panel snapshot against the honesty invariants.
fn validate_snapshot(snapshot: &Value) -> Value {
    let mut violations = Vec::new();
    let Some(object) = snapshot.as_object() else {
        violations.push(violation(
            "snapshot_invalid",
            "snapshot",
            "快照必须是一个对象",
            "按 atlas.web_snapshot/1 提交",
        ));
        return report(SCHEMA_WEB_SNAPSHOT_REPORT, violations);
    };
    if let Some(fields) = object.get("fields").and_then(Value::as_array) {
        for (index, field) in fields.iter().enumerate() {
            let path = format!("snapshot.fields[{index}]");
            let missing = field.get("missing").and_then(Value::as_bool).unwrap_or(false);
            let value = field.get("value");
            let present = value.is_some_and(|value| !value.is_null());
            let numeric = value.is_some_and(Value::is_number);
            match field.get("level").and_then(Value::as_str) {
                Some(level) if READING_LEVELS.contains(&level) => {}
                Some(other) => violations.push(violation(
                    "snapshot_level_invalid",
                    &format!("{path}.level"),
                    format!("level {other} 不在词表里"),
                    "level 只能是 L1 / L2 / L3 / unknown",
                )),
                None => violations.push(violation(
                    "snapshot_level_invalid",
                    &format!("{path}.level"),
                    "读数必须带 level",
                    "给出来源给的层级；来源没给就写 unknown",
                )),
            }
            if missing && present {
                violations.push(violation(
                    "snapshot_missing_masked_as_value",
                    &format!("{path}.value"),
                    "声明为缺失的字段不得带值：缺失不许写成 0",
                    "去掉这个值并写明缺失原因",
                ));
            }
            if !present {
                if !missing {
                    violations.push(violation(
                        "snapshot_null_without_reason",
                        &format!("{path}.value"),
                        "空值必须声明 missing 并给出原因",
                        "写 missing=true 与原因",
                    ));
                } else if text_field(field, "reason").is_none() {
                    violations.push(violation(
                        "snapshot_null_without_reason",
                        &format!("{path}.value"),
                        "缺失必须给出原因",
                        "写清楚为什么没有这个读数",
                    ));
                }
            }
            if numeric && field.get("level").and_then(Value::as_str) == Some("unknown") {
                violations.push(violation(
                    "snapshot_reading_without_level",
                    &format!("{path}.value"),
                    "数值读数必须带已知层级（L1 / L2 / L3）",
                    "来源没给层级就不要显示这个数值",
                ));
            }
        }
    }
    let executed = object.get("executed").and_then(Value::as_bool);
    let n_forward = object.get("n_forward").and_then(Value::as_u64);
    let not_executed = n_forward == Some(0) || executed == Some(false);
    if let Some(readings) = object.get("readings").and_then(Value::as_array) {
        for (index, reading) in readings.iter().enumerate() {
            let path = format!("snapshot.readings[{index}]");
            let numeric = reading.get("value").is_some_and(Value::is_number);
            let level = reading.get("level").and_then(Value::as_str);
            match level {
                Some(level) if READING_LEVELS.contains(&level) => {}
                Some(other) => violations.push(violation(
                    "snapshot_level_invalid",
                    &format!("{path}.level"),
                    format!("level {other} 不在词表里"),
                    "level 只能是 L1 / L2 / L3 / unknown",
                )),
                None => violations.push(violation(
                    "snapshot_level_invalid",
                    &format!("{path}.level"),
                    "读数必须带 level（L1 / L2 / L3 / unknown）",
                    "给出来源给的层级",
                )),
            }
            if numeric && not_executed {
                violations.push(violation(
                    "snapshot_reading_without_execution",
                    &path,
                    "没有执行就没有读数：n_forward = 0 或 executed = false 时不得显示数值",
                    "标为「未执行」并去掉读数",
                ));
            }
            if numeric && level == Some("unknown") {
                violations.push(violation(
                    "snapshot_reading_without_level",
                    &format!("{path}.value"),
                    "数值读数必须带已知层级",
                    "来源没给层级就不要显示这个数值",
                ));
            }
        }
    }
    if let Some(narration) = object.get("narration").filter(|value| !value.is_null()) {
        let verified = narration
            .get("verified")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let digest = text_field(narration, "evidence_digest");
        match (verified, digest) {
            (true, None) => violations.push(violation(
                "snapshot_narration_verified_without_digest",
                "snapshot.narration.evidence_digest",
                "verified 必须同时带 evidence_digest",
                "没有核对到证据字节就不要标 verified",
            )),
            (false, Some(_)) => violations.push(violation(
                "snapshot_narration_digest_without_verified",
                "snapshot.narration.verified",
                "evidence_digest 与 verified 必须同时出现",
                "要么核对证据后同时给两者，要么同时不给",
            )),
            _ => {}
        }
    }
    report(SCHEMA_WEB_SNAPSHOT_REPORT, violations)
}

#[cfg(test)]
mod tests;
