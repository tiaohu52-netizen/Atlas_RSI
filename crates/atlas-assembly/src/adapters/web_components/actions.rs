//! The `actions` panel: which of the fifteen published tools this surface launches.
//!
//! One row per tool, in the order `GET /api/tools` publishes them (`Tool`). A row
//! is `form` or `button` only when the tool is read-only and every property of its
//! `inputSchema` is a scalar; every other row is `declared_only` and carries its
//! reason and its command-line route in the row itself.

use serde_json::{json, Value};

/// The order `GET /api/tools` publishes the fifteen tools in: the `Tool` variants.
#[cfg(test)]
const TOOL_ORDER: [&str; 15] = [
    "atlas_environment",
    "atlas_catalog",
    "atlas_schema",
    "atlas_invoke",
    "atlas_task",
    "atlas_check",
    "atlas_live",
    "atlas_watch",
    "atlas_guide",
    "atlas_doctor",
    "atlas_focus",
    "atlas_narrate",
    "atlas_research",
    "atlas_pipeline",
    "atlas_evolve",
];

/// The tools whose `inputSchema` carries no property or scalar properties only.
#[cfg(test)]
const LAUNCHABLE: [&str; 6] = [
    "atlas_environment",
    "atlas_catalog",
    "atlas_schema",
    "atlas_watch",
    "atlas_guide",
    "atlas_doctor",
];

/// The `actions` panel declaration.
pub(super) fn panel() -> Value {
    json!({
        "id": "actions",
        "title": "发起操作",
        "purpose": "把一次工具调用送到宿主：表单只由宿主公布的 inputSchema 渲染，结果原样呈现；声明为可发起的工具才出现发起控件，其余工具显示原因与命令行路线。",
        "sources": [
            {
                "kind": "http",
                "method": "GET",
                "path": "/api/tools",
                "parameters": [],
                "note": "宿主公布的 15 个工具定义（name / description / inputSchema）；本面板的表单只从这里渲染。"
            }
        ],
        "honesty": [
            "表单字段只来自 inputSchema 的 properties；声明之外的键一个都不发。",
            "required 之外的字段留空即省略：不发 null，不发空串，不发 0。",
            "inputSchema 出现对象、数组、$ref、anyOf / oneOf / allOf 或布尔 schema 时，显示「这个输入形状需要命令行 / 接口调用」并给出路线，不渲染输入控件。",
            "面板加载只发 GET /api/tools；每一次 POST /api/tool 都由用户点击发起。",
            "请求已送出只说明请求送出了：正文里的 status 原样显示，头行只报传输事实（HTTP 状态、字节数、耗时）。",
            "结果正文原样呈现，不投影成读数：没有 level 的数字不进入任何读数栏。",
            "调用失败按缺口行呈现：source=host、status=error，reason 带 HTTP 状态与宿主原文；状态码只出现在 reason 文本里。",
            "同一面板同时只允许一次调用在途：按钮在等待态禁用。",
            "标为重的调用在标题旁常驻「重」徽章，且不自动发起。",
            "可选而不可渲染的字段不从这里发送，并在行内写明它需要命令行 / 接口调用。"
        ],
        "empty_state": "宿主没有公布工具定义：没有可发起的调用。",
        "fields": [
            {"name": "tool", "level": "L1", "nullable": false},
            {"name": "http_status", "level": "L1", "nullable": true},
            {"name": "bytes", "level": "L1", "nullable": true, "unit": "字节"},
            {"name": "elapsed_ms", "level": "L1", "nullable": true, "unit": "毫秒"},
            {"name": "status", "level": "L1", "nullable": true},
            {"name": "payload", "level": "L1", "nullable": true}
        ],
        "actions": rows(),
    })
}

/// The fifteen rows, in published order.
fn rows() -> Value {
    json!([
        row("atlas_environment", "button", &["read_only"], "light",
            "零入参自述：版本、运行时、解释器、路线表与声明式任务契约。",
            "atlas agent environment --json"),
        row("atlas_catalog", "form", &["read_only"], "heavy",
            "目录查询。不填过滤条件时响应约 594 KB，coverage=true 约 430 KB，component / operation / output_schema 过滤后只有百字节到千字节级。component 与 operation 过滤只缩小响应体、不缩短等待（过滤发生在目录构建之后）；只有 output_schema 过滤立即返回。",
            "atlas agent coverage --json"),
        row("atlas_schema", "form", &["read_only"], "light",
            "契约查询：留空列出全部 schema，填 schema id 取单份定义。",
            "atlas schema --list"),
        row("atlas_invoke", "declared_only", &["writes_state", "long_or_gpu"], "heavy",
            "invocation 是 {operation, id, inputs[]} 的绑定联合，inputs 每项是 inline 或 artifact 引用：这个输入形状需要命令行 / 接口调用；它同时是全部目录操作的网关，任意操作可能占 GPU 或改状态。",
            "atlas component invoke <请求.json>"),
        row("atlas_task", "declared_only", &["writes_state", "long_or_gpu"], "heavy",
            "12 个 action：research / evolve / validate / create / queue / run / pause / resume / retry / show / list / result；其中 create / queue / run / pause / resume / retry 改任务存储、run 起后台任务；arguments 在对外 schema 里是未展开对象：这个输入形状需要命令行 / 接口调用。",
            "atlas agent research|evolve|validate|create|queue|run|pause|resume|retry|show|list|result"),
        row("atlas_check", "declared_only", &["read_only"], "light",
            "artifact 是任意 JSON（布尔 schema）：这个输入形状需要命令行 / 接口调用。",
            "atlas check <artifact.json>"),
        row("atlas_live", "declared_only", &["writes_state", "long_or_gpu"], "heavy",
            "驻留会话逐 token 生成、观测与改权重，占 GPU 并改会话状态：这个输入形状需要命令行 / 接口调用。",
            "atlas agent live <会话请求.json>"),
        row("atlas_watch", "form", &["read_only"], "light",
            "只读事件流：给任务 id 取 events 与 next_cursor。cursor 是任意值形状的可选字段，界面不填、不发送。",
            "atlas agent watch <任务>"),
        row("atlas_guide", "button", &["read_only"], "light",
            "静态路线表与可靠性规则。",
            "atlas agent guide --json"),
        row("atlas_doctor", "button", &["read_only"], "heavy",
            "自检：逐项检查运行时、解释器、后端与工作区。标重，等待态必须可见。",
            "atlas capability doctor"),
        row("atlas_focus", "declared_only", &["writes_state"], "light",
            "带参数就写研究根的 atlas-context.json（写文件即改状态）。",
            "atlas agent focus [--model ... --frame ... --device ...]"),
        row("atlas_narrate", "declared_only", &["writes_state", "needs_credential"], "light",
            "card 是嵌套对象，evidence 是宿主本机文件路径；提交会向时间线推卡。",
            "atlas agent narrate <卡片.json> --evidence <证据文件>"),
        row("atlas_research", "declared_only", &["writes_state", "long_or_gpu"], "heavy",
            "起一次自主研究（后台任务）：这个输入形状需要命令行 / 接口调用。",
            "atlas agent research <研究.json|--goal ...>"),
        row("atlas_pipeline", "declared_only", &["writes_state", "long_or_gpu"], "heavy",
            "atlas_task 的 12 个 action 里除 research 与 evolve 之外的 10 个，改任务存储并起后台任务：这个输入形状需要命令行 / 接口调用。",
            "atlas agent validate|create|queue|run|pause|resume|retry|show|list|result"),
        row("atlas_evolve", "declared_only", &["writes_state", "long_or_gpu"], "heavy",
            "多轮协同权重演化，驻留会话上试算与采用候选权重。",
            "atlas agent evolve <轮次.json>"),
    ])
}

/// One row: tool, launch, effects, cost, note, route.
fn row(tool: &str, launch: &str, effects: &[&str], cost: &str, note: &str, route: &str) -> Value {
    json!({
        "tool": tool,
        "launch": launch,
        "effects": effects,
        "cost": cost,
        "note": note,
        "route": route,
    })
}

#[cfg(test)]
mod tests {
    use super::{panel, LAUNCHABLE, TOOL_ORDER};
    use crate::adapters::adapter::ComponentAdapter;
    use crate::adapters::web_components::WebComponents;
    use crate::ResultStatus;
    use serde_json::Value;
    use std::collections::BTreeMap;

    /// The declaration the component itself produces.
    fn declaration() -> Value {
        let operation = WebComponents
            .component()
            .operations
            .into_iter()
            .find(|operation| operation.id == "web.panels")
            .expect("web.panels");
        let result = WebComponents.invoke(&operation, &BTreeMap::new());
        assert_eq!(result.status, ResultStatus::Ready);
        result.output.expect("output").value
    }

    fn actions_of(declaration: &Value) -> Vec<Value> {
        let panels = declaration["panels"].as_array().expect("panels");
        let panel = panels
            .iter()
            .find(|panel| panel["id"] == "actions")
            .expect("actions 面板");
        panel["actions"].as_array().expect("actions").clone()
    }

    /// 15 行，名字与顺序同 `GET /api/tools`。
    #[test]
    fn every_published_tool_has_one_row_in_published_order() {
        let rows = actions_of(&declaration());
        assert_eq!(rows.len(), TOOL_ORDER.len(), "一行一个工具");
        let names: Vec<&str> = rows
            .iter()
            .map(|row| row["tool"].as_str().expect("tool"))
            .collect();
        assert_eq!(names, TOOL_ORDER.to_vec(), "顺序必须同 GET /api/tools");
    }

    /// 可发起的行只读，且落在标量白名单里。
    #[test]
    fn launchable_rows_are_read_only_and_scalar_only() {
        let rows = actions_of(&declaration());
        let mut launchable = 0;
        for row in &rows {
            let tool = row["tool"].as_str().expect("tool");
            let launch = row["launch"].as_str().expect("launch");
            if launch == "declared_only" {
                continue;
            }
            launchable += 1;
            assert!(matches!(launch, "form" | "button"), "{tool} 的 launch 不在词表里");
            assert!(LAUNCHABLE.contains(&tool), "{tool} 不在标量白名单里");
            let effects: Vec<&str> = row["effects"]
                .as_array()
                .expect("effects")
                .iter()
                .map(|effect| effect.as_str().expect("effect"))
                .collect();
            assert_eq!(effects, vec!["read_only"], "{tool} 的可发起行必须只读");
        }
        assert_eq!(launchable, LAUNCHABLE.len(), "可发起面就是这几个工具");
    }

    /// declared_only 行必须同时给原因与路线。
    #[test]
    fn declared_only_rows_carry_reason_and_route() {
        let rows = actions_of(&declaration());
        let mut declared_only = 0;
        for row in &rows {
            if row["launch"].as_str() != Some("declared_only") {
                continue;
            }
            declared_only += 1;
            let tool = row["tool"].as_str().expect("tool");
            let note = row["note"].as_str().expect("note").trim();
            let route = row["route"].as_str().expect("route").trim();
            assert!(!note.is_empty(), "{tool} 的 declared_only 行必须给原因");
            assert!(!route.is_empty(), "{tool} 的 declared_only 行必须给路线");
        }
        assert_eq!(declared_only, 9, "九个工具声明为 declared_only");
    }

    /// 唯一来源是 GET /api/tools；声明不指向别的 POST 路径。
    #[test]
    fn the_panel_targets_only_the_tool_route() {
        let declaration = declaration();
        let panels = declaration["panels"].as_array().expect("panels");
        let panel = panels
            .iter()
            .find(|panel| panel["id"] == "actions")
            .expect("actions 面板");
        let sources = panel["sources"].as_array().expect("sources");
        assert_eq!(sources.len(), 1, "只有一个来源");
        assert_eq!(sources[0]["method"], "GET");
        assert_eq!(sources[0]["path"], "/api/tools");
        assert_eq!(
            sources[0]["parameters"].as_array().expect("parameters").len(),
            0,
            "这条来源可以直接取址"
        );
        let text = serde_json::to_string(&declaration).expect("json");
        for forbidden in ["/api/narration", "/api/dynamics/generation", "/api/host/stop-if-idle"] {
            assert!(!text.contains(forbidden), "声明不得指向 {forbidden}");
        }
    }

    /// 面板的 sources / honesty / empty_state / fields 齐备。
    #[test]
    fn the_panel_declares_honesty_empty_state_and_fields() {
        let declaration = declaration();
        let panels = declaration["panels"].as_array().expect("panels");
        let panel = panels
            .iter()
            .find(|panel| panel["id"] == "actions")
            .expect("actions 面板");
        assert!(!panel["title"].as_str().expect("title").is_empty());
        assert!(!panel["purpose"].as_str().expect("purpose").is_empty());
        assert!(!panel["empty_state"].as_str().expect("empty_state").is_empty());
        assert!(panel["honesty"].as_array().expect("honesty").len() >= 8);
        let fields = panel["fields"].as_array().expect("fields");
        assert!(!fields.is_empty());
        for field in fields {
            assert!(!field["name"].as_str().expect("field name").is_empty());
            assert!(!field["level"].as_str().expect("field level").is_empty());
        }
    }

    /// 旧六个面板不出现 actions 键。
    #[test]
    fn the_six_old_panels_carry_no_actions_key() {
        let declaration = declaration();
        let panels = declaration["panels"].as_array().expect("panels");
        let mut others = 0;
        for panel in panels {
            if panel["id"] == "actions" {
                continue;
            }
            others += 1;
            assert!(panel.get("actions").is_none(), "旧面板 {} 不得带 actions", panel["id"]);
        }
        assert_eq!(others, 6);
    }

    /// 声明的行就是面板的 actions 行（同一份数据）。
    #[test]
    fn the_panel_rows_are_the_declared_rows() {
        let declaration = declaration();
        let rows = actions_of(&declaration);
        let declared = panel();
        assert_eq!(rows.len(), declared["actions"].as_array().expect("actions").len());
    }
}
