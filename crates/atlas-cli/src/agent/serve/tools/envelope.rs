//! Thin envelopes for the task-shaped MCP tools.
//!
//! Every MCP client pays for the whole tool surface when it connects: every
//! published `inputSchema` goes into the model's context. The task-shaped
//! tools used to publish their whole program schema (`atlas_task` alone was
//! about 50 KB), which bought nothing: the server validates against the same
//! compiled contract either way.
//!
//! So the published schema is an envelope — `action` plus that action's own
//! arguments, one line of required fields per action. The full contract stays
//! compiled in Rust and is served by `atlas_schema`. A rejected call names
//! the offending field, lists the required fields, shows one legal example and
//! points at the contract.

use crate::Fault;
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde_json::{json, Map, Value};

use super::{listed, received};

/// One action of an envelope tool.
pub(super) struct Action {
    /// The action name the caller writes.
    pub name: &'static str,
    /// Fields the action cannot run without.
    pub required: &'static [&'static str],
    /// Fields the action accepts but does not need.
    pub optional: &'static [&'static str],
    /// What the required fields depend on, when they depend on the request shape.
    pub note: &'static str,
    /// One minimal legal call.
    pub example: &'static str,
    /// The schema id that carries this action's full contract.
    pub contract: &'static str,
    /// Reject fields outside `required` and `optional`.
    pub strict: bool,
}

/// The published envelope: `action` plus the fields every action takes.
///
/// The schema is closed: a key outside `properties` is not a parameter of any
/// action. Per-action required and optional fields are published machine-readably
/// in `x-atlas-actions`, so a caller can read one action's field list without
/// parsing prose; the compiled contract still decides what a legal call is.
pub(super) fn schema(actions: &[Action]) -> Value {
    let mut properties = Map::new();
    properties.insert(
        "action".into(),
        json!({
            "type": "string",
            "enum": actions.iter().map(|action| action.name).collect::<Vec<_>>(),
        }),
    );
    properties.insert(
        "arguments".into(),
        json!({
            "type": "object",
            "description": "该 action 的参数；与顶层平铺等价",
        }),
    );
    for field in action_fields(actions) {
        properties.entry(field).or_insert_with(|| json!({}));
    }
    let per_action: Map<String, Value> = actions
        .iter()
        .map(|action| {
            (
                action.name.to_string(),
                json!({
                    "required": action.required,
                    "optional": action.optional,
                }),
            )
        })
        .collect();
    json!({
        "type": "object",
        "description": "薄信封：action 决定做什么，其余字段是该 action 的参数（可平铺在顶层，也可放进 arguments 对象）。每个 action 的必填与可选字段见 x-atlas-actions；完整契约用 atlas_schema 取；参数不合法时错误会点名缺哪个字段并给出合法样例。",
        "properties": properties,
        "required": ["action"],
        "additionalProperties": false,
        "x-atlas-actions": Value::Object(per_action),
    })
}

/// 动作表里出现过的全部参数名，不含信封自己的 `action` 与 `arguments`。
fn action_fields(actions: &[Action]) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    for action in actions {
        for field in action.required.iter().chain(action.optional.iter()) {
            let field = field.to_string();
            if !names.contains(&field) {
                names.push(field);
            }
        }
    }
    names
}

/// 任一 action 下能接受的字段名：`action`、`arguments` 与动作表的并集。
fn union_fields(actions: &[Action]) -> Vec<String> {
    let mut names: Vec<String> = vec!["action".to_string(), "arguments".to_string()];
    for field in action_fields(actions) {
        if !names.contains(&field) {
            names.push(field);
        }
    }
    names
}

/// The action spec a rejection message quotes.
fn spec(action: &Action) -> Value {
    json!({
        "action": action.name,
        "required": action.required,
        "optional": action.optional,
        "note": action.note,
        "example": action.example,
        "contract": action.contract,
    })
}

/// The action names a tool accepts.
fn names(actions: &[Action]) -> Vec<&str> {
    actions.iter().map(|action| action.name).collect()
}

/// Split one call into the action it names and the arguments it carries.
///
/// The nested form (`{"action": ..., "arguments": {...}}`) is accepted as
/// well: the same call, written the way a client that keeps its arguments
/// apart tends to write it.
pub(super) fn resolve(
    tool: &str,
    actions: &[Action],
    arguments: Value,
) -> Result<(Value, Value), Fault> {
    let mut merged = match arguments {
        Value::Object(map) => map,
        other => {
            return Err(Fault::Usage(format!(
                "{tool} 的参数必须是 JSON 对象，收到：{}。\n该工具接受的字段：{}\n必填字段：action\n可选字段：{}\n完整契约：GET /api/tools 里 {tool} 的 inputSchema（MCP 客户端 initialize 之后读到同一份）；各 action 的完整契约用 atlas_schema 取",
                received(&other),
                listed(&union_fields(actions)),
                listed(&action_fields(actions)),
            )))
        }
    };
    if let Some(Value::Object(nested)) = merged.remove("arguments") {
        for (key, value) in nested {
            merged.entry(key).or_insert(value);
        }
    }
    let name = match merged.get("action") {
        Some(Value::String(name)) => name.clone(),
        Some(other) => {
            return Err(Fault::Usage(format!(
                "{tool} 的参数 `action` 存在但类型不对：收到{}，需要字符串。可用 action：{}。",
                received(other),
                names(actions).join(", ")
            )));
        }
        None => {
            return Err(Fault::Usage(format!(
                "{tool} 缺少 action。可用 action：{}。",
                names(actions).join(", ")
            )));
        }
    };
    let action = match actions.iter().find(|action| action.name == name.as_str()) {
        Some(action) => action,
        None => {
            let names = names(actions);
            return Err(Fault::Usage(format!(
                "{tool} 没有 action `{name}`。可用 action：{}。",
                names.join(", ")
            )));
        }
    };
    let spec = spec(action);
    if action.strict {
        let mut allowed: Vec<&str> = vec!["action"];
        allowed.extend(action.required.iter().copied());
        allowed.extend(action.optional.iter().copied());
        for key in merged.keys() {
            if !allowed.contains(&key.as_str()) {
                return Err(rejection(
                    tool,
                    spec.clone(),
                    &format!("未知字段 `{key}`"),
                ));
            }
        }
    }
    for field in action.required {
        if !merged.contains_key(*field) {
            return Err(rejection(
                tool,
                spec.clone(),
                &format!("缺少必填字段 `{field}`"),
            ));
        }
    }
    Ok((spec, Value::Object(merged)))
}

/// Name the offending field, list what the action needs, and point at the contract.
pub(super) fn rejection(tool: &str, spec: Value, detail: &str) -> Fault {
    let action = spec["action"].as_str().unwrap_or_default();
    let required = fields(&spec["required"]);
    let optional = fields(&spec["optional"]);
    let example = spec["example"].as_str().unwrap_or_default();
    let contract = spec["contract"].as_str().unwrap_or_default();
    Fault::Usage(format!(
        "{tool} 参数不合法（action={action}）：{detail}。\n该 action 的必填字段：{required}\n可选字段：{optional}\n最小合法样例：{example}\n完整契约：atlas_schema{{schema:\"{contract}\"}}"
    ))
}

/// 把一个信封调用解成该 action 的参数类型。
///
/// 信封只公布 `action` 与参数清单，字段类型在编译好的契约里；serde 的类型错误
/// 只带取值、不带字段名。这里先按契约沿请求体的实际字段预检，再交给 serde 终判。
pub(super) fn deserialize<T: DeserializeOwned + JsonSchema>(
    tool: &str,
    spec: Value,
    merged: Value,
) -> Result<T, Fault> {
    if let Some(detail) = super::dispatch::precheck_tagged::<T>(&merged, "action") {
        return Err(rejection(tool, spec, &detail));
    }
    serde_json::from_value(merged)
        .map_err(|error| rejection(tool, spec, &describe(&error.to_string())))
}

/// The field names a spec lists.
fn fields(list: &Value) -> String {
    let names = list
        .as_array()
        .map(|fields| {
            fields
                .iter()
                .filter_map(|field| field.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        })
        .unwrap_or_default();
    if names.is_empty() {
        "无".to_string()
    } else {
        names
    }
}

/// Say what serde objected to, in the caller's language.
///
/// Every shape serde can produce has a Chinese sentence here: the caller reads
/// what arrived and what the field needs. A shape that grows later still degrades
/// to a sentence about the received value, so the fallback never echoes serde.
pub(super) fn describe(detail: &str) -> String {
    let lines: Vec<String> = detail
        .lines()
        .filter(|line| !line.is_empty())
        .map(explain)
        .collect();
    if lines.is_empty() {
        return "参数不符合该字段公布的取值".to_string();
    }
    lines.join("；")
}

/// One serde message, in the caller's language.
fn explain(line: &str) -> String {
    let line = without_location(line);
    if let Some(field) = between(line, "missing field `") {
        return format!("缺少必填字段 `{field}`");
    }
    if let Some(field) = between(line, "unknown field `") {
        return format!("未知字段 `{field}`");
    }
    if let Some(variant) = between(line, "unknown variant `") {
        return format!("未知 action `{variant}`");
    }
    if let Some(field) = between(line, "duplicate field `") {
        return format!("字段 `{field}` 重复出现");
    }
    for prefix in ["invalid type: ", "invalid value: "] {
        if let Some(rest) = line.strip_prefix(prefix) {
            return mismatch(rest);
        }
    }
    if let Some(rest) = line.strip_prefix("invalid length ") {
        let parts: Vec<&str> = rest.splitn(2, ", expected ").collect();
        let length = parts[0].trim();
        let want = parts.get(1).copied().unwrap_or_default();
        return format!("长度 {length} 不对，需要{}", expectation(want));
    }
    let _ = line;
    "参数不符合该字段公布的取值".to_string()
}

/// The位置 tail serde appends, dropped: the field name already locates the value.
fn without_location(line: &str) -> &str {
    match line.find(" at line ") {
        Some(index) => &line[..index],
        None => line,
    }
}

/// `invalid type` / `invalid value`: what arrived and what the field needs.
fn mismatch(rest: &str) -> String {
    match rest.split_once(", expected ") {
        Some((got, want)) => format!("收到{}，需要{}", arrived(got), expectation(want)),
        None => format!("收到{}，需要该字段公布的取值", arrived(rest)),
    }
}

/// The received value, said the way a Chinese reader parses it.
fn arrived(got: &str) -> String {
    let got = got.trim();
    if let Some(rest) = got.strip_prefix("integer ") {
        return format!("整数 {}", bare(rest));
    }
    if let Some(rest) = got.strip_prefix("floating point ") {
        return format!("浮点数 {}", bare(rest));
    }
    if let Some(rest) = got.strip_prefix("string ") {
        return format!("字符串 {}", bare(rest));
    }
    if let Some(rest) = got.strip_prefix("boolean ") {
        return format!("布尔值 {}", bare(rest));
    }
    match got {
        "null" => "null".to_string(),
        "sequence" => "数组".to_string(),
        "map" => "对象".to_string(),
        "unit value" => "null".to_string(),
        _ => "不在允许范围内的值".to_string(),
    }
}

/// The literal serde quotes: `123` or "yes", kept verbatim.
fn bare(text: &str) -> String {
    text.trim().trim_matches('`').to_string()
}

/// What the field needs, named in Chinese.
fn expectation(want: &str) -> String {
    let want = want.trim();
    if let Some(name) = want.strip_prefix("struct ") {
        let name = name.trim();
        if let Some((name, tail)) = name.split_once(" with ") {
            let count = tail.split_whitespace().next().unwrap_or("");
            return format!("对象 {name}（{count} 个字段）");
        }
        return format!("对象 {name}");
    }
    if let Some(name) = want.strip_prefix("internally tagged enum ") {
        return format!("带 kind 标签的 {name} 对象");
    }
    let kind = want
        .strip_prefix("a ")
        .or_else(|| want.strip_prefix("an "))
        .unwrap_or(want);
    match kind {
        "string" => "字符串".to_string(),
        "string or null" => "字符串或 null".to_string(),
        "integer" => "整数".to_string(),
        "integer or null" => "整数或 null".to_string(),
        "u8" | "u16" | "u32" | "u64" | "u128" | "usize" | "i8" | "i16" | "i32" | "i64"
        | "i128" => "整数".to_string(),
        "f32" | "f64" => "数字".to_string(),
        "boolean" => "布尔值".to_string(),
        "sequence" => "数组".to_string(),
        "map" => "对象".to_string(),
        "path string" => "路径字符串".to_string(),
        "json object" => "对象".to_string(),
        _ if kind.contains("string") => "字符串".to_string(),
        _ if kind.contains("map") => "对象".to_string(),
        _ => "该字段公布的取值".to_string(),
    }
}

/// The word serde put between two backticks.
fn between<'a>(detail: &'a str, prefix: &str) -> Option<&'a str> {
    let rest = detail.strip_prefix(prefix)?;
    let end = rest.find('`')?;
    Some(&rest[..end])
}
