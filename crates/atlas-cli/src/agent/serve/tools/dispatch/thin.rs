//! 参数信封校验：把一次工具调用的 `arguments` 解成该工具的参数类型。
//!
//! 契约：拒绝只来自已编译 `JsonSchema` 自己声明为不合法的取值，因此不比
//! `GET /api/tools` 发布的 `inputSchema` 更严；拒绝消息点名工具、点名字段，并给出
//! 该工具公布的字段清单（接受 / 必填 / 可选三行），字段清单与发布的 `inputSchema`
//! 同源。
//!
//! 公开项：`arguments_as`（`tools` 的每个工具入口用它把 `arguments` 解成参数类型）。
//! 内部判定：`inspect` 递归走已编译的 schema 节点，`accepted` 与 `field_lines` 产出字段清单。

use super::*;

use super::super::{listed, received};

// --- the thin envelopes -----------------------------------------------------
//
// The published inputSchema of the task-shaped tools is an envelope: the action
// plus that action's own arguments. The compiled contract below is unchanged and
// still decides what a legal call is; the envelope only decides what the caller
// has to read to make one.

/// 把一次工具调用的 `arguments` 解成该工具的参数类型。
///
/// 拒绝与信封层同一口径：点名工具、点名缺的字段，并给出该工具公布的字段清单。
/// serde 的英文原文（`missing field `id``）既不说是哪个工具，也没说该工具接受
/// 什么。字段清单取自已编译的 `JsonSchema`，与 `GET /api/tools` 发布的
/// `inputSchema` 同源，因此不会与目录漂移。
pub(in crate::agent::serve::tools) fn arguments_as<T: DeserializeOwned + JsonSchema>(
    tool: Tool,
    arguments: Value,
) -> Result<T, Fault> {
    let label = tool.label();
    let (properties, required) = accepted::<T>();
    let fields = field_lines(&properties, &required);
    if !arguments.is_object() {
        return Err(Fault::Usage(format!(
            "{label} 的参数必须是 JSON 对象，收到：{arguments}。\n{fields}\n{}",
            contract(&label)
        )));
    }
    if let Some(detail) = precheck::<T>(&arguments) {
        return Err(Fault::Usage(format!(
            "{label} 参数不合法：{detail}。\n{fields}\n{}",
            contract(&label)
        )));
    }
    serde_json::from_value(arguments).map_err(|error| {
        Fault::Usage(format!(
            "{label} 参数不合法：{}。\n{fields}\n{}",
            envelope::describe(&error.to_string()),
            contract(&label)
        ))
    })
}

/// 该工具公布的全部字段名与必填字段名。
pub(super) fn accepted<T: JsonSchema>() -> (Vec<String>, Vec<String>) {
    let schema = serde_json::to_value(schemars::schema_for!(T)).unwrap_or(Value::Null);
    (names(schema.get("properties")), names(schema.get("required")))
}

/// 完整契约该去哪里读：与 `GET /api/tools` 发布的 inputSchema 是同一份。
fn contract(label: &str) -> String {
    format!("完整契约：GET /api/tools 里 {label} 的 inputSchema（MCP 客户端 initialize 之后读到同一份）")
}

/// 按已编译的 `JsonSchema` 预检一次：serde 的类型错误不带字段名，这里补上定位。
///
/// 预检只拒绝 schema 自己声明为不合法的取值，因此不会比发布的 `inputSchema` 更
/// 严：闭合的对象（`additionalProperties: false`，即带 `deny_unknown_fields` 的
/// 结构体）拒绝未公布字段，其它节点按 `type`、`required`、`enum` 判。
fn precheck<T: JsonSchema>(arguments: &Value) -> Option<String> {
    let schema = serde_json::to_value(schemars::schema_for!(T)).ok()?;
    inspect(&schema, &schema, arguments, "")
}

/// 带标签的联合预检：请求体带着标签时，只判标签命中的那一支。
///
/// 薄信封只公布 `action` 与参数清单，字段类型从编译好的契约里读；判出的位置
/// 沿请求体本身的字段名书写（`attempt`、`parallel`）。
pub(in crate::agent::serve::tools) fn precheck_tagged<T: JsonSchema>(
    arguments: &Value,
    tag: &str,
) -> Option<String> {
    let schema = serde_json::to_value(schemars::schema_for!(T)).ok()?;
    let branches = schema
        .get("oneOf")
        .or_else(|| schema.get("anyOf"))
        .and_then(Value::as_array)?;
    let label = arguments.get(tag).and_then(Value::as_str)?;
    let branch = branches.iter().find(|branch| {
        branch
            .get("properties")
            .and_then(|properties| properties.get(tag))
            .and_then(|field| field.get("enum"))
            .and_then(Value::as_array)
            .is_some_and(|allowed| allowed.iter().any(|option| option.as_str() == Some(label)))
    })?;
    if let Some(body) = delegation(&schema, branch, tag) {
        // 信封自己的标签不属于被引用的契约：判之前从取值里去掉。
        let mut judged = arguments.clone();
        if let Some(object) = judged.as_object_mut() {
            object.remove(tag);
        }
        return inspect(&schema, &body, &judged, "");
    }
    if branch.get("allOf").is_some()
        || branch.get("$ref").is_some()
        || branch.get("anyOf").is_some()
        || branch.get("oneOf").is_some()
    {
        return None;
    }
    inspect(&schema, branch, arguments, "")
}

/// 分支把请求体委托给本地引用时，返回要判定的节点。
///
/// 只有「分支自带的字段只有标签」时才展开：委托可能是单个本地 `$ref`，也可能是
/// 一组纯本地引用的 `anyOf` ——这正是 untagged 请求联合体在信封里发布的形状。
/// 其它形状交回 serde 终判，避免在没看懂形状时误伤合法调用。
fn delegation(root: &Value, branch: &Value, tag: &str) -> Option<Value> {
    let only_tag = |value: Option<&Value>| -> bool {
        match value {
            Some(Value::Array(items)) => items
                .iter()
                .filter_map(Value::as_str)
                .all(|name| name == tag),
            Some(Value::Object(fields)) => fields.keys().all(|name| name == tag),
            None => true,
            Some(_) => false,
        }
    };
    if !only_tag(branch.get("properties")) || !only_tag(branch.get("required")) {
        return None;
    }
    if let Some(kind) = branch.get("type") {
        if kind.as_str() != Some("object") {
            return None;
        }
    }
    // 约束只认 properties / required / allOf / anyOf / oneOf / $ref / type；
    // title、description、examples 这类注解不参与合法性判定。遇到不认识的关键字
    // 就交回 serde。
    for key in branch.as_object()?.keys() {
        if !matches!(
            key.as_str(),
            "properties"
                | "required"
                | "allOf"
                | "anyOf"
                | "oneOf"
                | "$ref"
                | "type"
                | "title"
                | "description"
                | "examples"
                | "default"
                | "readOnly"
                | "writeOnly"
                | "deprecated"
                | "$comment"
        ) {
            return None;
        }
    }
    if let Some(reference) = branch.get("$ref").and_then(Value::as_str) {
        return resolve(root, reference).cloned();
    }
    if let Some(union) = branch
        .get("anyOf")
        .or_else(|| branch.get("oneOf"))
        .and_then(Value::as_array)
    {
        let mut parts: Vec<Value> = Vec::new();
        for part in union {
            delegated_reference(root, part)?;
            parts.push(part.clone());
        }
        if parts.is_empty() {
            return None;
        }
        return Some(json!({"anyOf": parts}));
    }
    let parts = branch.get("allOf")?.as_array()?;
    if parts.len() != 1 {
        return None;
    }
    let reference = parts[0].get("$ref").and_then(Value::as_str)?;
    resolve(root, reference).cloned()
}

/// 一个纯本地引用包装：直接 `$ref`，或长度为 1 的 `allOf[$ref]`。
/// 包装上只允许注解关键字；解析不到的引用不算。
fn delegated_reference(root: &Value, part: &Value) -> Option<()> {
    let reference = match part.get("$ref").and_then(Value::as_str) {
        Some(reference) => reference,
        None => {
            let parts = part.get("allOf")?.as_array()?;
            if parts.len() != 1 {
                return None;
            }
            parts[0].get("$ref").and_then(Value::as_str)?
        }
    };
    for key in part.as_object()?.keys() {
        if !matches!(
            key.as_str(),
            "$ref"
                | "allOf"
                | "title"
                | "description"
                | "examples"
                | "default"
                | "readOnly"
                | "writeOnly"
                | "deprecated"
                | "$comment"
        ) {
            return None;
        }
    }
    resolve(root, reference)?;
    Some(())
}

/// 一个 schema 节点对一份取值的判定：`None` 合法，`Some` 是中文拒绝理由。
fn inspect(root: &Value, schema: &Value, value: &Value, path: &str) -> Option<String> {
    if let Some(reference) = schema.get("$ref").and_then(Value::as_str) {
        // 解析不到的引用不判：宁可漏判，也不误伤合法调用。
        return resolve(root, reference).and_then(|target| inspect(root, target, value, path));
    }
    if let Some(branches) = schema.get("allOf").and_then(Value::as_array) {
        for branch in branches {
            if let Some(detail) = inspect(root, branch, value, path) {
                return Some(detail);
            }
        }
    }
    if let Some(branches) = schema
        .get("anyOf")
        .or_else(|| schema.get("oneOf"))
        .and_then(Value::as_array)
    {
        let mut first = None;
        for branch in branches {
            match inspect(root, branch, value, path) {
                None => return None,
                Some(detail) => {
                    if first.is_none() {
                        first = Some(detail);
                    }
                }
            }
        }
        if let Some(detail) = discriminator(branches, value, path) {
            return Some(detail);
        }
        return first;
    }
    if let Some(kinds) = schema.get("type") {
        if !accepts(kinds, value) {
            return Some(mismatch(path, value, &kinds_text(kinds)));
        }
    }
    if let Some(allowed) = schema.get("enum").and_then(Value::as_array) {
        if !allowed.iter().any(|option| option == value) {
            return Some(format!(
                "字段 {} 收到{}，该字段只接受：{}",
                target(path),
                arrived(value),
                allowed
                    .iter()
                    .filter_map(Value::as_str)
                    .collect::<Vec<_>>()
                    .join("、")
            ));
        }
    }
    match value {
        Value::Object(fields) => {
            let properties = schema.get("properties").and_then(Value::as_object);
            let additional = schema.get("additionalProperties");
            if !accepts_more(additional) {
                let extra = fields
                    .keys()
                    .find(|key| !properties.is_some_and(|list| list.contains_key(key.as_str())));
                if let Some(key) = extra {
                    return Some(format!("未知字段 {}", quoted(&child(path, key))));
                }
            }
            match (properties, additional) {
                (Some(list), _) => {
                    for (key, subschema) in list {
                        if let Some(item) = fields.get(key) {
                            if let Some(detail) = inspect(root, subschema, item, &child(path, key)) {
                                return Some(detail);
                            }
                        }
                    }
                }
                (None, Some(subschema)) => {
                    for (key, item) in fields {
                        if let Some(detail) = inspect(root, subschema, item, &child(path, key)) {
                            return Some(detail);
                        }
                    }
                }
                (None, None) => {}
            }
            // 已给的字段先判类型：调用方拿到的坏值比「还缺哪个字段」更该被点名。
            if let Some(required) = schema.get("required").and_then(Value::as_array) {
                for name in required.iter().filter_map(Value::as_str) {
                    if !fields.contains_key(name) {
                        return Some(format!("缺少必填字段 {}", quoted(&child(path, name))));
                    }
                }
            }
            None
        }
        Value::Array(items) => {
            if let Some(element) = schema.get("items") {
                for (index, item) in items.iter().enumerate() {
                    if let Some(detail) = inspect(root, element, item, &format!("{path}[{index}]")) {
                        return Some(detail);
                    }
                }
            }
            None
        }
        _ => None,
    }
}

/// 内联标签枚举（`kind` 是判别键）：未知标签值得点名，而不是报某个分支缺字段。
fn discriminator(branches: &[Value], value: &Value, path: &str) -> Option<String> {
    let tag = value.get("kind")?.as_str()?;
    let mut allowed: Vec<String> = Vec::new();
    let tags = branches.iter().filter_map(|branch| {
        branch.get("properties")?.get("kind")?.get("enum")?.as_array()
    });
    for name in tags.flatten().filter_map(Value::as_str) {
        if !allowed.iter().any(|seen| seen == name) {
            allowed.push(name.to_string());
        }
    }
    if allowed.is_empty() || allowed.iter().any(|name| name == tag) {
        return None;
    }
    Some(format!(
        "字段 {} 的取值 {} 不在允许范围内，允许：{}",
        target(&child(path, "kind")),
        quoted(tag),
        allowed.join("、")
    ))
}

/// `#/definitions/<name>` 这样的本地引用。
fn resolve<'a>(root: &'a Value, reference: &str) -> Option<&'a Value> {
    let path = reference.strip_prefix("#/")?;
    let mut node = root;
    for step in path.split('/') {
        node = node.get(step)?;
    }
    Some(node)
}

/// `additionalProperties: false` 之外都算允许追加键。
fn accepts_more(additional: Option<&Value>) -> bool {
    !matches!(additional, Some(Value::Bool(false)))
}

/// `type` 可以是单名或名单，名单里任一命中即合法。
fn accepts(kinds: &Value, value: &Value) -> bool {
    match kinds {
        Value::String(kind) => matches_kind(kind, value),
        Value::Array(items) => items
            .iter()
            .filter_map(Value::as_str)
            .any(|kind| matches_kind(kind, value)),
        _ => true,
    }
}

fn matches_kind(kind: &str, value: &Value) -> bool {
    match kind {
        "string" => value.is_string(),
        "integer" => value.is_i64() || value.is_u64(),
        "number" => value.is_number(),
        "boolean" => value.is_boolean(),
        "array" => value.is_array(),
        "object" => value.is_object(),
        "null" => value.is_null(),
        _ => true,
    }
}

/// 类型名说成中文；空名单退回一句不点名的说明。
fn kinds_text(kinds: &Value) -> String {
    let names: Vec<&str> = match kinds {
        Value::String(kind) => vec![kind.as_str()],
        Value::Array(items) => items.iter().filter_map(Value::as_str).collect(),
        _ => Vec::new(),
    };
    let words: Vec<&str> = names.iter().map(|kind| kind_word(*kind)).collect();
    if words.is_empty() {
        "该字段公布的类型".to_string()
    } else {
        words.join(" 或 ")
    }
}

fn kind_word(kind: &str) -> &'static str {
    match kind {
        "string" => "字符串",
        "integer" => "整数",
        "number" => "数字",
        "boolean" => "布尔值",
        "array" => "数组",
        "object" => "对象",
        "null" => "null",
        _ => "该字段公布的类型",
    }
}


fn mismatch(path: &str, value: &Value, want: &str) -> String {
    format!("字段 {} 的类型不对：收到{}，需要{want}", target(path), arrived(value))
}

fn arrived(value: &Value) -> String {
    received(value)
}

/// 点位：顶层字段直接写名字，嵌套写 `a.b`，数组元素写 `a[0]`。
fn child(path: &str, key: &str) -> String {
    if path.is_empty() {
        key.to_string()
    } else {
        format!("{path}.{key}")
    }
}

fn target(path: &str) -> String {
    if path.is_empty() {
        "参数".to_string()
    } else {
        format!("{}", quoted(path))
    }
}

/// 反引号包住的名字：消息里点名一个字段，不与正文粘连。
fn quoted(name: &str) -> String {
    format!("\x60{name}\x60")
}

/// `properties` 是对象、`required` 是数组，两种都读成名称列表。
pub(super) fn names(value: Option<&Value>) -> Vec<String> {
    match value {
        Some(Value::Object(map)) => map.keys().cloned().collect(),
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect(),
        _ => Vec::new(),
    }
}

/// 三行字段清单：接受、必填、可选。空清单写「无」，不写空串。
fn field_lines(properties: &[String], required: &[String]) -> String {
    let optional: Vec<String> = properties
        .iter()
        .filter(|name| !required.iter().any(|field| field == *name))
        .cloned()
        .collect();
    format!(
        "该工具接受的字段：{}\n必填字段：{}\n可选字段：{}",
        listed(properties),
        listed(required),
        listed(&optional)
    )
}


