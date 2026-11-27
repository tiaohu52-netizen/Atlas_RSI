//! 协议行的语义检查。

use super::*;

/// 协议行顶层必须带协议键：请求带 op，响应带 bundle/done/error。
///
/// **为什么要有这条**：NDJSON 一行一件事（PROTOCOL §1）。
/// 顶层既没有 op、也没有响应键，说明这行的内容被摊平在顶层（少一层）或拼错了键名。
pub(crate) fn check_protocol_top_level_key(artifact: &Value) -> Vec<Violation> {
    let mut out = Vec::new();
    let map = match artifact.as_object() {
        Some(map) => map,
        None => return out,
    };
    let has_protocol_key = ["op", "bundle", "done", "error", "observe"]
        .iter()
        .any(|key| map.contains_key(*key));
    if !has_protocol_key {
        let keys: Vec<&str> = map.keys().map(|key| key.as_str()).collect();
        out.push(violation(
            ID_PROTO_TOP_KEY,
            TH_PROTO_TOP_KEY,
            FIX_PROTO_TOP_KEY,
            &format!("顶层键 = [{}]", keys.join(", ")),
        ));
    }
    out
}

/// 响应行不得多包一层：线上是 `{"done": {...}}`，不是 `{"done": {"done": {...}}}`。
///
/// **为什么单独一条**：externally tagged 的 struct 变体在 serde 下正是这个形状 ——
/// 它在类型上完全合法、只在**线上**多一层。schema 层能不能抓住取决于 schema 怎么渲染，
/// 语义层自己查一遍才是稳的。
pub(crate) fn check_protocol_response_single_layer(artifact: &Value) -> Vec<Violation> {
    let mut out = Vec::new();
    let map = match artifact.as_object() {
        Some(map) => map,
        None => return out,
    };
    for key in ["bundle", "done", "error", "observe"] {
        let inner = match map.get(key).and_then(|value| value.as_object()) {
            Some(inner) => inner,
            None => continue,
        };
        if inner.contains_key(key) {
            out.push(violation(
                ID_PROTO_SINGLE_LAYER,
                TH_PROTO_SINGLE_LAYER,
                FIX_PROTO_SINGLE_LAYER,
                &format!("{key}.{key}"),
            ));
        }
    }
    out
}

/// error 行的出错位置键名在线上是 `where`，不是 `location`。
///
/// **为什么 schema 抓不到**：`ErrorInfo.location` 是可选字段，而 atlas-core 不加
/// `deny_unknown_fields`（要能读进别人写的产物）⇒ 写成 `location` 时 serde 默默把它丢掉，
/// 位置信息消失却没有任何报错。这条规则把这种静默丢失变成显式违规。
pub(crate) fn check_protocol_error_location_key(artifact: &Value) -> Vec<Violation> {
    let mut out = Vec::new();
    let inner = match artifact.get("error").and_then(|value| value.as_object()) {
        Some(inner) => inner,
        None => return out,
    };
    if inner.contains_key("location") {
        out.push(violation(
            ID_PROTO_ERROR_WHERE,
            TH_PROTO_ERROR_WHERE,
            FIX_PROTO_ERROR_WHERE,
            "error.location",
        ));
    }
    out
}
