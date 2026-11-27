//! 产物种类识别。

use serde_json::Value;

use crate::report::KIND_PROTOCOL;

/// 猜产物种类：看 `schema` 字段（走 atlas-registry 的统一注册表，版本变了这里
/// 自动跟上）；NDJSON 响应行看是 `bundle` / `done` / `error` / `observe` 哪种。
pub fn detect_kind(artifact: &Value) -> Option<&'static str> {
    // 同类对象数组：只有全部元素同类才给种类；混排与空数组都不猜。
    if let Some(items) = artifact.as_array() {
        let first = items.first().and_then(detect_kind)?;
        return items
            .iter()
            .all(|item| detect_kind(item) == Some(first))
            .then_some(first);
    }
    if let Some(schema) = artifact.get("schema").and_then(|value| value.as_str()) {
        if let Some(kind) = atlas_registry::kind_of_schema(schema) {
            return Some(kind);
        }
    }
    let is_protocol_line = artifact.get("bundle").is_some()
        || artifact.get("done").is_some()
        || artifact.get("error").is_some()
        || artifact.get("observe").is_some();
    if is_protocol_line {
        return Some(KIND_PROTOCOL);
    }
    None
}
