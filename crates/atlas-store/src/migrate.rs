//! v1 快照清单到 v2 的迁移。

use serde_json::{json, Map, Value};

use super::*;

/// 按 schema 字段选择迁移路径（PROTOCOL §2：schema 决定迁移路径）。
pub fn migrate(old: &Value) -> Result<Value> {
    let schema = old
        .get("schema")
        .and_then(Value::as_str)
        .ok_or(StoreError::MissingField("schema"))?;
    match schema {
        SCHEMA_SNAPSHOT_V1 => migrate_v1_to_v2(old),
        SCHEMA_SNAPSHOT_V2 => Ok(old.clone()),
        other => Err(StoreError::UnsupportedSchema(other.to_string())),
    }
}

/// v1 → v2：`bundles` 从文件名数组变成 `{key: digest}` 映射。
///
/// v1 只留了文件名，摘要只能从文件名本身认出来；认不出就报错，
/// 不填一个猜出来的摘要 —— 错的摘要比缺失更危险，它会让引用指向别的东西。
pub fn migrate_v1_to_v2(old: &Value) -> Result<Value> {
    migrate_v1_to_v2_with(old, |_| None)
}

/// 带解析器的 v1 → v2。
///
/// 解析器负责「文件名 → 摘要」；库里有文件时可以用文件内容算，见 `Store::migrate_snapshot`。
pub fn migrate_v1_to_v2_with<F>(old: &Value, mut resolve: F) -> Result<Value>
where
    F: FnMut(&str) -> Option<Digest>,
{
    let entries = match old.get("bundles") {
        Some(Value::Array(items)) => items.clone(),
        Some(Value::Object(_)) => {
            // 已经是映射形态：只把 schema 提到 v2。
            let mut out = old.clone();
            if let Some(obj) = out.as_object_mut() {
                obj.insert("schema".to_string(), json!(SCHEMA_SNAPSHOT_V2));
            }
            return Ok(out);
        }
        Some(_) => {
            return Err(StoreError::InvalidField(
                "v1 的 bundles 必须是文件名数组".to_string(),
            ))
        }
        None => return Err(StoreError::MissingField("bundles")),
    };

    let mut bundles = Map::new();
    for item in entries {
        let name = item.as_str().ok_or_else(|| {
            StoreError::InvalidField("v1 的 bundles 元素必须是文件名字符串".to_string())
        })?;
        let digest = v1_embedded_digest(name)
            .or_else(|| resolve(name))
            .ok_or_else(|| StoreError::Migration(format!("无法从 v1 条目解析出摘要：{name}")))?;
        let key = v1_key(name);
        if bundles.insert(key.clone(), json!(digest.0)).is_some() {
            return Err(StoreError::Migration(format!(
                "v1 条目解析出的 key 冲突：{key}"
            )));
        }
    }

    let n_bundles = bundles.len();
    let mut out = old.clone();
    if let Some(obj) = out.as_object_mut() {
        obj.insert("schema".to_string(), json!(SCHEMA_SNAPSHOT_V2));
        obj.insert("bundles".to_string(), Value::Object(bundles));
        // n_bundles 是派生量：映射里有几个就是几个，不沿用 v1 的旧数。
        obj.insert("n_bundles".to_string(), json!(n_bundles));
        // 快照 id：v1 叫 id 的，搬到 v2 的 snapshot_id。
        if !obj.contains_key("snapshot_id") {
            if let Some(id) = obj.get("id").cloned() {
                obj.insert("snapshot_id".to_string(), id);
            }
        }
    }
    Ok(out)
}

/// v1 条目对应的 key：文件名去掉已知扩展名；带 `@` 的形式取 `@` 前半。
fn v1_key(name: &str) -> String {
    match name.rsplit_once('@') {
        Some((key, _)) if !key.is_empty() => key.to_string(),
        _ => strip_known_ext(name).to_string(),
    }
}

/// v1 文件名里自带的摘要（64 位小写 hex）。
fn v1_embedded_digest(name: &str) -> Option<Digest> {
    if let Some((_, tail)) = name.rsplit_once('@') {
        if is_hex64(tail) {
            return Some(Digest(tail.to_string()));
        }
    }
    let stem = strip_known_ext(name);
    if is_hex64(stem) {
        return Some(Digest(stem.to_string()));
    }
    None
}

/// 去掉已知扩展名。
fn strip_known_ext(name: &str) -> &str {
    for ext in [".json", ".bin", ".npz"] {
        if let Some(stem) = name.strip_suffix(ext) {
            return stem;
        }
    }
    name
}
