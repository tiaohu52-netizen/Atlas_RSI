//! RSI 科学主张的运行时证书发射点。
//!
//! 每份证书把一个运行时读数投影成可判定的记录：主张 id、实测值、期望真值、
//! 声明容差、判定口径与产生它的命令。判定口径用字段与关系词表表示，由形式化侧消费。
//!
//! 判定口径的词表：`metric` 对选中测量里的 `field` 按 `relation` 与 `value` 比较
//! （`eq` = 差不超过 `tolerance`；`neq` = 差超过 `tolerance`；`lt` / `gt` 是严格比较
//! 且 `tolerance` 作为余量；`le` / `ge` 是含余量的非严格比较），`chain` 按 `subjects`
//! 的顺序逐个比较，`all_of` 是上述条目的合取。测量的 `select` 按 `scope` 标签或
//! `subject` 身份选中要比较的行。

use std::fs;
use std::path::Path;

use serde_json::{json, Value};

use crate::rsi::env::RsiError;
use crate::rsi::exact_rational::exact_rational;

mod dynamics;
mod substrate;
mod surfaces;
mod virtual_model;

/// 证书的自标识。
pub const ARTIFACT_CLAIM_CERTIFICATE: &str = "rsi_claim_certificate";
/// 索引的自标识。
pub const ARTIFACT_CLAIM_CERTIFICATE_INDEX: &str = "rsi_claim_certificate_index";
/// 产生证书的命令。
pub const EMIT_COMMAND: &str =
    "cargo test -p atlas-recursion --lib rsi::claim_certificate -- --ignored --nocapture";

/// 一次发射的上下文：输出目录与主张前缀筛选。
pub(crate) struct Emission {
    directory: String,
    only: Vec<String>,
}

impl Emission {
    pub(crate) fn new(directory: &str, only: Vec<String>) -> Self {
        Self {
            directory: directory.to_string(),
            only,
        }
    }

    /// 本次发射是否包含该主张。
    pub(crate) fn selects(&self, claim_id: &str) -> bool {
        self.only.is_empty()
            || self
                .only
                .iter()
                .any(|prefix| claim_id.starts_with(prefix.as_str()))
    }

    /// 产生该证书的命令。
    pub(crate) fn command(&self) -> String {
        format!("ATLAS_CLAIM_CERT_DIR={} {EMIT_COMMAND}", self.directory)
    }
}

/// 实测读数的精确展开。
pub(crate) fn rational(value: f64) -> Result<String, RsiError> {
    exact_rational(value)
}

/// 期望真值与声明容差。
pub(crate) fn expectation(value: &str, tolerance: &str) -> Value {
    json!({"value": value, "tolerance": tolerance})
}

/// 一行测量：`subject` 是行身份，`scope` 是参与筛选的标签。
pub(crate) fn measurement(subject: &str, scope: &[&str], fields: Value) -> Value {
    let mut object = match fields {
        Value::Object(map) => map,
        _ => serde_json::Map::new(),
    };
    object.insert("subject".into(), Value::from(subject));
    object.insert(
        "scope".into(),
        Value::from(scope.iter().map(|tag| Value::from(*tag)).collect::<Vec<_>>()),
    );
    Value::Object(object)
}

/// 按 `scope` 标签选中测量的数值比较。
pub(crate) fn metric(scope: &[&str], field: &str, relation: &str, value: &str) -> Value {
    metric_with_tolerance(scope, field, relation, value, "0")
}

/// 带声明容差的按 `scope` 数值比较。
pub(crate) fn metric_with_tolerance(
    scope: &[&str],
    field: &str,
    relation: &str,
    value: &str,
    tolerance: &str,
) -> Value {
    json!({
        "kind": "metric",
        "select": {"scope": scope},
        "field": field,
        "relation": relation,
        "value": value,
        "tolerance": tolerance,
        "value_kind": "rational",
    })
}

/// 按 `subject` 身份选中测量的数值比较。
pub(crate) fn metric_on(subject: &str, field: &str, relation: &str, value: &str) -> Value {
    json!({
        "kind": "metric",
        "select": {"subject": [subject]},
        "field": field,
        "relation": relation,
        "value": value,
        "tolerance": "0",
        "value_kind": "rational",
    })
}

/// 按 `subject` 身份选中测量的文本比较。
pub(crate) fn text_metric_on(subject: &str, field: &str, value: &str) -> Value {
    json!({
        "kind": "metric",
        "select": {"subject": [subject]},
        "field": field,
        "relation": "eq",
        "value": value,
        "tolerance": "0",
        "value_kind": "text",
    })
}

/// 若干条目的合取。
pub(crate) fn all_of(clauses: Vec<Value>) -> Value {
    json!({"kind": "all_of", "clauses": clauses})
}

/// 按 `subjects` 顺序的逐对比较。
pub(crate) fn chain(subjects: &[&str], field: &str, relation: &str) -> Value {
    json!({
        "kind": "chain",
        "subjects": subjects,
        "field": field,
        "relation": relation,
        "tolerance": "0",
        "value_kind": "rational",
    })
}

/// 一份证书。
pub(crate) fn certificate(
    claim_id: &str,
    statement_ref: &str,
    expectation: Value,
    criterion: Value,
    measurements: Vec<Value>,
    emission: &Emission,
) -> Value {
    json!({
        "claim_id": claim_id,
        "statement_ref": statement_ref,
        "expectation": expectation,
        "criterion": criterion,
        "command": emission.command(),
        "measurements": measurements,
    })
}

fn build(emission: &Emission) -> Result<Vec<Value>, RsiError> {
    let mut claims = Vec::new();
    claims.extend(substrate::claims(emission)?);
    claims.extend(virtual_model::claims(emission)?);
    claims.extend(surfaces::claims(emission)?);
    claims.extend(dynamics::claims(emission)?);
    Ok(claims)
}

/// 全部主张的证书文档。
pub fn claim_certificates(directory: &str) -> Result<Value, RsiError> {
    let emission = Emission::new(directory, Vec::new());
    Ok(json!({
        "schema": ARTIFACT_CLAIM_CERTIFICATE,
        "claims": build(&emission)?,
    }))
}

/// 把每份证书写成一个文件，并写出索引。
pub fn emit(directory: &Path) -> Result<Value, RsiError> {
    let display = directory.to_string_lossy().to_string();
    let only: Vec<String> = match std::env::var("ATLAS_CLAIM_CERT_ONLY") {
        Ok(raw) => raw
            .split(',')
            .map(|item| item.trim().to_string())
            .filter(|item| !item.is_empty())
            .collect(),
        Err(_) => Vec::new(),
    };
    let emission = Emission::new(&display, only);
    let claims = build(&emission)?;
    fs::create_dir_all(directory)
        .map_err(|error| RsiError::Invalid(format!("证书目录无法创建：{error}")))?;
    let mut rows = Vec::new();
    for claim in &claims {
        let id = claim
            .get("claim_id")
            .and_then(Value::as_str)
            .ok_or_else(|| RsiError::Invalid("证书缺少 claim_id".into()))?;
        let text = serde_json::to_string_pretty(claim)
            .map_err(|error| RsiError::Invalid(format!("证书无法序列化：{error}")))?;
        let file = format!("{id}.json");
        fs::write(directory.join(&file), text.as_bytes())
            .map_err(|error| RsiError::Invalid(format!("证书无法写入：{error}")))?;
        rows.push(json!({
            "claim_id": id,
            "file": file,
            "bytes": text.len(),
            "sha256": sha256_hex(&text),
        }));
    }
    let index = json!({
        "schema": ARTIFACT_CLAIM_CERTIFICATE_INDEX,
        "claim_count": rows.len(),
        "claims": rows,
    });
    let text = serde_json::to_string_pretty(&index)
        .map_err(|error| RsiError::Invalid(format!("索引无法序列化：{error}")))?;
    fs::write(directory.join("index.json"), text.as_bytes())
        .map_err(|error| RsiError::Invalid(format!("索引无法写入：{error}")))?;
    Ok(index)
}

fn sha256_hex(text: &str) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(text.as_bytes());
    hex::encode(hasher.finalize())
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::emit;

    #[test]
    #[ignore]
    fn emit_claim_certificates() {
        let directory =
            std::env::var("ATLAS_CLAIM_CERT_DIR").expect("ATLAS_CLAIM_CERT_DIR 指向证书输出目录");
        let index = emit(Path::new(&directory)).expect("证书发射");
        println!("{index}");
    }
}
