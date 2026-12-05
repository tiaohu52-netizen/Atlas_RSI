//! Projection of source payloads into panel models.
//!
//! A projection never invents a reading: a field the source did not provide
//! becomes `None` plus one gap row. It is never written as 0, false or an
//! empty list, because a missing reading is not a zero reading.

use serde::Serialize;
use serde_json::Value;

use super::gaps::Gap;

/// One projected field of a panel.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct Field {
    /// Field name as the component declares it.
    pub name: String,
    /// The value, or `None` when the source did not provide one.
    pub value: Option<Value>,
    /// Evidence level of the value.
    pub level: &'static str,
    /// Why the value is missing, when it is.
    pub reason: Option<String>,
}

/// Read one dotted path out of a payload.
pub(crate) fn read_path(source: &Value, path: &str) -> Option<Value> {
    let mut current = source;
    for part in path.split('.') {
        if part.is_empty() {
            continue;
        }
        current = current.get(part)?;
    }
    match current {
        Value::Null => None,
        value => Some(value.clone()),
    }
}

/// Project declared fields out of one source payload.
///
/// The fields are `(name, path, level)` triples: the level is the one the
/// component declares, never a guess made here.
pub(crate) fn project_fields(
    source: &Value,
    source_kind: &str,
    subject: &str,
    fields: &[(&str, &str, &str)],
) -> (Vec<Field>, Vec<Gap>) {
    let mut projected = Vec::new();
    let mut gaps = Vec::new();
    for (name, path, level) in fields {
        match read_path(source, path) {
            Some(value) => projected.push(Field {
                name: (*name).to_string(),
                value: Some(value),
                level: level_of(level),
                reason: None,
            }),
            None => {
                projected.push(Field {
                    name: (*name).to_string(),
                    value: None,
                    level: level_of(level),
                    reason: Some(format!("来源没有给字段 {name}")),
                });
                gaps.push(Gap::new(
                    source_kind,
                    subject,
                    "missing",
                    format!("来源没有给字段 {name}"),
                    Some(format!("补齐来源里的 {path} 后重新读一次")),
                    None,
                ));
            }
        }
    }
    (projected, gaps)
}

/// The level of a reading, as the component declares it.
fn level_of(level: &str) -> &'static str {
    match level {
        "L1" => "L1",
        "L2" => "L2",
        "L3" => "L3",
        _ => "unknown",
    }
}
