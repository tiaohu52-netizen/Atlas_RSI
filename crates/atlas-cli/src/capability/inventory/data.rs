//! Inspect declarations and locations in caller-selected data roots.

use super::{recipes, Inventory};
use crate::Fault;
use serde_json::{json, Value};
use std::{fs, path::Path};

// Reading metadata is sufficient for large data files; do not materialize their contents.
const JSON_HEADER_BUDGET: u64 = 1024 * 1024;

pub(super) fn add(inventory: &mut Inventory, explicit: Option<&str>) -> Result<(), Fault> {
    let cwd = std::env::current_dir().map_err(|error| Fault::Runtime(error.to_string()))?;
    let mut roots = Vec::new();
    let mut issues = Vec::new();
    if let Ok(runtime) = crate::worker::runtime_root() {
        let base = cwd.join(runtime.path);
        for name in ["data", "fixtures", "atlas_runtime/data"] {
            let root = base.join(name);
            if root.is_dir() {
                walk(inventory, &root, &base, &mut issues);
                roots.push(root);
            }
        }
    }
    if let Some(path) = explicit {
        let root = cwd.join(path);
        walk(inventory, &root, Path::new(""), &mut issues);
        roots.push(root);
    }
    let status = if !issues.is_empty() {
        "partial"
    } else if roots.is_empty() {
        "missing"
    } else {
        "loaded"
    };
    inventory.sources.insert("data".into(), json!({
        "status":status, "roots":roots, "issues":issues, "json_header_budget_bytes":JSON_HEADER_BUDGET,
    }));
    Ok(())
}

fn walk(inventory: &mut Inventory, path: &Path, base: &Path, issues: &mut Vec<Value>) {
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) => {
            issues.push(json!({"path":path,"reason":error.to_string()}));
            return;
        }
    };
    if metadata.is_dir() {
        match fs::read_dir(path) {
            Ok(entries) => {
                for entry in entries {
                    match entry {
                        Ok(entry) => walk(inventory, &entry.path(), base, issues),
                        Err(error) => issues.push(json!({"path":path,"reason":error.to_string()})),
                    }
                }
            }
            Err(error) => issues.push(json!({"path":path,"reason":error.to_string()})),
        }
    } else if metadata.is_file() {
        let display = path
            .strip_prefix(base)
            .unwrap_or(path)
            .to_string_lossy()
            .replace('\\', "/");
        let format = path
            .extension()
            .and_then(|value| value.to_str())
            .unwrap_or("");
        let mut declaration = json!({"path":path,"format":format,"bytes":metadata.len()});
        let mut call = None;
        let mut schema_id = None;
        if format.eq_ignore_ascii_case("json") && metadata.len() <= JSON_HEADER_BUDGET {
            match crate::jsonio::read_json::<Value, _>(path) {
                Ok(value) => {
                    schema_id = value["schema"]
                        .as_str()
                        .filter(|schema| !schema.trim().is_empty())
                        .map(str::to_owned);
                    declaration["declared_schema"] = json!(schema_id);
                    declaration["document_id"] = value["id"].clone();
                    declaration["schema_status"] = json!(if schema_id.is_some() {
                        "declared"
                    } else {
                        "missing"
                    });
                    if schema_id
                        .as_deref()
                        .and_then(atlas_registry::kind_of_schema)
                        .is_some()
                    {
                        call = Some(recipes::Call::bare(vec![
                            "check".into(),
                            path.to_string_lossy().into_owned(),
                            "--json".into(),
                        ]));
                    }
                }
                Err(error) => {
                    declaration["schema_status"] = json!("invalid_json");
                    declaration["reason"] = json!(error.to_string());
                }
            }
        } else {
            declaration["schema_status"] = json!("uninspected");
            declaration["reason"] = json!(if format.eq_ignore_ascii_case("json") {
                "JSON 文件超过元数据读取预算"
            } else {
                "该文件格式未声明单一 JSON 文档的 schema"
            });
        }
        let id = inventory.entry("data", &display, declaration, call);
        if let Some(schema) = schema_id {
            let schema_node = inventory.ensure_schema(&schema);
            inventory.link(&id, &schema_node, "declares_value");
        }
    }
}
