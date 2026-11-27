//! Discover local research collections cheaply. Open their data only on an explicit query.
use super::worker_inventory;
use crate::{Args, Fault, jsonio};
use serde_json::{Value, json};
use std::path::PathBuf;

pub(super) fn root(args: &Args) -> Result<PathBuf, Fault> {
    let cwd = std::env::current_dir().map_err(|e| Fault::Runtime(e.to_string()))?;
    Ok(args
        .flag("work")
        .map_or_else(|| crate::agent::work_root(&cwd), |p| cwd.join(p)))
}

pub(super) fn artifacts(args: &Args) -> Result<(), Fault> {
    let mut request = json!({"op":"archive_catalog","work":root(args)?,
        "collection":args.at(1,"研究目录")?,"members":args.switch("members"),"frames":args.switch("frames"),
        "verify":args.switch("verify")});
    for key in [
        "file", "schema", "task", "step", "object", "kind", "pointer", "store", "key", "unit",
    ] {
        if let Some(value) = args.flag(key) {
            request[key] = json!(value);
        }
    }
    for (flag, key) in [
        ("attempt", "attempt"),
        ("line", "line"),
        ("max-entries", "max_entries"),
        ("max-bytes", "max_bytes"),
        ("max-file-bytes", "max_file_bytes"),
    ] {
        if let Some(value) = args.flag(flag) {
            request[key] = json!(
                value
                    .parse::<u64>()
                    .map_err(|_| Fault::Usage(format!("--{flag} 需要非负整数")))?
            );
        }
    }
    let done = worker_inventory::call(args, &request)?;
    let output = done
        .pointer("/output")
        .filter(|v| v["schema"] == "atlas.research_archive/1")
        .and_then(|v| v.get("value"))
        .ok_or_else(|| Fault::Runtime("研究目录没有返回清单".into()))?;
    jsonio::emit(args, output)
}

pub(super) fn collections(args: &Args) -> Result<(PathBuf, Vec<String>, Vec<Value>), Fault> {
    let path = root(args)?;
    let mut names = Vec::new();
    let mut issues = Vec::new();
    match std::fs::read_dir(&path) {
        Ok(entries) => {
            for item in entries {
                match item.and_then(|e| Ok((e.file_type()?, e.path(), e.file_name()))) {
                    Ok((ty, file, name))
                        if ty.is_dir()
                            || ty.is_file()
                                && file.extension().and_then(|s| s.to_str()) == Some("json") =>
                    {
                        if let Some(s) = name.to_str() {
                            names.push(s.to_owned());
                        }
                    }
                    Err(e) => issues.push(json!(e.to_string())),
                    _ => {}
                }
            }
        }
        Err(e) => issues.push(json!(e.to_string())),
    }
    names.sort();
    Ok((path, names, issues))
}
