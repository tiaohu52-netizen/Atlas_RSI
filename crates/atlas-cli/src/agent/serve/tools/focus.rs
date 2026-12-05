//! Set or read the current research object over MCP.
//!
//! The context lives in the same place the `atlas agent focus` command puts
//! it, so both surfaces name one research object: the MCP tool is the same
//! path, not a second copy of it.

use super::FocusArgs;
use crate::{jsonio, Fault};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// Set or read the current research object.
pub(super) fn apply(args: &FocusArgs) -> Result<Value, Fault> {
    let cwd = std::env::current_dir().map_err(crate::agent::task::runtime)?;
    let path = context_path(&cwd);
    if args.model.is_none() && args.frame.is_none() && args.device.is_none() {
        let current: Value = if path.is_file() {
            jsonio::read_json(&path)?
        } else {
            Value::Null
        };
        return Ok(json!({"path": path, "current": current}));
    }
    let mut context: Value = if path.is_file() {
        jsonio::read_json(&path)?
    } else {
        json!({})
    };
    if let Some(model) = &args.model {
        let name = model.strip_prefix("hf:").unwrap_or(model);
        let local = cwd.join(PathBuf::from(name));
        context["model"] = if local.exists() {
            json!(format!(
                "{}{}",
                if model.starts_with("hf:") { "hf:" } else { "" },
                local.display()
            ))
        } else {
            json!(model)
        };
    }
    if let Some(frame) = &args.frame {
        let value: Value = crate::agent::read_request(frame)?;
        context["frame"] = if value.is_array() {
            json!({"input_ids": value})
        } else {
            value
        };
    }
    if let Some(device) = &args.device {
        context["device"] = json!(device);
    }
    jsonio::write_json(&path, &context)?;
    Ok(json!({"path": path, "current": context}))
}

/// Where the research context lives: the same file the CLI command writes.
fn context_path(cwd: &Path) -> PathBuf {
    std::env::var_os("ATLAS_RESEARCH_CONTEXT")
        .filter(|value| !value.is_empty())
        .map_or_else(
            || crate::agent::work_root(cwd).join("atlas-context.json"),
            |path| cwd.join(path),
        )
}
