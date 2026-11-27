use std::path::Path;

use atlas_store::Store;
use atlas_weights::model::{verify_edit, ModelEditResult};
use serde_json::Value;

use crate::CheckEntry;

/// Check the saved program, parent, child and actual bytes identified by an edit receipt.
pub fn check_stored_model_edit(artifact: &Value, root: Option<&Path>) -> CheckEntry {
    let details: Vec<_> = replay(artifact, root).err().into_iter().collect();
    CheckEntry {
        name: "live:model.edit.replay".into(),
        ok: details.is_empty(),
        details,
    }
}

fn replay(artifact: &Value, root: Option<&Path>) -> Result<(), String> {
    let root = root.ok_or("缺少原任务的存储目录，请指定 --store 或 ATLAS_STORE")?;
    if !root.is_dir() {
        return Err(format!("存储目录不存在：{}", root.display()));
    }
    let store = Store::open(root).map_err(|err| err.to_string())?;
    let result: ModelEditResult =
        serde_json::from_value(artifact.clone()).map_err(|err| err.to_string())?;
    verify_edit(&store, &result).map_err(|err| err.to_string())
}
