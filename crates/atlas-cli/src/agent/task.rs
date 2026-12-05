//! Task records outlive the caller and the process that runs a step.
//!
//! 根只留对外的名字与共用的锁/时钟小工具；
//! 请求形状、步骤记录与任务存储各自成文件。

pub(super) mod live_step;
pub(crate) mod worker_step;

mod record;
mod request;
mod store;

// Summary/TaskView 拆到 record.rs 后只在模块内自用，但 crate::agent::task::Summary
// 与 crate::agent::task::TaskView 仍是既有的模块内路径，保留再导出以免改路径。
#[allow(unused_imports)]
pub(super) use record::{Attempt, Step, StepStatus, Summary, Task, TaskView};
// 同上：LoopSpec 拆到 request.rs 后只在模块内自用，保留 crate::agent::task::LoopSpec 路径。
#[allow(unused_imports)]
pub(super) use request::{Action, LoopSpec, StepCondition, StepRequest, TaskRequest};
pub(super) use store::Tasks;

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use atlas_assembly::{AssemblyIssue, InputValue, Invocation, OperationResult, ResultStatus, TypedValue};
use atlas_capability::cooperation::{CooperationRequest, SCHEMA_COOPERATION_REQUEST};
use fs2::FileExt;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::hooks::HookSpec;
use crate::{jsonio, Fault};

pub(super) const REQUEST_SCHEMA: &str = "atlas.agent_task_request/1";
const TASK_SCHEMA: &str = "atlas.agent_task/1";

pub(super) fn edit<T>(
    dir: &Path,
    change: impl FnOnce(&mut Task) -> Result<T, Fault>,
) -> Result<(Task, T), Fault> {
    let _guard = lock_state(dir)?;
    let path = dir.join("task.json");
    let mut task = jsonio::read_json(&path)?;
    let result = change(&mut task)?;
    jsonio::write_json(path, &task)?;
    Ok((task, result))
}

fn open_lock(path: &Path) -> Result<File, Fault> {
    OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .map_err(|error| Fault::Runtime(format!("打开 {}：{error}", path.display())))
}

fn lock_state(dir: &Path) -> Result<File, Fault> {
    let file = open_lock(&dir.join("state.lock"))?;
    FileExt::lock_exclusive(&file).map_err(runtime)?;
    Ok(file)
}

pub(super) fn try_runner(dir: &Path) -> Result<Option<File>, Fault> {
    let file = open_lock(&dir.join("runner.lock"))?;
    match FileExt::try_lock_exclusive(&file) {
        Ok(()) => Ok(Some(file)),
        Err(error) if error.raw_os_error() == fs2::lock_contended_error().raw_os_error() => {
            Ok(None)
        }
        Err(error) => Err(runtime(error)),
    }
}

pub(super) fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

pub(super) fn runtime(error: impl std::fmt::Display) -> Fault {
    Fault::Runtime(error.to_string())
}
