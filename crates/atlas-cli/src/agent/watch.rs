use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::hooks::status_label;
use super::task::{Task, Tasks};
use crate::{Args, Fault};

#[derive(Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
struct Cursor {
    hook_offset: u64,
    task_digest: String,
}

impl Cursor {
    fn from_value(value: &Value) -> Result<Self, Fault> {
        serde_json::from_value(value.clone())
            .map_err(|error| Fault::Usage(format!("游标格式无效：{error}")))
    }

    fn to_value(&self) -> Value {
        json!({"hook_offset": self.hook_offset, "task_digest": self.task_digest})
    }
}

fn read_state(dir: &Path) -> Result<(Task, String), Fault> {
    let bytes = fs::read(dir.join("task.json"))
        .map_err(|error| Fault::Runtime(format!("读取任务状态：{error}")))?;
    let digest = hex::encode(Sha256::digest(&bytes));
    let task: Task = serde_json::from_slice(&bytes)
        .map_err(|error| Fault::Runtime(format!("解析任务状态：{error}")))?;
    Ok((task, digest))
}

fn task_event(task: &Task) -> Value {
    json!({
        "kind": "task",
        "status": task.status(),
        "used": task.used,
        "budget": task.budget,
        "steps": task.steps.iter().map(|step| json!({
            "id": step.id,
            "queued": step.next.is_some(),
            "attempts": step.attempts.len(),
            "status": step.attempts.last().map(|attempt| status_label(attempt.status)),
        })).collect::<Vec<_>>(),
    })
}

fn drain(dir: &Path, cursor: &mut Cursor) -> Result<Vec<Value>, Fault> {
    let mut events = Vec::new();
    let (task, digest) = read_state(dir)?;
    if digest != cursor.task_digest {
        events.push(task_event(&task));
        cursor.task_digest = digest;
    }
    let hooks = dir.join("hooks.ndjson");
    if hooks.try_exists().map_err(|error| Fault::Runtime(error.to_string()))? {
        let mut file = File::open(&hooks)
            .map_err(|error| Fault::Runtime(format!("打开 hook 日志：{error}")))?;
        file.seek(SeekFrom::Start(cursor.hook_offset))
            .map_err(|error| Fault::Runtime(error.to_string()))?;
        let mut reader = BufReader::new(file);
        let mut line = String::new();
        loop {
            line.clear();
            let len = reader
                .read_line(&mut line)
                .map_err(|error| Fault::Runtime(error.to_string()))?;
            if len == 0 || !line.ends_with('\n') {
                break;
            }
            cursor.hook_offset += len as u64;
            if line.trim().is_empty() {
                continue;
            }
            let event: Value = serde_json::from_str(&line)
                .map_err(|error| Fault::Runtime(format!("hook 记录损坏：{error}")))?;
            events.push(json!({"kind": "hook", "event": event}));
        }
    }
    Ok(events)
}

fn terminal(status: &str) -> bool {
    matches!(
        status,
        "completed" | "needs_attention" | "budget_exhausted" | "waiting"
    )
}

pub(super) fn watch(tasks: &Tasks, args: &Args, id: &str) -> Result<(), Fault> {
    let dir = tasks.dir(id);
    if !dir.join("task.json").try_exists().map_err(|error| Fault::Runtime(error.to_string()))? {
        return Err(Fault::Usage(format!("任务 {id} 不存在")));
    }
    let cursor_path = args.flag("cursor-file").map(PathBuf::from);
    let mut cursor = match args.flag("cursor") {
        Some(raw) => {
            let value: Value = serde_json::from_str(raw)
                .map_err(|_| Fault::Usage("--cursor 需要 {hook_offset, task_digest} JSON".into()))?;
            Cursor::from_value(&value)?
        }
        None => match &cursor_path {
            Some(path) if path.try_exists().map_err(|error| Fault::Runtime(error.to_string()))? => {
                let value: Value = serde_json::from_slice(
                    &fs::read(path).map_err(|error| Fault::Runtime(error.to_string()))?,
                )
                .map_err(|error| Fault::Runtime(format!("游标文件损坏：{error}")))?;
                Cursor::from_value(&value)?
            }
            _ => Cursor::default(),
        },
    };
    let follow = args.switch("follow");
    let interval = args
        .flag("interval")
        .unwrap_or("200")
        .parse::<u64>()
        .map_err(|_| Fault::Usage("--interval 必须是毫秒数".into()))?;
    let timeout = args
        .flag("timeout")
        .unwrap_or("0")
        .parse::<u64>()
        .map_err(|_| Fault::Usage("--timeout 必须是毫秒数".into()))?;
    let deadline = Instant::now() + Duration::from_millis(timeout);
    let mut output = io::stdout().lock();
    loop {
        let events = drain(&dir, &mut cursor)?;
        for event in &events {
            writeln!(output, "{}", serde_json::to_string(event).map_err(|error| Fault::Runtime(error.to_string()))?)
                .map_err(|error| Fault::Runtime(error.to_string()))?;
        }
        output.flush().map_err(|error| Fault::Runtime(error.to_string()))?;
        if let Some(path) = &cursor_path {
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).map_err(|error| Fault::Runtime(error.to_string()))?;
            }
            fs::write(path, serde_json::to_vec(&cursor.to_value()).map_err(|error| Fault::Runtime(error.to_string()))?)
                .map_err(|error| Fault::Runtime(error.to_string()))?;
        }
        let (task, _) = read_state(&dir)?;
        if !follow || terminal(task.status()) {
            break;
        }
        if timeout > 0 && Instant::now() >= deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(interval));
    }
    Ok(())
}

pub(in crate::agent) fn snapshot(
    tasks: &Tasks,
    id: &str,
    cursor: Option<Value>,
) -> Result<Value, Fault> {
    let dir = tasks.dir(id);
    if !dir.join("task.json").try_exists().map_err(|error| Fault::Runtime(error.to_string()))? {
        return Err(Fault::Usage(format!("任务 {id} 不存在")));
    }
    let mut cursor = match cursor.as_ref() {
        Some(value) => Cursor::from_value(value)?,
        None => Cursor::default(),
    };
    let events = drain(&dir, &mut cursor)?;
    let (task, _) = read_state(&dir)?;
    Ok(json!({
        "events": events,
        "next_cursor": cursor.to_value(),
        "status": task.status(),
    }))
}