use super::{live_step, runtime, Action};
use crate::Fault;
use atlas_assembly::{InputValue, TypedValue};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

pub(in crate::agent) fn declared(action: &Action) -> Option<&str> {
    match action {
        Action::Worker { output_schema, .. } => output_schema.as_deref(),
        _ => None,
    }
}

pub(in crate::agent) fn validate(
    request: &Value,
    bindings: &BTreeMap<String, InputValue>,
    output_schema: Option<&str>,
) -> Result<(), Fault> {
    live_step::require_ephemeral_request(request)?;
    if !request["op"].as_str().is_some_and(|s| !s.trim().is_empty())
        || output_schema.is_some_and(|s| s.trim().is_empty())
    {
        return Err(Fault::Usage("Worker 需要操作名及有效的输出类型".into()));
    }
    for field in bindings.keys() {
        if field.trim().is_empty() || field == "op" || request.get(field).is_some() {
            return Err(Fault::Usage(format!(
                "Worker 绑定只能填写空缺的输入字段：{field}"
            )));
        }
    }
    Ok(())
}

pub(in crate::agent) fn output(path: &Path, expected: Option<&str>) -> Result<Option<TypedValue>, Fault> {
    #[derive(serde::Deserialize)]
    struct ReceiptLine {
        done: Option<Completion>,
    }
    #[derive(serde::Deserialize)]
    struct Completion {
        output: Option<TypedValue>,
    }
    let mut found = None;
    for line in BufReader::new(File::open(path).map_err(runtime)?).lines() {
        let line = line.map_err(runtime)?;
        if line.trim().is_empty() {
            continue;
        }
        let row: ReceiptLine = serde_json::from_str(&line).map_err(runtime)?;
        if let Some(done) = row.done {
            if let Some(typed) = done.output {
                if found.is_some() {
                    return Err(Fault::Runtime("Worker 返回多个独立的步骤输出".into()));
                }
                let mismatched_artifact = expected.is_some_and(|s| {
                    atlas_registry::kind_of_schema(s).is_some()
                        && typed.value.get("schema").is_some_and(|inner| inner != s)
                });
                if typed.schema.trim().is_empty() || expected.is_some_and(|s| s != typed.schema) || mismatched_artifact {
                    return Err(Fault::Runtime(format!(
                        "Worker 输出类型不匹配：收到 {}，预期 {expected:?}", typed.schema
                    )));
                }
                found = Some(typed);
            }
        }
    }
    if let Some(schema) = expected {
        if found.is_none() {
            return Err(Fault::Runtime(format!("Worker 缺少类型化完成回执：{schema}")));
        }
    }
    Ok(found)
}

/// worker 收尾回执：类型化输出 + 诚实状态 + 前向计数。
///
/// 状态词与前向计数都来自回执本身，Rust 不猜：「声明 ready 却一个读数也没有」
/// 是没测出来，不是测好了。
pub(in crate::agent) struct Receipt {
    /// 类型化输出（done.output）。
    pub(in crate::agent) output: Option<TypedValue>,
    /// 回执声明的收尾状态（原词）。缺省 = 旧回执，没有声明过状态。
    pub(in crate::agent) status: Option<String>,
    /// 真实前向次数。缺省 = 没有声明。
    pub(in crate::agent) n_forward: Option<u64>,
}

/// 读一次 worker 回执：类型化输出、收尾状态与前向计数。
pub(in crate::agent) fn receipt(path: &Path, expected: Option<&str>) -> Result<Receipt, Fault> {
    #[derive(serde::Deserialize)]
    struct ReceiptLine {
        done: Option<Done>,
    }
    #[derive(serde::Deserialize)]
    struct Done {
        output: Option<TypedValue>,
        status: Option<String>,
        n_forward: Option<u64>,
    }
    let mut receipt: Option<Receipt> = None;
    for line in BufReader::new(File::open(path).map_err(runtime)?).lines() {
        let line = line.map_err(runtime)?;
        if line.trim().is_empty() {
            continue;
        }
        let row: ReceiptLine = serde_json::from_str(&line).map_err(runtime)?;
        if let Some(done) = row.done {
            receipt = Some(Receipt {
                output: done.output,
                status: done.status,
                n_forward: done.n_forward,
            });
        }
    }
    let receipt = receipt.ok_or_else(|| Fault::Runtime("Worker 没有完成回执".into()))?;
    match &receipt.output {
        Some(typed) => {
            let mismatched_artifact = expected.is_some_and(|s| {
                atlas_registry::kind_of_schema(s).is_some()
                    && typed.value.get("schema").is_some_and(|inner| inner != s)
            });
            if typed.schema.trim().is_empty()
                || expected.is_some_and(|s| s != typed.schema)
                || mismatched_artifact
            {
                return Err(Fault::Runtime(format!(
                    "Worker 输出类型不匹配：收到 {}，预期 {expected:?}",
                    typed.schema
                )));
            }
        }
        None => {
            if let Some(schema) = expected {
                return Err(Fault::Runtime(format!("Worker 缺少类型化完成回执：{schema}")));
            }
        }
    }
    Ok(receipt)
}

pub(crate) const ROUTES: &str = include_str!("../../../data/command_routes.json");

pub(in crate::agent) fn native_group(group: &str) -> Result<(), Fault> {
    let routes: Value = serde_json::from_str(ROUTES).map_err(runtime)?;
    if routes["routes"].get(group).is_none() || matches!(group, "agent" | "workspace" | "worker") {
        return Err(Fault::Usage(format!(
            "没有可单步执行的 Atlas 命令组：{group}"
        )));
    }
    Ok(())
}
