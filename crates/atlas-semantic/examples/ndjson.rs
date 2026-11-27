//! 开发用 NDJSON 消费者：从 stdin 读请求、往 stdout 写结果。
//!
//! 它不是第二个 CLI：只做 stdin→stdout 的 NDJSON 适配，不加任何子命令，
//! 语义计算仍然全部走 `atlas-semantic` 的 `project_run`。
//! 请求/响应的字段名以 Python 侧 `bridge.py` 为权威；两边不一致时改这里。

use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};

use atlas_semantic::{
    project_run, SemanticEvaluationInput, SemanticProjection, SemanticRun, SCHEMA_SEMANTIC_PROJECTION,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// 一条请求。
#[derive(Debug, Deserialize)]
struct Request {
    /// 操作名；当前只支持 `project`。
    op: String,
    /// 语义运行声明。
    run: SemanticRun,
    /// 逐 observation 的质量证据。
    #[serde(default)]
    inputs: BTreeMap<String, SemanticEvaluationInput>,
}

/// 一条成功响应。
#[derive(Debug, Serialize)]
struct ProjectReply<'a> {
    /// 响应 schema 标识。
    schema: &'static str,
    /// 投影结果。
    projections: &'a [SemanticProjection],
}

fn main() {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let reply = handle(line);
        let text = serde_json::to_string(&reply).unwrap_or_else(|err| {
            json!({"error": {"kind": "serialize", "detail": err.to_string()}}).to_string()
        });
        // 写失败（下游提前关闭）就停：stdout 是响应流，不往里塞错误。
        if writeln!(out, "{text}").is_err() || out.flush().is_err() {
            break;
        }
    }
}

/// 把一行请求变成一行响应；错误也是数据。
fn handle(line: &str) -> Value {
    let request: Request = match serde_json::from_str(line) {
        Ok(request) => request,
        Err(err) => {
            return json!({"error": {"kind": "parse", "detail": err.to_string()}});
        }
    };
    match request.op.as_str() {
        "project" => match project_run(&request.run, &request.inputs) {
            Ok(projections) => {
                let reply = ProjectReply {
                    schema: SCHEMA_SEMANTIC_PROJECTION,
                    projections: &projections,
                };
                serde_json::to_value(&reply).unwrap_or_else(|err| {
                    json!({"error": {"kind": "serialize", "detail": err.to_string()}})
                })
            }
            Err(repairs) => json!({"error": {"kind": "contract", "repairs": repairs}}),
        },
        other => json!({
            "error": {
                "kind": "unsupported_op",
                "detail": format!("未知操作 `{other}`；本消费者只支持 `project`"),
            }
        }),
    }
}
