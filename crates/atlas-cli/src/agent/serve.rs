//! The Atlas MCP server reads and writes one JSON-RPC message per line.

pub(super) mod tools;

use std::io::{self, BufRead, Write};
use std::path::Path;

use serde_json::{json, Value};

use super::task::{runtime, Tasks};
use crate::Fault;
use tools::{Service, ToolCall};

const VERSION: &str = "2025-11-25";

pub(super) fn stdio(tasks: &Tasks, workspace: &Path) -> Result<(), Fault> {
    let mut service = Service::new(tasks, workspace);
    let mut stdout = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let line = line.map_err(runtime)?;
        if line.trim().is_empty() {
            continue;
        }
        if let Some(response) = dispatch(&mut service, &line) {
            serde_json::to_writer(&mut stdout, &response).map_err(runtime)?;
            writeln!(stdout)
                .and_then(|()| stdout.flush())
                .map_err(runtime)?;
        }
    }
    Ok(())
}

fn dispatch(service: &mut Service<'_>, line: &str) -> Option<Value> {
    let message: Value = match serde_json::from_str(line) {
        Ok(message) => message,
        Err(error) => return Some(failure(&Value::Null, -32700, &error.to_string())),
    };
    let method = match message.get("method").and_then(Value::as_str) {
        Some(method) if message["jsonrpc"] == "2.0" => method,
        _ => {
            return Some(failure(
                &Value::Null,
                -32600,
                "Expected a JSON-RPC 2.0 request",
            ));
        }
    };
    // Notifications, including notifications/initialized, have no reply.
    let id = message.get("id")?;
    if !id.is_string() && !id.is_i64() && !id.is_u64() {
        return Some(failure(
            &Value::Null,
            -32600,
            "Expected a string or integer request id",
        ));
    }
    let result = match method {
        "initialize" => {
            let Some(requested) = message["params"]["protocolVersion"].as_str() else {
                return Some(failure(id, -32602, "Expected params.protocolVersion"));
            };
            let version = match requested {
                "2025-06-18" => "2025-06-18",
                _ => VERSION,
            };
            json!({
                "protocolVersion": version,
                "serverInfo": {"name": "atlas", "title": "Atlas", "version": env!("CARGO_PKG_VERSION")},
                "capabilities": {"tools": {"listChanged": false}},
                "instructions": "Start with atlas_environment to inspect task_root, runtime/worker availability, full parameter_programming JSON Schemas, cooperative editing contracts, and protocol definitions. Use atlas_catalog (pass coverage=true for component, planner, Worker, formula, backend and CLI coverage) and atlas_schema to discover typed operations across all components, compiled formulas (compute.evaluate), native model.* versioning/editing/evolution, and Worker operations (real models, loops, quantization, exact linear/polynomial/multilinear specimens, specimen operators, certified oracles, continuous DAG/affine verification). Use atlas_invoke for single typed operations, atlas_task for validate/create/run/research/evolve/show/list/result workflows (combining typed solve targets with explicit invoke/worker/live/native steps), atlas_check to replay and verify artifacts, atlas_live to inspect activations, swap handoffs, edit weights at token boundaries, and measure/adopt cooperative edits on resident models, and atlas_watch to drain task state changes and hook events read-only with a resumable cursor. atlas_task run accepts resume=true to requeue interrupted steps and parallel=N to run independent steps concurrently."
            })
        }
        "ping" => json!({}),
        "tools/list" => json!({"tools": tools::definitions()}),
        "tools/call" => {
            let call: ToolCall = match serde_json::from_value(message["params"].clone()) {
                Ok(call) => call,
                Err(error) => return Some(failure(id, -32602, &error.to_string())),
            };
            let (value, is_error) = match service.call(call) {
                Ok(value) => (value, false),
                Err(error) => (json!({"error": error.to_string()}), true),
            };
            json!({
                "content": [{"type": "text", "text": value.to_string()}],
                "structuredContent": value,
                "isError": is_error,
            })
        }
        _ => return Some(failure(id, -32601, "Method not found")),
    };
    Some(json!({"jsonrpc": "2.0", "id": id, "result": result}))
}

fn failure(id: &Value, code: i32, message: &str) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
}
