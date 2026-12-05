//! 外部执行：把已批准的执行请求交给外部训练进程并收回回执。

use std::fs;
use std::path::Path;
use std::process::Command;

use serde_json::Value;

use super::plan::validate_run_lineage;

use super::*;
use crate::jsonio::{read_json, write_json};
use crate::{Args, Fault};

pub(super) fn run_external(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    let request_path = args.required("request", "已批准训练请求")?;
    let engine = args.required("engine", "Prism 训练引擎")?;
    let out_dir = args.required("out-dir", "运行输出目录")?;
    let mut request: Value = read_json(Path::new(request_path))?;
    if request.get("schema").and_then(Value::as_str) != Some(atlas_train::SCHEMA_TRAINING_RUN_REQUEST) {
        return Err(Fault::Usage(
            "train run 只接受 atlas.training_run_request/1；请先由 Atlas 生成可执行请求".to_string(),
        ));
    }
    validate_run_lineage(&request)?;
    if let Some(identity) = args.flag("approved-by") {
        if identity.trim().is_empty() {
            return Err(Fault::Usage("--approved-by 不能为空".to_string()));
        }
        request["authority"]["status"] = Value::String("approved".to_string());
        request["authority"]["approved_by"] = Value::String(identity.to_string());
        request["authority"]["approved_at_unix_s"] = json!(unix_time()?);
    }
    if request.pointer("/authority/status").and_then(Value::as_str) != Some("approved") {
        return Err(Fault::Usage(
            "训练请求尚未批准；显式调用 train run --approved-by <身份> 才可执行".to_string(),
        ));
    }

    let out_dir = PathBuf::from(out_dir);
    fs::create_dir_all(&out_dir).map_err(|error| Fault::Runtime(format!("建输出目录失败：{error}")))?;
    let approved_path = out_dir.join("approved-request.json");
    write_json(&approved_path, &request)?;
    let telemetry = args.flag("telemetry").map(PathBuf::from).unwrap_or_else(|| out_dir.join("events.ndjson"));
    let root = crate::worker::runtime_root()?.path;
    let executor = root.join("external").join("executors").join("prism_train.py");
    if !executor.is_file() {
        return Err(Fault::Runtime(format!("缺少外部训练执行器 {}", executor.display())));
    }
    let status = Command::new(crate::worker::python_command(None))
        .arg("-I").arg(&executor)
        .arg("--plan").arg(&approved_path)
        .arg("--engine").arg(engine)
        .arg("--out").arg(&out_dir)
        .arg("--telemetry").arg(&telemetry)
        .current_dir(&root)
        .status()
        .map_err(|error| Fault::Runtime(format!("无法启动 Prism 训练执行器：{error}")))?;
    if !status.success() {
        return Err(Fault::Runtime(format!("Prism 训练执行器退出状态 {status}")));
    }
    let receipt_path = out_dir.join("run-receipt.json");
    let receipt: Value = read_json(&receipt_path)?;
    if args.switch("json") {
        println!("{}", serde_json::to_string(&receipt).map_err(|error| Fault::Runtime(error.to_string()))?);
    } else {
        println!("{}", serde_json::to_string_pretty(&receipt).map_err(|error| Fault::Runtime(error.to_string()))?);
    }
    Ok(())
}
