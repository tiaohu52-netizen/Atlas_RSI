//! 训练面：实验登记、审计评估、计划、外部执行与晋升状态。
//!
//! 每个子模块只管一件事：登记实验、审计评估、编排计划、执行外部训练、晋升头。
//! 根只留子命令入口与共用的存储/时钟/输出小工具。

mod audit;
mod execution;
mod experiment;
mod plan;
mod promotion;

use audit::{audit_command, evaluate_command};
use execution::run_external;
use experiment::{baseline_command, init_command, reject_command};
use plan::plan_command;
use promotion::{promote_command, status_command};

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::Fault;

const USAGE: &str = "\
atlas train —— 从实测数据生成训练计划、执行已批准运行、评估候选并按聚合门禁晋升模型头

用法：
  atlas train init     --request <atlas.training_experiment_request/1.json> [--out <experiment.json>] [--json]
  atlas train baseline --request <atlas.training_baseline_request/1.json> [--out <baseline.json>] [--json]
  atlas train plan     --request <request.json> --out <plan.json> [--json]
  atlas train run      --request <atlas.training_run_request/1.json>
                        --engine <llama-rl-engine> --out-dir <目录>
                        [--approved-by <身份>] [--telemetry <events.ndjson>]
  atlas train evaluate --request <request.json> --out <evaluation.json> [--json]
  atlas train reject   --request <request.json> --out <rejection.json> [--json]
  atlas train promote  --request <request.json> --out <promotion.json> [--json]
  atlas train audit    --request <request.json> --out <audit.json> [--json]
  atlas train status   --request <request.json> [--json]

所有阈值、预算、样本量和训练参数必须由调用方在请求中显式给出；缺失测量返回
missing / undetermined，不补默认值。`run` 只接受已批准请求，完整长跑不会由
`plan` 自动触发。
退出码：0 成功 / 1 运行失败 / 2 用法错
";

pub fn run(argv: &[String]) -> Result<(), Fault> {
    if crate::args::print_help(USAGE, argv) {
        return Ok(());
    }
    let command = argv.first().ok_or_else(|| {
        Fault::Usage("train 缺子命令（init/baseline/plan/run/evaluate/reject/promote/audit/status）".to_string())
    })?;
    let rest = &argv[1..];
    match command.as_str() {
        "init" => init_command(rest),
        "baseline" => baseline_command(rest),
        "plan" => plan_command(rest),
        "run" => run_external(rest),
        "evaluate" => evaluate_command(rest),
        "reject" => reject_command(rest),
        "promote" => promote_command(rest),
        "audit" => audit_command(rest),
        "status" => status_command(rest),
        "-h" | "--help" | "help" => {
            print!("{USAGE}");
            Ok(())
        }
        other => Err(Fault::Usage(format!("train 未知子命令 {other:?}"))),
    }
}

/// Wall-clock seconds since the Unix epoch.
///
/// A clock that predates the epoch is not "1970": it is an unusable reading. Reporting
/// it keeps the receipt honest instead of writing a fabricated epoch into the record.
fn unix_time() -> Result<u64, Fault> {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .map_err(|error| {
            Fault::Runtime(format!("系统时钟早于 Unix 纪元，无法给出 Unix 时间戳：{error}"))
        })
}

fn sha256_file(path: &Path) -> Result<String, Fault> {
    let mut file = fs::File::open(path)
        .map_err(|error| Fault::Runtime(format!("无法打开 {}：{error}", path.display())))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 8 * 1024 * 1024];
    loop {
        let count = file.read(&mut buffer)
            .map_err(|error| Fault::Runtime(format!("读取 {} 失败：{error}", path.display())))?;
        if count == 0 { break; }
        hasher.update(&buffer[..count]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn experiment_path(store: &Path, id: &str) -> PathBuf {
    store.join("experiments").join(id).join("experiment.json")
}

fn run_path(store: &Path, id: &str) -> PathBuf {
    store.join("runs").join(id)
}

fn emit_json(value: &Value, compact: bool) -> Result<(), Fault> {
    if compact {
        println!("{}", serde_json::to_string(value).map_err(|error| Fault::Runtime(error.to_string()))?);
    } else {
        println!("{}", serde_json::to_string_pretty(value).map_err(|error| Fault::Runtime(error.to_string()))?);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
