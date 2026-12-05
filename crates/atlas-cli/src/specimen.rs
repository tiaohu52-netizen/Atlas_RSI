//! `atlas specimen`：虚构模型体系的命令面。
//!
//! **这里没有第二份注册表，也没有第二套判据**：五个动作全部转给 Python worker 的
//! `op=fictional_models`（`python/worker_op_fictional_models.py`）。目录数据来自
//! `atlas_runtime/data/fictional_models.json`，闸门与证书判据来自
//! `atlas_runtime/specimens/instrument_check.py`。CLI 只做三件事：
//! 装配请求、拆出 worker 的载荷、把闸门定罪翻译成退出码与点名信息。
//!
//! **闸门定罪就是这次操作失败**：闸门说某个仪器的安慰剂读数不是精确零，
//! 那份报告就带着被定罪的仪器一起出来，命令以非零退出码结束。

use std::process::{Command, Stdio};

use serde_json::{json, Value};

use crate::worker::{locate_worker, pump_worker_to, python_command};
use crate::{Args, Fault};

const USAGE: &str = "\
用法:
  atlas specimen list [--role F1|F2|F3] [--precision P0..P4] [--stratum V1|V2|V3]
                      [--module <模块名>] [--out <目录.json>]
        列出虚构模型对象目录：角色、精度层级、可支持什么、禁止什么
  atlas specimen describe <id> [--out <对象.json>]
        描述一个对象
  atlas specimen self_check [--out <自检.json>]
        注册表普查：有没有孤儿模块、有没有互相矛盾
  atlas specimen gate [--out <闸门报告.json>]
        跑常设仪器闸门（F3 校准标准）；闸门定罪就是这次操作失败
  atlas specimen certificate [--out <证书.json>]
        签发仪器证书（闸门回执）；带证书的 RSI 回合靠它支撑效果主张

目录数据来自 atlas_runtime/data/fictional_models.json，判据来自 atlas_runtime/specimens；
CLI 不持有第二份名单，也不自己判定闸门结论。
退出码：0 成功 / 1 操作失败（闸门定罪、自检不通过、证书不是合格回执）/ 2 用法错。
";

/// CLI 暴露的五个动作。动作的内容由 Python 侧的 op=fictional_models 决定。
const ACTIONS: [&str; 5] = ["list", "describe", "self_check", "gate", "certificate"];

pub(crate) fn run(argv: &[String]) -> Result<(), Fault> {
    if crate::args::print_help(USAGE, argv) {
        return Ok(());
    }
    let args = Args::parse(argv, &[])?;
    let action = args
        .at(0, "动作（list|describe|self_check|gate|certificate）")?
        .to_string();
    if !ACTIONS.contains(&action.as_str()) {
        return Err(Fault::Usage(format!(
            "specimen 未知动作 {action:?}；可用：{}",
            ACTIONS.join(" / ")
        )));
    }
    let request = request_for(&action, &args)?;
    let (payload, worker_exit) = dispatch(&request, &args)?;
    // 报告先落地：定罪的那份闸门报告也要拿得到。
    crate::jsonio::emit(&args, &payload)?;
    if let Some(verdict) = failure_of(&action, &payload) {
        return Err(Fault::Runtime(verdict));
    }
    if worker_exit != 0 {
        return Err(Fault::Exit(worker_exit as i32));
    }
    Ok(())
}

/// 装配 worker 请求。字段名与 op=fictional_models 的允许字段一致（不多不少）。
fn request_for(action: &str, args: &Args) -> Result<Value, Fault> {
    let mut request = json!({"op": "fictional_models", "action": action});
    match action {
        "describe" => {
            if args.positional.len() > 2 {
                return Err(Fault::Usage(
                    "specimen describe 只接受一个 id".to_string(),
                ));
            }
            let id = args
                .positional
                .get(1)
                .cloned()
                .or_else(|| args.flag("id").map(str::to_string))
                .ok_or_else(|| Fault::Usage("specimen describe 需要 <id>".to_string()))?;
            request["id"] = json!(id);
        }
        "list" => {
            if args.positional.len() > 1 {
                return Err(Fault::Usage(
                    "specimen list 不接受位置参数（要筛选就用 --role/--precision/--stratum/--module）"
                        .to_string(),
                ));
            }
            for (flag, key) in [
                ("role", "role"),
                ("precision", "precision"),
                ("stratum", "stratum"),
                ("module", "module"),
            ] {
                if let Some(value) = args.flag(flag) {
                    request[key] = json!(value);
                }
            }
        }
        _ => {
            if args.positional.len() > 1 {
                return Err(Fault::Usage(format!(
                    "specimen {action} 不接受位置参数"
                )));
            }
        }
    }
    Ok(request)
}

/// 送一条请求给 worker，收一条 done 行。
///
/// 返回 (载荷, worker 进程退出码)。退出码单独返回，是因为闸门定罪时 worker 自己
/// 也会以非零码收尾——但那份报告必须先交出来。
fn dispatch(request: &Value, args: &Args) -> Result<(Value, i64), Fault> {
    let script = locate_worker(args.flag("worker"))?;
    let python = python_command(args.flag("python"));
    let text = serde_json::to_string(request)
        .map_err(|error| Fault::Runtime(format!("序列化 worker 请求失败：{error}")))?;
    let mut command = Command::new(&python);
    command.arg(&script);
    crate::worker::configure_worker_environment(&mut command)?;
    let child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        // 命令自己的日志走 stderr（PROTOCOL §1：stdout 只有响应行）。
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|error| {
            Fault::Runtime(format!(
                "起不来 worker（{python} {}）：{error}",
                script.display()
            ))
        })?;
    let mut lines: Vec<u8> = Vec::new();
    let pumped = pump_worker_to(child, &text, &mut lines, None)?;
    let lines = String::from_utf8_lossy(&lines).to_string();
    if let Some(problem) = pumped.broken {
        return Err(Fault::Runtime(format!(
            "worker 输出有一行不符合协议 §1.2：{problem}"
        )));
    }
    if pumped.error {
        return Err(Fault::Runtime(format!(
            "worker 回了 error 行：{}",
            error_message(&lines)
        )));
    }
    if !pumped.done {
        return Err(Fault::Runtime(format!(
            "worker 没有回 done 行（进程退出码 {}）",
            pumped.exit
        )));
    }
    Ok((payload_of(&lines)?, pumped.exit))
}

/// 从 done 行里取出载荷。
fn payload_of(lines: &str) -> Result<Value, Fault> {
    for line in lines.lines() {
        let Ok(value) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        let Some(output) = value.get("done").and_then(|done| done.get("output")) else {
            continue;
        };
        return Ok(match output.get("value") {
            Some(payload) => payload.clone(),
            None => output.clone(),
        });
    }
    Err(Fault::Runtime("worker 的 done 行里没有载荷".to_string()))
}

/// error 行里说了什么。
fn error_message(lines: &str) -> String {
    for line in lines.lines() {
        let Ok(value) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        let Some(error) = value.get("error") else {
            continue;
        };
        return format!(
            "{}：{}",
            error["type"].as_str().unwrap_or("error"),
            error["message"].as_str().unwrap_or("")
        );
    }
    "（没有 error 行）".to_string()
}

/// 一次操作失败时的说法：点名被定罪的仪器（闸门/证书）或孤儿模块（自检）。
///
/// 判据不在这儿重写：闸门的结论是 worker 给的，这里只把结论里的人名说出来。
fn failure_of(action: &str, payload: &Value) -> Option<String> {
    match action {
        "gate" => {
            let status = payload["status"].as_str().unwrap_or("");
            if status == "pass" {
                return None;
            }
            let guilty: Vec<&str> = payload["instruments"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|row| {
                    row["violations"]
                        .as_array()
                        .map_or(false, |items| !items.is_empty())
                })
                .map(|row| row["instrument_id"].as_str().unwrap_or("?"))
                .collect();
            let violations = gate_violation_note(&payload);
            Some(format!(
                "specimen gate 定罪（status={status}）：仪器 {}；{violations}",
                named(&guilty)
            ))
        }
        "self_check" => {
            if payload["status"].as_str() == Some("ok") {
                return None;
            }
            // A missing count is a missing fact, not zero: it is reported as missing.
            let orphans = match payload["counts"]["orphan_modules"].as_u64() {
                Some(count) => format!("{count} 个孤儿模块"),
                None => "孤儿模块数未报告".to_string(),
            };
            let violations: Vec<String> = payload["violations"]
                .as_array()
                .map(|items| {
                    items
                        .iter()
                        .filter_map(|item| item.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            Some(format!(
                "specimen self_check 不通过：{orphans}；{}",
                violations.join("；")
            ))
        }
        "certificate" => {
            let verdict = payload["verdict"].as_str().unwrap_or("");
            if verdict == "pass" {
                return None;
            }
            let guilty: Vec<&str> = payload["placebo_readings"]
                .as_object()
                .into_iter()
                .flatten()
                .filter(|(_, reading)| reading.as_str() != Some("0"))
                .map(|(question, _)| question.split('/').next().unwrap_or(question))
                .collect();
            let fallback = payload["instrument_id"].as_str().unwrap_or("?");
            Some(format!(
                "specimen certificate 是失败回执（verdict={verdict}）：仪器 {}",
                if guilty.is_empty() {
                    fallback.to_string()
                } else {
                    guilty.join(" / ")
                }
            ))
        }
        _ => None,
    }
}

/// gate 回执里的违规计数说法。
///
/// 顶层 `violations` 缺席时是「计数缺失」，不是「0 条违规」：后者读作洗清。
fn gate_violation_note(payload: &Value) -> String {
    match payload["violations"].as_array() {
        Some(items) => format!("共 {} 条违规", items.len()),
        None => "违规计数缺失（payload 没有 violations 数组）".to_string(),
    }
}

/// 点名清单的写法：空清单也要说出来（不能静默地不点名）。
fn named(guilty: &[&str]) -> String {
    if guilty.is_empty() {
        "（报告未指名仪器）".to_string()
    } else {
        guilty.join(" / ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 契约：gate 回执没有顶层 violations 数组时，结论说「计数缺失」，不说「0 条违规」。
    #[test]
    fn a_gate_payload_without_violations_never_claims_zero_violations() {
        let no_counts = json!({
            "status": "fail",
            "instruments": [{"instrument_id": "I1", "violations": ["安慰剂读数非零"]}],
        });
        let verdict = failure_of("gate", &no_counts).expect("gate 定罪文案");
        assert!(verdict.contains("违规计数缺失"), "{verdict}");
        assert!(!verdict.contains("共 0 条违规"), "{verdict}");
        let with_counts = json!({"status": "fail", "instruments": [], "violations": ["a", "b"]});
        assert!(
            failure_of("gate", &with_counts)
                .expect("gate 定罪文案")
                .contains("共 2 条违规")
        );
    }
}
