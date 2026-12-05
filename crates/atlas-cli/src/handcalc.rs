//! `atlas handcalc`：手算的 loop 通道。
//!
//! 手算不是「调一次零件」：`next` 持续命名下一条缺失边，`step` 推进，
//! `revalidate` 重开被绑定变更作废的边，`close` 只在**局部闭合**时闭合，
//! `check` 不采信 loop 自己的 status，独立复算。
//!
//! 落盘根目录由 `ATLAS_WORK` 决定：缺了会直接报错，绝不回落到当前目录或发布树内。

use crate::{Args, Fault};
use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use atlas_handcalc::{
    HandcalcBudget, HandcalcClaim, HandcalcOpenRequest, HandcalcRequest, HandcalcRequiredEvidence,
    HandcalcStore, SCHEMA_HANDCALC_OPEN_REQUEST, SCHEMA_HANDCALC_REQUEST,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;

const USAGE: &str = "\
atlas handcalc —— 手算 loop 通道（能开 loop、能推进、能重开、能独立复算）

用法：
  atlas handcalc open --id <loop_id> --created-at <时间> --subject <subject_id>
                       --kind <proposition_kind> --statement <命题>
                       --max-steps <n> --max-revisions <n>
                       [--title <标题>] [--candidate-digest <摘要>]
                       [--required-evidence <json>] [--ledger <ledger.json>]
                       [--atlas-routes '权威=路由,...'] [--out <文件>]
  atlas handcalc next <loop_id> [--json] [--out <文件>]
  atlas handcalc step <loop_id> --evidence <evidence.json> [--json] [--out <文件>]
  atlas handcalc revalidate <loop_id> --binding <name> --to-model <model>
                       [--to-revision <rev>] [--to-fingerprint <fp>]
  atlas handcalc close <loop_id> [--json]
  atlas handcalc narrow <loop_id> --reason <理由>
  atlas handcalc check <loop_id> [--json]
  atlas handcalc show <loop_id> [--json] [--out <文件>]
  atlas handcalc list [--json] [--out <文件>]

环境变量：
  ATLAS_WORK  loop 的落盘根目录（必填；未设置时 open 直接报错）

退出码：0 成功 / 1 运行失败 / 2 用法错 / 3 close 被拒 / 4 check 失败
";

/// Exit code for a refused close.
pub(crate) const EXIT_CLOSE_REJECTED: i32 = 3;
/// Exit code for a failed independent recomputation.
pub(crate) const EXIT_CHECK_FAILED: i32 = 4;

pub(crate) fn run(rest: &[String]) -> Result<(), Fault> {
    if crate::args::print_help(USAGE, rest) {
        return Ok(());
    }
    let args = Args::parse(rest, &["json"])?;
    match args.positional.first().map(String::as_str) {
        Some("open") => open(&args),
        Some("next") => next(&args),
        Some("step") => step(&args),
        Some("revalidate") => revalidate(&args),
        Some("close") => close(&args),
        Some("narrow") => narrow(&args),
        Some("check") => check(&args),
        Some("show") => show(&args),
        Some("list") => list(&args),
        _ => Err(Fault::Usage(
            "atlas handcalc open|next|step|revalidate|close|narrow|check|show|list".into(),
        )),
    }
}

fn invoke(operation: &str, inputs: BTreeMap<String, TypedValue>) -> Result<Value, Fault> {
    let result = Catalog::discover().invoke(operation, &inputs);
    if result.status != ResultStatus::Ready {
        let detail = result
            .issues
            .iter()
            .map(|issue| format!("{}: {}", issue.path, issue.message))
            .collect::<Vec<_>>()
            .join("\n");
        if result
            .issues
            .iter()
            .any(|issue| issue.code == "close_rejected")
        {
            eprintln!("{detail}");
            return Err(Fault::Exit(EXIT_CLOSE_REJECTED));
        }
        return Err(Fault::Usage(format!("{operation} 未产生 ready 值：{detail}")));
    }
    result
        .output
        .map(|output| output.value)
        .ok_or_else(|| Fault::Runtime(format!("{operation} 声称 ready 却没有 output")))
}

fn typed<T: serde::Serialize>(schema: &str, value: &T) -> Result<TypedValue, Fault> {
    Ok(TypedValue {
        schema: schema.into(),
        value: serde_json::to_value(value)
            .map_err(|error| Fault::Runtime(error.to_string()))?,
    })
}

fn request(loop_id: &str) -> HandcalcRequest {
    HandcalcRequest {
        schema: SCHEMA_HANDCALC_REQUEST.into(),
        loop_id: loop_id.to_string(),
        evidence: None,
        binding: None,
        to: None,
        reason: None,
    }
}

fn loop_id(args: &Args) -> Result<String, Fault> {
    Ok(args.at(1, "loop id")?.to_string())
}

fn open(args: &Args) -> Result<(), Fault> {
    let id = args.required("id", "loop id")?;
    let created_at = args.required("created-at", "创建时间")?;
    let subject = args.required("subject", "subject_id")?;
    let kind = args.required("kind", "proposition_kind")?;
    let statement = args.required("statement", "命题")?;
    let max_steps: u64 = args.number("max-steps", "最大步数")?;
    let max_revisions: u64 = args.number("max-revisions", "最大重验次数")?;
    let required_evidence = match args.flag("required-evidence") {
        Some(raw) => Some(
            serde_json::from_str::<HandcalcRequiredEvidence>(raw).map_err(|error| {
                Fault::Usage(format!("--required-evidence 不是合法 JSON：{error}"))
            })?,
        ),
        None => None,
    };
    let ledger = match args.flag("ledger") {
        Some(path) => {
            let value: Value = read_json(Path::new(path))?;
            Some(
                serde_json::from_value(value)
                    .map_err(|error| Fault::Usage(format!("{path} 不是合法义务台账：{error}")))?,
            )
        }
        None => None,
    };
    let mut atlas_routes = BTreeMap::new();
    for item in args
        .flag("atlas-routes")
        .unwrap_or("")
        .split(',')
        .map(str::trim)
        .filter(|item| !item.is_empty())
    {
        let (authority, route) = item.split_once('=').ok_or_else(|| {
            Fault::Usage(format!("--atlas-routes 的条目 {item} 必须形如 权威=路由"))
        })?;
        atlas_routes.insert(authority.to_string(), route.to_string());
    }
    let open_request = HandcalcOpenRequest {
        schema: SCHEMA_HANDCALC_OPEN_REQUEST.into(),
        id: id.to_string(),
        created_at: created_at.to_string(),
        title: args.flag("title").map(str::to_string),
        claim: HandcalcClaim {
            subject_id: subject.to_string(),
            proposition_kind: kind.to_string(),
            statement: statement.to_string(),
            candidate_digest: args.flag("candidate-digest").map(str::to_string),
        },
        budget: HandcalcBudget {
            max_steps,
            max_revisions,
            used_steps: 0,
            used_revisions: 0,
        },
        required_evidence,
        ledger,
        atlas_routes,
        meta: Default::default(),
    };
    let value = invoke(
        "handcalc.open",
        BTreeMap::from([(
            "request".into(),
            typed(SCHEMA_HANDCALC_OPEN_REQUEST, &open_request)?,
        )]),
    )?;
    write_value(&value, args.flag("out").map(Path::new))
}

fn next(args: &Args) -> Result<(), Fault> {
    let id = loop_id(args)?;
    let value = invoke(
        "handcalc.next",
        BTreeMap::from([(
            "request".into(),
            typed(SCHEMA_HANDCALC_REQUEST, &request(&id))?,
        )]),
    )?;
    if args.switch("json") {
        return write_value(&value, args.flag("out").map(Path::new));
    }
    write_value(&render_next(&value), args.flag("out").map(Path::new))
}

/// Human-readable rendering of the next edge.
fn render_next(value: &Value) -> Value {
    let edge = value.get("edge");
    let Some(edge) = edge else {
        return json!({
            "loop_id": value.get("loop_id"),
            "status": value.get("status"),
            "closable": value.get("closable"),
            "note": "没有待补的缺失边；可以 close（局部闭合）或 narrow",
        });
    };
    json!({
        "loop_id": value.get("loop_id"),
        "status": value.get("status"),
        "closable": value.get("closable"),
        "kind": edge.get("kind"),
        "obligation_id": edge.get("obligation_id"),
        "subject_id": edge.get("subject_id"),
        "key": edge.get("key"),
        "required": edge.get("required"),
        "accepted_schema": edge.get("accepted_schema"),
        "unlock_condition": edge.get("unlock_condition"),
        "atlas_route": edge.get("atlas_route"),
        "blocked_by": edge.get("blocked_by"),
        "instruction": edge.get("instruction"),
        "remaining_edges": value
            .get("remaining")
            .and_then(|items| items.as_array())
            .map(|items| items.len()),
    })
}

fn step(args: &Args) -> Result<(), Fault> {
    let id = loop_id(args)?;
    let path = args.required("evidence", "证据 JSON 文件")?;
    let value: Value = read_json(Path::new(path))?;
    let evidence: atlas_handcalc::HandcalcEvidence = serde_json::from_value(value)
        .map_err(|error| Fault::Usage(format!("{path} 不是合法证据：{error}")))?;
    let mut step_request = request(&id);
    step_request.evidence = Some(evidence);
    let value = invoke(
        "handcalc.step",
        BTreeMap::from([(
            "request".into(),
            typed(SCHEMA_HANDCALC_REQUEST, &step_request)?,
        )]),
    )?;
    if args.switch("json") {
        return write_value(&value, args.flag("out").map(Path::new));
    }
    write_value(&render_next(&value), args.flag("out").map(Path::new))
}

fn revalidate(args: &Args) -> Result<(), Fault> {
    let id = loop_id(args)?;
    let binding = args.required("binding", "binding 名")?;
    let model = args.required("to-model", "新模型")?;
    let mut revalidate_request = request(&id);
    revalidate_request.binding = Some(binding.to_string());
    revalidate_request.to = Some(atlas_session::ModelBinding {
        model: model.to_string(),
        revision: args.flag("to-revision").map(str::to_string),
        fingerprint: args.flag("to-fingerprint").map(str::to_string),
        adapter: None,
    });
    let value = invoke(
        "handcalc.revalidate",
        BTreeMap::from([(
            "request".into(),
            typed(SCHEMA_HANDCALC_REQUEST, &revalidate_request)?,
        )]),
    )?;
    if args.switch("json") {
        return write_value(&value, args.flag("out").map(Path::new));
    }
    write_value(&render_next(&value), args.flag("out").map(Path::new))
}

fn close(args: &Args) -> Result<(), Fault> {
    let id = loop_id(args)?;
    let value = invoke(
        "handcalc.close",
        BTreeMap::from([(
            "request".into(),
            typed(SCHEMA_HANDCALC_REQUEST, &request(&id))?,
        )]),
    )?;
    if args.switch("json") {
        return write_value(&value, args.flag("out").map(Path::new));
    }
    let note = value
        .get("loop")
        .and_then(|manifest| manifest.get("meta"))
        .and_then(|meta| meta.get("closure_note"))
        .cloned()
        .unwrap_or(Value::Null);
    write_value(
        &json!({
            "loop_id": value.get("loop_id"),
            "status": value.get("status"),
            "closable": value.get("closable"),
            "closure_note": note,
        }),
        args.flag("out").map(Path::new),
    )
}

fn narrow(args: &Args) -> Result<(), Fault> {
    let id = loop_id(args)?;
    let reason = args.required("reason", "收窄理由")?;
    let mut narrow_request = request(&id);
    narrow_request.reason = Some(reason.to_string());
    let value = invoke(
        "handcalc.narrow",
        BTreeMap::from([(
            "request".into(),
            typed(SCHEMA_HANDCALC_REQUEST, &narrow_request)?,
        )]),
    )?;
    if args.switch("json") {
        return write_value(&value, args.flag("out").map(Path::new));
    }
    write_value(&render_next(&value), args.flag("out").map(Path::new))
}

fn check(args: &Args) -> Result<(), Fault> {
    let id = loop_id(args)?;
    let value = invoke(
        "handcalc.check",
        BTreeMap::from([(
            "request".into(),
            typed(SCHEMA_HANDCALC_REQUEST, &request(&id))?,
        )]),
    )?;
    let status = value
        .get("status")
        .and_then(|status| status.as_str())
        .unwrap_or("fail")
        .to_string();
    write_value(&value, args.flag("out").map(Path::new))?;
    if status != "pass" {
        for violation in value
            .get("violations")
            .and_then(|items| items.as_array())
            .cloned()
            .unwrap_or_default()
        {
            eprintln!(
                "[复算违例] {} {}：{}",
                violation.get("code").and_then(|v| v.as_str()).unwrap_or(""),
                violation.get("path").and_then(|v| v.as_str()).unwrap_or(""),
                violation.get("message").and_then(|v| v.as_str()).unwrap_or(""),
            );
        }
        return Err(Fault::Exit(EXIT_CHECK_FAILED));
    }
    Ok(())
}

fn show(args: &Args) -> Result<(), Fault> {
    let id = loop_id(args)?;
    let value = invoke(
        "handcalc.show",
        BTreeMap::from([(
            "request".into(),
            typed(SCHEMA_HANDCALC_REQUEST, &request(&id))?,
        )]),
    )?;
    if args.switch("json") {
        return write_value(&value, args.flag("out").map(Path::new));
    }
    write_value(
        &json!({
            "loop": value.get("loop"),
            "status": value.get("status"),
            "closable": value.get("closable"),
            "remaining": value.get("remaining"),
            "session_entries": value
                .get("session")
                .and_then(|session| session.get("entries"))
                .and_then(|entries| entries.as_array())
                .map(|entries| entries.len()),
            "ledger": value.get("ledger"),
        }),
        args.flag("out").map(Path::new),
    )
}

fn list(args: &Args) -> Result<(), Fault> {
    let store =
        HandcalcStore::from_env().map_err(|error| Fault::Usage(error.to_string()))?;
    let loops = atlas_handcalc::list(&store).map_err(|error| Fault::Runtime(error.to_string()))?;
    let value = json!({
        "schema": "atlas.handcalc_loop_list/1",
        "loops": loops,
    });
    let dirs = store.loop_ids().unwrap_or_default();
    if args.switch("json") {
        return write_value(&value, args.flag("out").map(Path::new));
    }
    write_value(
        &json!({
            "n_loops": loops.len(),
            "loops": loops
                .iter()
                .enumerate()
                .map(|(index, manifest)| json!({
                    "dir": dirs.get(index).cloned().unwrap_or_default(),
                    "id": manifest.id,
                    "status": manifest.status,
                    "title": manifest.title,
                    "used_steps": manifest.budget.used_steps,
                    "max_steps": manifest.budget.max_steps,
                }))
                .collect::<Vec<_>>(),
        }),
        args.flag("out").map(Path::new),
    )
}

fn read_json(path: &Path) -> Result<Value, Fault> {
    let bytes = std::fs::read(path)
        .map_err(|error| Fault::Runtime(format!("读取 {}：{error}", path.display())))?;
    serde_json::from_slice(&bytes)
        .map_err(|error| Fault::Usage(format!("{} 不是合法 JSON：{error}", path.display())))
}

fn write_value<T: serde::Serialize>(value: &T, out: Option<&Path>) -> Result<(), Fault> {
    let bytes =
        serde_json::to_vec_pretty(value).map_err(|error| Fault::Runtime(error.to_string()))?;
    match out {
        Some(path) => std::fs::write(path, bytes)
            .map_err(|error| Fault::Runtime(format!("写入 {}：{error}", path.display()))),
        None => {
            println!(
                "{}",
                String::from_utf8(bytes).map_err(|error| Fault::Runtime(error.to_string()))?
            );
            Ok(())
        }
    }
}
