//! `atlas session`: explicit model views and sessions.

use crate::{Args, Fault};
use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use atlas_session::{
    ModelBinding, ModelView, Session, SessionAppendRequest, SessionBinding, SessionEntry,
    SessionOpenRequest, SessionReport, SessionRevalidateRequest,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;

const USAGE: &str = "\
atlas session —— 模型视图与显式会话（不执行模型、不保存隐藏聊天记忆）

用法：
  atlas session open --id <id> --created-at <时间> [--title <标题>]
                     --bindings 'name=model[@revision][#fingerprint],...' [--out <文件>]
  atlas session append <session.json> --question <问题> --operation <op>
                     [--status ok|undetermined|needs_backend|missing|error]（缺省记作
                     undetermined；未判定必须由 --unresolved 写明）
                     [--result-ref <ref>] [--inputs 'k=v,...']
                     [--evidence 'a,b'] [--unresolved 'x,y'] [--out <文件>]
  atlas session show <session.json> [--json] [--out <文件>]
  atlas session revalidate <session.json> --binding <name> --to-model <model>
                     [--to-revision <rev>] [--to-fingerprint <fp>] [--out <文件>]
  atlas session view --id <view> --model <model> [--revision <rev>|--fingerprint <fp>]
                     [--kind behavior] --producer <op> [--availability <状态>]（缺省
                     undetermined）
                     [--input-schemas 'a,b'] [--evidence-schemas 'a,b'] [--out <文件>]
";

pub fn run(argv: &[String]) -> Result<(), Fault> {
    if crate::args::print_help(USAGE, argv) {
        return Ok(());
    }
    let args = Args::parse(argv, &["json"])?;
    match args.positional.first().map(String::as_str) {
        Some("open") => open(&args),
        Some("append") => append(&args),
        Some("show") => show(&args),
        Some("revalidate") => revalidate(&args),
        Some("view") => view(&args),
        _ => Err(Fault::Usage("session open|append|show|revalidate|view".into())),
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
            .join("; ");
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

fn open(args: &Args) -> Result<(), Fault> {
    let id = args.required("id", "会话 id")?;
    let created_at = args.required("created-at", "创建时间")?;
    let bindings_raw = args.required("bindings", "绑定列表")?;
    let mut bindings = Vec::new();
    for item in bindings_raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let (name, model) = item
            .split_once('=')
            .ok_or_else(|| Fault::Usage(format!("绑定 `{item}` 必须形如 name=model")))?;
        let (model, fingerprint) = match model.split_once('#') {
            Some((model, fingerprint)) => (model, Some(fingerprint.to_string())),
            None => (model, None),
        };
        let (model, revision) = match model.split_once('@') {
            Some((model, revision)) => (model, Some(revision.to_string())),
            None => (model, None),
        };
        bindings.push(SessionBinding {
            name: name.to_string(),
            model: ModelBinding {
                model: model.to_string(),
                revision,
                fingerprint,
                adapter: None,
            },
            view: None,
            condition: None,
            meta: Default::default(),
        });
    }
    let request = SessionOpenRequest {
        schema: atlas_session::SCHEMA_SESSION_OPEN_REQUEST.into(),
        id: id.to_string(),
        created_at: created_at.to_string(),
        title: args.flag("title").map(str::to_string),
        bindings,
    };
    let value = invoke(
        "session.open",
        BTreeMap::from([(
            "request".into(),
            typed(atlas_session::SCHEMA_SESSION_OPEN_REQUEST, &request)?,
        )]),
    )?;
    write_value(&value, args.flag("out").map(Path::new))
}

fn append(args: &Args) -> Result<(), Fault> {
    let path = args
        .positional
        .get(1)
        .ok_or_else(|| Fault::Usage("session append 需要会话 JSON".into()))?;
    let session: Session = read_json(Path::new(path))?;
    // 未声明状态不是 ok：缺 --status 时条目记作 undetermined，并把「未声明」写进
    // unresolved，让报告能看见原因，而不是留下一个成功的假象。
    let mut unresolved = csv(args.flag("unresolved").unwrap_or(""));
    let status = match args.flag("status") {
        Some(status) => status.to_string(),
        None => {
            if unresolved.is_empty() {
                unresolved.push(
                    "status 未声明：调用方未提供 --status，条目状态记作 undetermined".to_string(),
                );
            }
            "undetermined".to_string()
        }
    };
    let mut inputs = BTreeMap::new();
    for item in args
        .flag("inputs")
        .unwrap_or("")
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let (name, reference) = item
            .split_once('=')
            .ok_or_else(|| Fault::Usage(format!("--inputs `{item}` 必须形如 k=v")))?;
        inputs.insert(name.to_string(), reference.to_string());
    }
    let entry = SessionEntry {
        seq: session.entries.len() as u64,
        question: args.required("question", "问题")?.to_string(),
        operation: args.required("operation", "operation")?.to_string(),
        inputs,
        result_ref: args.flag("result-ref").map(str::to_string),
        status,
        evidence: csv(args.flag("evidence").unwrap_or("")),
        unresolved,
        meta: Default::default(),
    };
    let request = SessionAppendRequest {
        schema: atlas_session::SCHEMA_SESSION_APPEND_REQUEST.into(),
        session,
        entry,
    };
    let value = invoke(
        "session.append",
        BTreeMap::from([(
            "request".into(),
            typed(atlas_session::SCHEMA_SESSION_APPEND_REQUEST, &request)?,
        )]),
    )?;
    write_value(&value, args.flag("out").map(Path::new))
}

fn show(args: &Args) -> Result<(), Fault> {
    let path = args
        .positional
        .get(1)
        .ok_or_else(|| Fault::Usage("session show 需要会话 JSON".into()))?;
    let session: Session = read_json(Path::new(path))?;
    let value = invoke(
        "session.report",
        BTreeMap::from([(
            "session".into(),
            typed(atlas_session::SCHEMA_SESSION, &session)?,
        )]),
    )?;
    let report: SessionReport = serde_json::from_value(value.clone())
        .map_err(|error| Fault::Runtime(format!("session.report 输出不符合契约：{error}")))?;
    if args.switch("json") {
        write_value(&value, args.flag("out").map(Path::new))
    } else {
        let value = json!({
            "session": report.session,
            "status": report.status,
            "n_entries": report.n_entries,
            "unresolved": report.unresolved,
            "evidence": report.evidence,
            "entries": report.entries,
        });
        write_value(&value, args.flag("out").map(Path::new))
    }
}

fn revalidate(args: &Args) -> Result<(), Fault> {
    let path = args
        .positional
        .get(1)
        .ok_or_else(|| Fault::Usage("session revalidate 需要会话 JSON".into()))?;
    let session: Session = read_json(Path::new(path))?;
    let binding = args.required("binding", "绑定名")?;
    let model = args.required("to-model", "新模型")?;
    let to = ModelBinding {
        model: model.to_string(),
        revision: args.flag("to-revision").map(str::to_string),
        fingerprint: args.flag("to-fingerprint").map(str::to_string),
        adapter: None,
    };
    let request = SessionRevalidateRequest {
        schema: atlas_session::SCHEMA_SESSION_REVALIDATE_REQUEST.into(),
        session,
        binding: binding.to_string(),
        to,
    };
    let value = invoke(
        "session.revalidate",
        BTreeMap::from([(
            "request".into(),
            typed(atlas_session::SCHEMA_SESSION_REVALIDATE_REQUEST, &request)?,
        )]),
    )?;
    write_value(&value, args.flag("out").map(Path::new))
}

fn view(args: &Args) -> Result<(), Fault> {
    let id = args.required("id", "视图 id")?;
    let model = args.required("model", "模型")?;
    let producer = args.required("producer", "生产 operation")?;
    let view = ModelView {
        schema: atlas_session::SCHEMA_MODEL_VIEW.into(),
        id: id.to_string(),
        model: ModelBinding {
            model: model.to_string(),
            revision: args.flag("revision").map(str::to_string),
            fingerprint: args.flag("fingerprint").map(str::to_string),
            adapter: None,
        },
        kind: args.flag("kind").unwrap_or("behavior").to_string(),
        producer: producer.to_string(),
        input_schemas: csv(args.flag("input-schemas").unwrap_or("")),
        evidence_schemas: csv(args.flag("evidence-schemas").unwrap_or("")),
        // 未声明可用性不是 ready：缺 --availability 时记作 undetermined。
        availability: args
            .flag("availability")
            .unwrap_or("undetermined")
            .to_string(),
        domain: None,
        meta: Default::default(),
    };
    let value = invoke(
        "session.validate_view",
        BTreeMap::from([(
            "view".into(),
            typed(atlas_session::SCHEMA_MODEL_VIEW, &view)?,
        )]),
    )?;
    write_value(&value, args.flag("out").map(Path::new))
}

fn csv(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|item| !item.is_empty())
        .map(str::to_string)
        .collect()
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, Fault> {
    let bytes = std::fs::read(path)
        .map_err(|error| Fault::Runtime(format!("读取 {}：{error}", path.display())))?;
    serde_json::from_slice(&bytes)
        .map_err(|error| Fault::Usage(format!("{} 不符合契约：{error}", path.display())))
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
