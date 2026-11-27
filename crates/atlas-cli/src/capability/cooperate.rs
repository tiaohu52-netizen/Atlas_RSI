//! The request owns the mode and budgets; the public catalog operation owns the report.

use crate::{jsonio, Args, Fault};
use atlas_assembly::{ResultStatus, TypedValue};
use atlas_capability::cooperation::{SCHEMA_COOPERATION_REPORT, SCHEMA_COOPERATION_REQUEST};
use std::collections::BTreeMap;
use std::path::Path;

pub(super) fn run(args: &Args) -> Result<(), Fault> {
    let [_, path] = args.positional.as_slice() else {
        return Err(Fault::Usage(
            "capability cooperate <request.json> [--out <file>]".into(),
        ));
    };
    if args.flags.keys().any(|key| key != "out" && key != "store")
        || args.switches.iter().any(|key| key != "json")
    {
        return Err(Fault::Usage(
            "capability cooperate 的模式和预算由 request.json 声明".into(),
        ));
    }
    let request = TypedValue {
        schema: SCHEMA_COOPERATION_REQUEST.into(),
        value: jsonio::read_json(path)?,
    };
    let (mut catalog, _) = crate::catalog::discover()?;
    let store_path = args.flag("store").map(Path::new);
    let store = crate::component::open_store(store_path)?;
    crate::catalog::attach_worker_bridge(
        &mut catalog,
        store.as_ref().map(|s| s.root()).or(store_path),
        None,
        false,
    )?;
    let result = catalog.invoke_with_store(
        "capability.cooperate",
        &BTreeMap::from([("request".into(), request)]),
        store.as_ref(),
    );
    // An exhausted budget or an unavailable route is data, not an absent report.
    if result.status != ResultStatus::Error {
        if let Some(output) = result.output {
            if output.schema != SCHEMA_COOPERATION_REPORT {
                return Err(Fault::Runtime(format!(
                    "协作操作返回了错误的报告契约 {}",
                    output.schema
                )));
            }
            return jsonio::emit(args, &output.value);
        }
    }
    let details = result
        .issues
        .iter()
        .map(|issue| {
            format!(
                "{}@{}: {} ({})",
                issue.code, issue.path, issue.message, issue.unlock
            )
        })
        .collect::<Vec<_>>()
        .join("；");
    Err(Fault::Runtime(format!(
        "{} ({:?})：{details}",
        result.operation, result.status
    )))
}
