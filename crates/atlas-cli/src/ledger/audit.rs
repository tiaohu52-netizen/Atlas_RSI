//! `atlas ledger audit`：逐条检查 §20.8 不变量。

use atlas_ledger::audit::audit;
use atlas_ledger::program::ProgramLedger;
use atlas_ledger::query::QueryPlanArtifact;
use atlas_ledger::{RoleArtifact, SelfReportLedger};

use crate::{Args, Fault};

use crate::jsonio::read_json;

pub(super) fn cmd_audit(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let report: Option<SelfReportLedger> = match args.flag("report") {
        Some(path) => Some(read_json(path)?),
        None => None,
    };
    let role: Option<RoleArtifact> = match args.flag("role") {
        Some(path) => Some(read_json(path)?),
        None => None,
    };
    let query: Option<QueryPlanArtifact> = match args.flag("query") {
        Some(path) => Some(read_json(path)?),
        None => None,
    };
    let program: Option<ProgramLedger> = match args.flag("program") {
        Some(path) => Some(read_json(path)?),
        None => None,
    };
    if report.is_none() && role.is_none() && query.is_none() && program.is_none() {
        return Err(Fault::Usage(
            "至少给 --report / --role / --query / --program 之一".to_string(),
        ));
    }

    let result = audit(
        report.as_ref(),
        role.as_ref(),
        query.as_ref(),
        program.as_ref(),
    );
    result
        .validate()
        .map_err(|err| Fault::Runtime(format!("审计产物自校验失败：{err}")))?;

    for check in &result.checks {
        println!("[{}] {}", if check.ok { "ok" } else { "fail" }, check.name);
        for detail in &check.details {
            println!("       {detail}");
        }
    }
    if !result.skipped.is_empty() {
        println!("[skip] {}", result.skipped.join(" / "));
    }
    println!(
        "[{}] {} 项检查，{} 条违规",
        if result.ok { "ok" } else { "fail" },
        result.checks.len(),
        result.violations.len()
    );

    if let Some(path) = args.flag("out") {
        crate::jsonio::write_json(std::path::Path::new(path), &result)?;
    }
    if !result.ok {
        return Err(Fault::Runtime(format!(
            "{} 条账本不变量违规",
            result.violations.len()
        )));
    }
    Ok(())
}
