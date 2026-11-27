//! `atlas ledger query`：VoI/cost 查询规划。

use atlas_ledger::query::{plan, PlanStatus, QueryCandidates};
use atlas_ledger::SelfReportLedger;

use crate::{Args, Fault};

use super::{out_path, read_json, read_required};

pub(super) fn cmd_query(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let reports = read_required(&args, "reports", "自告知账本")?;
    let queries = read_required(&args, "queries", "候选查询")?;
    let budget_raw = read_required(&args, "budget", "预算")?;
    let budget = budget_raw
        .parse::<f64>()
        .map_err(|err| Fault::Usage(format!("--budget 不是数：{err}")))?;

    let ledger: SelfReportLedger = read_json(&reports)?;
    let candidates: QueryCandidates = read_json(&queries)?;
    let artifact = plan(&ledger, &candidates, budget)
        .map_err(|err| Fault::Runtime(format!("查询规划失败：{err}")))?;
    let out = out_path(&args)?;
    crate::jsonio::write_json(&out, &artifact)?;

    let resolved = artifact
        .plans
        .iter()
        .filter(|plan| plan.status == PlanStatus::Resolved)
        .count();
    let unresolved = artifact
        .plans
        .iter()
        .filter(|plan| plan.status == PlanStatus::Unresolved)
        .count();
    let exhausted = artifact
        .plans
        .iter()
        .filter(|plan| plan.status == PlanStatus::BudgetExhausted)
        .count();
    println!(
        "[ok] {}（plans={} resolved={} unresolved={} budget_exhausted={} skipped={} spent={}/{} {}）",
        out.display(),
        artifact.plans.len(),
        resolved,
        unresolved,
        exhausted,
        artifact.skipped.len(),
        artifact.spent,
        artifact.budget,
        artifact.unit
    );
    Ok(())
}
