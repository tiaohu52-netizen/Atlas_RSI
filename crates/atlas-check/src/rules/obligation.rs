//! Consistency rules for explanation obligations, ledgers and reports.

use serde_json::Value;

use crate::report::{violation, Violation};

pub(crate) const ID_EXPLANATION_OBLIGATION: &str = "process.explanation_obligation_consistent";
pub(crate) const TH_EXPLANATION_OBLIGATION: &str =
    "schema/id/subject/owner/candidate_digest 非空；status 4 选 1；locally_closed 必须有 >=1 套完整证据绑定且 unresolved/unavailable 项数=0；contradicted 必须有 >=1 个 counterexample";
pub(crate) const FIX_EXPLANATION_OBLIGATION: &str =
    "补必要证据或把 status 降为 open/narrowed；不能把未绑定证据称为 locally_closed";

pub(crate) const ID_OBLIGATION_LEDGER: &str = "process.obligation_ledger_consistent";
pub(crate) const TH_OBLIGATION_LEDGER: &str =
    "每个 obligation id 必须唯一（1 条一行）；依赖必须存在且无环；locally_closed 的依赖必须已闭合；报告中的缺失项不能折叠为 ok";
pub(crate) const FIX_OBLIGATION_LEDGER: &str =
    "补依赖或删除环；把未闭合依赖保持为 open/undetermined";

pub(crate) const ID_OBLIGATION_REPORT: &str = "process.obligation_report_consistent";
pub(crate) const TH_OBLIGATION_REPORT: &str =
    "query 3 选 1；status ∈ {ok,undetermined,error} 且非 ok 必须有 >=1 条 reason；dependency_graph 必须有 graph；有环不得报 ok";
pub(crate) const FIX_OBLIGATION_REPORT: &str =
    "重新查询并保留 graph/cycles；不要把有环依赖图报告为 ok";

fn parse<T: serde::de::DeserializeOwned>(
    value: &Value,
    id: &str,
    threshold: &str,
    fix: &str,
    label: &str,
) -> Result<T, Vec<Violation>> {
    serde_json::from_value(value.clone()).map_err(|error| {
        vec![violation(
            id,
            threshold,
            fix,
            &format!("无法按 {label} 解析：{error}"),
        )]
    })
}

fn push_all(id: &str, threshold: &str, fix: &str, errors: Vec<String>) -> Vec<Violation> {
    errors
        .into_iter()
        .map(|error| violation(id, threshold, fix, &error))
        .collect()
}

pub(crate) fn check_explanation_obligation(value: &Value) -> Vec<Violation> {
    let obligation: atlas_process::ExplanationObligation = match parse(
        value,
        ID_EXPLANATION_OBLIGATION,
        TH_EXPLANATION_OBLIGATION,
        FIX_EXPLANATION_OBLIGATION,
        "atlas.explanation_obligation/1",
    ) {
        Ok(obligation) => obligation,
        Err(error) => return error,
    };
    push_all(
        ID_EXPLANATION_OBLIGATION,
        TH_EXPLANATION_OBLIGATION,
        FIX_EXPLANATION_OBLIGATION,
        atlas_process::obligation_declaration_errors(&obligation),
    )
}

pub(crate) fn check_obligation_ledger(value: &Value) -> Vec<Violation> {
    let ledger: atlas_process::ObligationLedger = match parse(
        value,
        ID_OBLIGATION_LEDGER,
        TH_OBLIGATION_LEDGER,
        FIX_OBLIGATION_LEDGER,
        "atlas.obligation_ledger/1",
    ) {
        Ok(ledger) => ledger,
        Err(error) => return error,
    };
    push_all(
        ID_OBLIGATION_LEDGER,
        TH_OBLIGATION_LEDGER,
        FIX_OBLIGATION_LEDGER,
        atlas_process::ledger_errors(&ledger),
    )
}

pub(crate) fn check_obligation_report(value: &Value) -> Vec<Violation> {
    let report: atlas_process::ObligationReport = match parse(
        value,
        ID_OBLIGATION_REPORT,
        TH_OBLIGATION_REPORT,
        FIX_OBLIGATION_REPORT,
        "atlas.obligation_report/1",
    ) {
        Ok(report) => report,
        Err(error) => return error,
    };
    push_all(
        ID_OBLIGATION_REPORT,
        TH_OBLIGATION_REPORT,
        FIX_OBLIGATION_REPORT,
        atlas_process::report_errors(&report),
    )
}
