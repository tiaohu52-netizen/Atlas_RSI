//! 协作子命令：能力闭包、提案与任务欠账。

use super::*;

/// 从当前组件目录 构造能力闭包请求（debts / proposals 共用同一操作面）。
pub(super) fn closure_from(args: &Args) -> Result<CapabilityClosureRequest, Fault> {
    let (catalog, _approved) = crate::catalog::discover()?;
    let operations = crate::capability::operation_specs(&catalog)?;
    let available: Vec<String> = args
        .flag("available")
        .map(|list| {
            list.split(',')
                .map(|item| item.trim().to_string())
                .filter(|item| !item.is_empty())
                .collect()
        })
        .unwrap_or_default();
    Ok(CapabilityClosureRequest {
        schema: SCHEMA_CLOSURE_REQUEST.into(),
        available,
        operations,
        max_depth: opt_number(args, "max-depth", 64),
        max_nodes: opt_number(args, "max-nodes", 4096),
    })
}

pub(super) fn proposals_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let request = if let Some(path) = args.positional.first() {
        crate::jsonio::read_json::<RsiProposalsRequest, _>(Path::new(path))?
    } else {
        RsiProposalsRequest {
            closure: closure_from(&args)?,
        }
    };
    let report = run_proposals(&request);
    let violations = proposals_violations(&report);
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "排序提案复算自检失败（Atlas 缺陷）：{}",
            violations.join("；")
        )));
    }
    crate::jsonio::emit(&args, &report)?;
    let first = report.proposals.first();
    eprintln!(
        "rsi proposals: {} 条排序提案（动作分布 {:?}）；首提案 `{}` → `{}`（authority=proposal）",
        report.proposals.len(),
        report.counts_by_remedy,
        first.map(|p| p.target_schema.as_str()).unwrap_or("<无>"),
        first.map(|p| p.remedy_action.as_str()).unwrap_or("<无>"),
    );
    Ok(())
}

pub(super) fn debts_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["seed-roots"])?;
    let mut request = closure_from(&args)?;
    if args.switch("seed-roots") {
        seed_caller_roots(&mut request);
    }
    let ledger = inventory_debts(&request);
    let violations = debt_ledger_violations(&ledger);
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "债务台账复算自检失败（Atlas 缺陷）：{}",
            violations.join("；")
        )));
    }
    crate::jsonio::emit(&args, &ledger)?;
    eprintln!(
        "rsi debts: 工单 {}（事实债 {} / 工程债 {} / 参照债 {}）；调用入口 {}；燃烧率 {:.4}；当前可穷尽可达 {}",
        ledger.counts.total,
        ledger.counts.missing,
        ledger.counts.needs_backend,
        ledger.counts.undetermined,
        ledger.entry_ports,
        ledger.burn.burn_rate,
        ledger.counts.reachable,
    );
    Ok(())
}
