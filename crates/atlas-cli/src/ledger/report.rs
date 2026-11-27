//! `atlas ledger report`：角色卡 → 自告知账本。

use atlas_ledger::report::{from_role, SelfReportLedger};
use atlas_ledger::RoleArtifact;

use crate::{Args, Fault};

use super::{out_path, read_json};

pub(super) fn cmd_report(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["cross-model"])?;
    let role_path = args.flag("role");
    let extra_path = args.flag("extra");
    if role_path.is_none() && extra_path.is_none() {
        return Err(Fault::Usage("至少给 --role 或 --extra 之一".to_string()));
    }

    let mut ledger = match role_path {
        Some(path) => {
            let role: RoleArtifact = read_json(path)?;
            from_role(&role)
                .map_err(|err| Fault::Runtime(format!("从角色卡生成账本失败：{err}")))?
        }
        None => {
            let extra: SelfReportLedger = read_json(extra_path.expect("checked above"))?;
            extra
        }
    };

    if role_path.is_some() {
        if let Some(path) = extra_path {
            let extra: SelfReportLedger = read_json(path)?;
            ledger
                .merge(extra)
                .map_err(|err| Fault::Runtime(format!("合并账本失败：{err}")))?;
        }
    } else {
        ledger
            .normalize()
            .map_err(|err| Fault::Runtime(format!("账本归一化失败：{err}")))?;
    }

    if args.switch("cross-model") {
        ledger
            .apply_cross_model()
            .map_err(|err| Fault::Runtime(format!("跨模型降级失败：{err}")))?;
    }

    let out = out_path(&args)?;
    crate::jsonio::write_json(&out, &ledger)?;
    let decisions = ledger.decision_entries().count();
    let exploration = ledger
        .reports
        .iter()
        .filter(|entry| entry.allowed_use == atlas_ledger::AllowedUse::Exploration)
        .count();
    let report_only = ledger
        .reports
        .iter()
        .filter(|entry| entry.allowed_use == atlas_ledger::AllowedUse::ReportOnly)
        .count();
    println!(
        "[ok] {}（reports={} decision={} exploration={} report_only={} unanswered={}）",
        out.display(),
        ledger.reports.len(),
        decisions,
        exploration,
        report_only,
        ledger.unanswered.len()
    );
    Ok(())
}
