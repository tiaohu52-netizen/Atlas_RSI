//! `atlas ledger program`：函数账本 + 程序账本。

use atlas_ledger::program::{build, ProgramLedger};

use crate::{Args, Fault};

use super::{out_path, read_json};

pub(super) fn cmd_program(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let input = args
        .positional
        .first()
        .map(|value| value.as_str())
        .or_else(|| args.flag("input"))
        .ok_or_else(|| Fault::Usage("缺程序账本输入文件".to_string()))?;
    let mut ledger: ProgramLedger = read_json(input)?;
    if let Some(raw) = args.flag("reach-floor") {
        ledger.reach_floor = raw
            .parse::<f64>()
            .map_err(|err| Fault::Usage(format!("--reach-floor 不是数：{err}")))?;
    }
    let out = out_path(&args)?;
    let ledger = build(ledger).map_err(|err| Fault::Runtime(format!("程序账本构建失败：{err}")))?;
    crate::jsonio::write_json(&out, &ledger)?;
    println!(
        "[ok] {}（modules={} mapped={} distributed={} unknown={} uncovered_high_reach={}）",
        out.display(),
        ledger.modules.len(),
        ledger.coverage.mapped,
        ledger.coverage.distributed,
        ledger.coverage.unknown,
        ledger.uncovered_high_reach.len()
    );
    Ok(())
}
