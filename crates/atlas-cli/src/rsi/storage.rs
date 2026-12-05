//! 存储子命令：存储清单、投影与报告复算。

use super::*;

pub(super) fn storage_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let path = args.positional.first().ok_or_else(|| {
        Fault::Usage("storage 需要 <request.json>（显式张量 + 候选压缩计划）".into())
    })?;
    let request: StorageRequest = crate::jsonio::read_json(Path::new(path))?;
    let report = run_storage(&request)
        .map_err(|error| Fault::Runtime(format!("复合压缩失败：{}", error.reason())))?;
    let violations = storage_violations(&report);
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "压缩复算自检失败（Atlas 缺陷）：{}",
            violations.join("；")
        )));
    }
    crate::jsonio::emit(&args, &report)?;
    let measurements: usize = report.tensors.iter().map(|t| t.measurements.len()).sum();
    eprintln!(
        "rsi storage: {} 张量 × 计划，实测 {} 条；digest {}",
        report.tensors.len(),
        measurements,
        report.storage_digest,
    );
    Ok(())
}

pub(super) fn project_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let path = args
        .positional
        .first()
        .ok_or_else(|| Fault::Usage("project 需要 <request.json>".into()))?;
    let request: ProjectionRequest = crate::jsonio::read_json(Path::new(path))?;
    let report = run_projection(&request)
        .map_err(|error| Fault::Runtime(format!("轨迹投影失败：{}", error.reason())))?;
    let violations = projection_violations(&report);
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "轨迹投影复算自检失败（Atlas 缺陷）：{}",
            violations.join("；")
        )));
    }
    crate::jsonio::emit(&args, &report)?;
    eprintln!(
        "rsi project: base LL {:.6} → projected {:.6}；SFT 后 {:.6}；MH 接受 {}/{}",
        report.expert_base_log_likelihood,
        report.projected_base_log_likelihood,
        report.projected_trained_log_likelihood,
        report.accepted_transitions,
        report.attempted_transitions,
    );
    Ok(())
}

pub(super) fn report_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let path = args
        .positional
        .first()
        .ok_or_else(|| Fault::Usage("report 需要 <report.json>".into()))?;
    let report: RsiReport = crate::jsonio::read_json(Path::new(path))?;
    let violations = rsi_report_violations(&report);
    let summary = serde_json::json!({
        "ok": violations.is_empty(),
        "violations": violations,
        "c1": report.c1.established,
        "c4": report.c4.established,
        "c5": report.c5.compounded,
        "main_sealed": report.main.sealed_best,
    });
    crate::jsonio::emit(&args, &summary)?;
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "报告复算自检失败：{}",
            violations.join("；")
        )));
    }
    eprintln!("rsi report: 复算自检通过（主链 {} 轮）", report.main.rounds.len());
    Ok(())
}
