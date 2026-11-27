//! `atlas prescribe audit`：训练侧轨迹测量 + 零训练参照 → `atlas.audit/1`。
//!
//! 只读评估，不训练、不改流、不回写参照。所有输入绑定（模型/语料/切分/probe）
//! 先由审计核心校验；t=0 与 probe 基线不一致直接失败。

use std::fs;
use std::path::{Path, PathBuf};

use atlas_prescribe::audit::trace::TrajectoryTrace;
use atlas_prescribe::audit::{build, AuditInput};
use atlas_prescribe::ideal::IdealArtifact;
use atlas_prescribe::ideal_traj::types::IdealTrajectoryArtifact;
use atlas_prescribe::probe::ProbeArtifact;
use atlas_prescribe::read_token_stream;

use crate::{Args, Fault};

use super::{now_iso, read_json, sha256_hex, write_json};

pub(super) fn cmd_audit(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let ideal_traj_path = required_path(&args, "ideal-traj")?;
    let trace_path = required_path(&args, "trace")?;
    let probe_path = required_path(&args, "probe")?;
    let out = required_path(&args, "out")?;

    let ideal_traj: IdealTrajectoryArtifact = read_json(&ideal_traj_path)?;
    let trace: TrajectoryTrace = read_json(&trace_path)?;
    let (probe, probe_digest) = read_probe(&probe_path)?;
    let ideal = match args.flag("ideal") {
        Some(raw) => Some(read_json::<IdealArtifact, _>(Path::new(raw))?),
        None => None,
    };
    let stream_path = args
        .flag("stream")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(&probe.corpus.stream));
    let stream = read_token_stream(&stream_path)
        .map_err(|e| Fault::Runtime(format!("读流 {} 失败：{e}", stream_path.display())))?;

    let bootstrap: usize = args.number("bootstrap-resamples", "正整数")?;
    if bootstrap == 0 {
        return Err(Fault::Usage("--bootstrap-resamples 必须 > 0".to_string()));
    }
    let nll_tolerance: f64 = args.number("nll-tolerance", "非负浮点")?;
    let base_gap_tolerance: f64 = args.number("base-gap-tolerance", "非负浮点")?;
    if nll_tolerance < 0.0
        || base_gap_tolerance < 0.0
        || !nll_tolerance.is_finite()
        || !base_gap_tolerance.is_finite()
    {
        return Err(Fault::Usage(
            "容差必须是非负有限浮点，且必须显式给出".to_string(),
        ));
    }

    let created_at = now_iso();
    let input = AuditInput {
        ideal_traj: &ideal_traj,
        trace: &trace,
        probe: &probe,
        stream: &stream,
        ideal: ideal.as_ref(),
        probe_digest: &probe_digest,
        bootstrap_resamples: bootstrap,
        nll_tolerance,
        base_gap_tolerance,
        created_at: &created_at,
        atlas_version: env!("CARGO_PKG_VERSION"),
    };
    let artifact = build(&input).map_err(|e| Fault::Runtime(e.to_string()))?;
    write_json(&out, &artifact)?;

    let rho_model = artifact
        .step(artifact.steps.last().map(|step| step.step).unwrap_or(0))
        .and_then(|step| step.rho_model)
        .map(|value| format!("{value:.3}"))
        .unwrap_or_else(|| "null".to_string());
    eprintln!(
        "审计 {}: steps={} 动力学={} normalizer={} ρ_model={} 分叉={} 饱和={}",
        out.display(),
        artifact.steps.len(),
        artifact.manifest.rungs_in_dynamics.join(","),
        artifact.normalizer.status,
        rho_model,
        artifact
            .fork
            .step
            .map(|step| step.to_string())
            .unwrap_or_else(|| "none".to_string()),
        artifact.saturation.order
    );
    Ok(())
}

fn read_probe(path: &Path) -> Result<(ProbeArtifact, String), Fault> {
    let bytes =
        fs::read(path).map_err(|e| Fault::Runtime(format!("读 {} 失败：{e}", path.display())))?;
    let probe: ProbeArtifact = serde_json::from_slice(&bytes)
        .map_err(|e| Fault::Runtime(format!("解析 {} 失败：{e}", path.display())))?;
    let digest = format!("sha256:{}", sha256_hex(&bytes));
    Ok((probe, digest))
}

fn required_path(args: &Args, name: &str) -> Result<PathBuf, Fault> {
    args.flag(name)
        .map(PathBuf::from)
        .ok_or_else(|| Fault::Usage(format!("audit 缺 --{name}")))
}
