//! `atlas prescribe screen`：probe + profile（+ 可选 calibration / projection）→
//! `atlas.training_plan/1`。

use std::path::{Path, PathBuf};

use serde_json::json;

use atlas_prescribe::calibrate::Calibration;
use atlas_prescribe::gates::{screen, ScreenInput};
use atlas_prescribe::ideal::IdealArtifact;
use atlas_prescribe::ideal_traj::IdealTrajectoryArtifact;
use atlas_prescribe::plan::{Budget, Objective};
use atlas_prescribe::probe::ProbeArtifact;
use atlas_prescribe::profile::CorpusProfile;
use atlas_prescribe::projection::ProjectionSolution;

use crate::{Args, Fault};

use super::{file_receipt, now_iso, read_json, write_json};

fn split_list(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .collect()
}

pub(super) fn cmd_screen(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let probe_path = PathBuf::from(
        args.flag("probe")
            .ok_or_else(|| Fault::Usage("screen 缺 --probe".to_string()))?,
    );
    let profile_path = PathBuf::from(
        args.flag("profile")
            .ok_or_else(|| Fault::Usage("screen 缺 --profile".to_string()))?,
    );
    let probe: ProbeArtifact = read_json(&probe_path)?;
    let profile: CorpusProfile = read_json(&profile_path)?;
    let calibration: Option<Calibration> = match args.flag("calibration") {
        Some(p) => Some(read_json(Path::new(p))?),
        None => None,
    };
    let projection: Option<ProjectionSolution> = match args.flag("projection") {
        Some(p) => Some(read_json(Path::new(p))?),
        None => None,
    };
    let ideal: Option<IdealArtifact> = match args.flag("ideal") {
        Some(p) => Some(read_json(Path::new(p))?),
        None => None,
    };
    let ideal_traj: Option<IdealTrajectoryArtifact> = match args.flag("ideal-traj") {
        Some(p) => Some(read_json(Path::new(p))?),
        None => None,
    };
    let target_rungs = split_list(
        args.flag("target-rungs")
            .ok_or_else(|| Fault::Usage("screen 缺 --target-rungs（必须预注册）".to_string()))?,
    );
    let must_not_degrade = split_list(args.flag("must-not-degrade").unwrap_or(""));
    let vram: f64 = args.number("vram-gib", "正数")?;
    let minutes: f64 = args.number("minutes", "正数")?;
    if !(vram > 0.0 && vram.is_finite() && minutes > 0.0 && minutes.is_finite()) {
        return Err(Fault::Usage(
            "--vram-gib / --minutes 必须是正的有限数".to_string(),
        ));
    }
    let reachability_floor: f64 = args.number("reachability-floor", "0–1 的数字")?;
    if !(0.0..=1.0).contains(&reachability_floor) {
        return Err(Fault::Usage(
            "--reachability-floor 必须在 [0,1]".to_string(),
        ));
    }
    let objective = Objective {
        target_rungs,
        must_not_degrade,
        reachability_floor,
        budget: Budget {
            vram_gib: vram,
            minutes,
        },
        constraints: json!({}),
    };
    let mut receipts = vec![
        file_receipt("probe", &probe_path)?,
        file_receipt("profile", &profile_path)?,
    ];
    if let Some(p) = args.flag("calibration") {
        receipts.push(file_receipt("calibration", Path::new(p))?);
    }
    if let Some(p) = args.flag("projection") {
        receipts.push(file_receipt("projection", Path::new(p))?);
    }
    if let Some(p) = args.flag("ideal") {
        receipts.push(file_receipt("ideal", Path::new(p))?);
    }
    if let Some(p) = args.flag("ideal-traj") {
        receipts.push(file_receipt("ideal_traj", Path::new(p))?);
    }
    let plan = screen(ScreenInput {
        probe: &probe,
        profile: &profile,
        calibration: calibration.as_ref(),
        projection: projection.as_ref(),
        ideal: ideal.as_ref(),
        ideal_traj: ideal_traj.as_ref(),
        objective,
        created_at: now_iso(),
        receipts,
    })
    .map_err(|e| Fault::Runtime(e.to_string()))?;
    let out = args
        .flag("out")
        .ok_or_else(|| Fault::Usage("screen 缺 --out".to_string()))?;
    write_json(Path::new(out), &plan)?;
    if let Some(projection) = &plan.projection {
        eprintln!(
            "投影门：{}（覆盖 {:.3}，选中 {}）",
            serde_json::to_string(&projection.status).unwrap_or_else(|_| "unknown".to_string()),
            projection.coverage,
            if projection.selected_operators.is_empty() {
                "∅".to_string()
            } else {
                projection.selected_operators.join("+")
            }
        );
    }
    match &plan.recommendation.method {
        Some(m) => eprintln!(
            "处方 {out}：推荐 {m}；备选 {:?}；缺测 {} 项",
            plan.recommendation.alternatives,
            plan.recommendation.missing_measurements.len()
        ),
        None => eprintln!(
            "处方 {out}：no_recommendation（{}）",
            plan.recommendation.why.join("；")
        ),
    }
    Ok(())
}
