//! `atlas prescribe variance`：跨 A 的方差分解入口。

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use atlas_prescribe::audit::AuditArtifact;
use atlas_prescribe::variance::{decompose, VarianceSet};

use crate::{Args, Fault};

use super::{now_iso, read_json, write_json};

/// 入口。
pub(super) fn cmd_variance(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let set_path = PathBuf::from(
        args.flag("set")
            .ok_or_else(|| Fault::Usage("variance 缺 --set".to_string()))?,
    );
    let out = args
        .flag("out")
        .ok_or_else(|| Fault::Usage("variance 缺 --out".to_string()))?;
    let set: VarianceSet = read_json(&set_path)?;
    set.validate().map_err(Fault::Runtime)?;

    let root = set_path.parent().unwrap_or_else(|| Path::new("."));
    let mut audits = BTreeMap::new();
    for arm in &set.arms {
        for run in &arm.runs {
            let path = resolve(root, &run.audit);
            let audit: AuditArtifact = read_json(&path)?;
            audits.insert(run.audit.clone(), audit);
        }
    }
    let decomposition = decompose(&set, &audits, &now_iso()).map_err(Fault::Runtime)?;
    write_json(Path::new(out), &decomposition)?;
    eprintln!(
        "variance 写入 {out}；arms={} runs={}+{} ratio={:?} supported={:?}",
        decomposition.arms.len(),
        decomposition.d_model.n_runs,
        decomposition.d_traj.n_runs,
        decomposition.variance_ratio,
        decomposition.supported
    );
    Ok(())
}

fn resolve(root: &Path, path: &str) -> PathBuf {
    let candidate = PathBuf::from(path);
    if candidate.is_absolute() {
        candidate
    } else {
        root.join(candidate)
    }
}
