//! `atlas prescribe projection-problem`：投影问题 → `atlas.projection_solution/1`。
//!
//! 输入是显式绑定的基座/语料/需求/候选算子；求解只读投影场，可选消费语料画像
//! （支撑算子）与 `atlas.fitness_test/1`（组合 `ΔΔ`）。不训练、不补测量。

use std::path::{Path, PathBuf};

use atlas_prescribe::fitness::FitnessMeasurement;
use atlas_prescribe::profile::CorpusProfile;
use atlas_prescribe::projection::{solve, ProjectionProblem, SolveContext, SolveThresholds};
use atlas_prescribe::verdict::FieldArtifact;

use crate::{Args, Fault};

use super::{field_run_id, file_receipt, now_iso, read_json, write_json};

fn threshold(args: &Args, name: &str, range: (f64, f64)) -> Result<f64, Fault> {
    let raw = args.flag(name).ok_or_else(|| {
        Fault::Usage(format!(
            "缺 --{name}：判定阈值必须由调用方给出（真实参照不能硬编码默认值）"
        ))
    })?;
    let value: f64 = raw
        .parse()
        .map_err(|_| Fault::Usage(format!("--{name} 必须是数字")))?;
    if !(range.0..=range.1).contains(&value) {
        return Err(Fault::Usage(format!(
            "--{name} 必须在 [{},{}]",
            range.0, range.1
        )));
    }
    Ok(value)
}

/// 求解入口。
pub(super) fn cmd_projection_problem(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let problem_path = PathBuf::from(
        args.flag("problem")
            .ok_or_else(|| Fault::Usage("projection-problem 缺 --problem".to_string()))?,
    );
    let field_path = PathBuf::from(
        args.flag("field")
            .ok_or_else(|| Fault::Usage("projection-problem 缺 --field".to_string()))?,
    );
    let out = PathBuf::from(
        args.flag("out")
            .ok_or_else(|| Fault::Usage("projection-problem 缺 --out".to_string()))?,
    );
    let problem: ProjectionProblem = read_json(&problem_path)?;
    let field: FieldArtifact = read_json(&field_path)?;
    let (registry, registry_receipt) = super::load_registry(&args)?;
    let profile: Option<CorpusProfile> = args
        .flag("profile")
        .map(|path| read_json(Path::new(path)))
        .transpose()?;
    let measurement: Option<FitnessMeasurement> = args
        .flag("measurement")
        .map(|path| read_json(Path::new(path)))
        .transpose()?;

    let thresholds = SolveThresholds {
        path_conflict_floor: threshold(&args, "path-conflict-floor", (-1.0, 0.0))?,
        support_floor: threshold(&args, "support-floor", (0.0, 1.0))?,
    };
    thresholds.validate().map_err(Fault::Usage)?;

    let mut receipts = vec![
        file_receipt("problem", &problem_path)?,
        file_receipt("field", &field_path)?,
    ];
    if let Some(path) = args.flag("profile") {
        receipts.push(file_receipt("profile", Path::new(path))?);
    }
    if let Some(path) = args.flag("measurement") {
        receipts.push(file_receipt("measurement", Path::new(path))?);
    }
    if let Some(receipt) = registry_receipt {
        receipts.push(receipt);
    }
    let created_at = now_iso();
    let run = field_run_id(&field_path, args.flag("run"));
    let solution = solve(
        &problem,
        &field,
        profile.as_ref(),
        measurement.as_ref(),
        &registry,
        &SolveContext {
            run: &run,
            created_at: &created_at,
            evidence: receipts,
            thresholds,
        },
    )
    .map_err(|e| Fault::Runtime(format!("{}：{e}", problem_path.display())))?;

    write_json(&out, &solution)?;
    eprintln!(
        "{} status={:?} selection={} coverage={:.4} cost={:.3} missing={}",
        solution.run,
        solution.status,
        if solution.selection.operators.is_empty() {
            "∅".to_string()
        } else {
            solution.selection.operators.join("+")
        },
        solution.selection.coverage,
        solution.selection.cost,
        solution.missing_measurements.len()
    );
    for diagnostic in &solution.diagnostics {
        eprintln!(
            "  {:?} {}: {}",
            diagnostic.kind, diagnostic.subject, diagnostic.message
        );
    }
    eprintln!(
        "projection solution 写入 {}（schema {}）",
        out.display(),
        solution.schema
    );
    Ok(())
}
