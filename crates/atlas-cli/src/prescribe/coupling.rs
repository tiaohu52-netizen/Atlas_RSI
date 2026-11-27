//! `atlas prescribe coupling`：`atlas.coupling_problem/1` → `atlas.coupling_solution/1`。
//!
//! 入口只负责读契约、调用求解器、落盘与留证据；求解、谱分解、约束投影与判定
//! 全部在 `atlas_prescribe::coupling`（纯 Rust）。

use std::collections::BTreeSet;
use std::path::Path;

use atlas_prescribe::coupling::{
    solve, solve_all, solve_route, CouplingProblem, CouplingSolution, RouteContext, SolveContext,
    SCHEMA_COUPLING_MAPS, SCHEMA_COUPLING_PROBLEM, SCHEMA_COUPLING_ROUTE, SCHEMA_COUPLING_SOLUTION,
};

use crate::{Args, Fault};

use super::{file_receipt, now_iso, read_json, run_id, write_json};

/// coupling 入口。
pub(super) fn cmd_coupling(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let problem_path = args
        .flag("problem")
        .ok_or_else(|| Fault::Usage("coupling 缺 --problem <coupling_problem.json>".to_string()))?;
    let out = args
        .flag("out")
        .ok_or_else(|| Fault::Usage("coupling 缺 --out <solution.json>".to_string()))?;
    let path = Path::new(problem_path);
    let problem: CouplingProblem = read_json(path)?;
    if problem.schema != SCHEMA_COUPLING_PROBLEM {
        return Err(Fault::Runtime(format!(
            "{} 的 schema 是 {:?}，不是 {SCHEMA_COUPLING_PROBLEM}",
            path.display(),
            problem.schema
        )));
    }
    let run = run_id(path, args.flag("run"));
    let ctx = SolveContext {
        run: &run,
        created_at: &now_iso(),
    };
    let solution = match args.flag("maps-out") {
        None => solve(&problem, &ctx).map_err(Fault::Runtime)?,
        Some(maps_out) => {
            let (mut solution, maps) = solve_all(&problem, &ctx).map_err(Fault::Runtime)?;
            write_json(Path::new(maps_out), &maps)?;
            eprintln!(
                "coupling maps 写入 {maps_out}；operators={}（schema {SCHEMA_COUPLING_MAPS}）",
                maps.maps.len()
            );
            solution
                .missing_measurements
                .retain(|item| !item.starts_with("operator_export"));
            solution
        }
    };
    write_json(Path::new(out), &solution)?;

    eprintln!(
        "coupling 写入 {out}；run={run} sites={} solved={} certificate={:?}（schema {SCHEMA_COUPLING_SOLUTION}）",
        solution.certificate.n_sites,
        solution.certificate.n_solved,
        solution.certificate.kind
    );
    if let Some(best) = &solution.best {
        eprintln!(
            "最优格点：small_layer={} big_tap={} gain={:.6} capture={:.6} required_rank={} displacement_ratio={:.6}",
            best.small_layer, best.big_tap, best.effective_gain, best.capture, best.required_rank, best.displacement_ratio
        );
    }
    eprintln!("证据 {}", file_receipt("problem", path)?);
    Ok(())
}

/// `atlas prescribe coupling-route` 入口：逐格点解 → 可执行的路。
pub(super) fn cmd_route(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let solution_path = args.flag("solution").ok_or_else(|| {
        Fault::Usage("coupling-route 缺 --solution <coupling_solution.json>".to_string())
    })?;
    let out = args
        .flag("out")
        .ok_or_else(|| Fault::Usage("coupling-route 缺 --out <route.json>".to_string()))?;
    let keep: usize = args
        .flag("keep")
        .map(|raw| {
            raw.parse()
                .map_err(|_| Fault::Usage("--keep 必须是整数".to_string()))
        })
        .transpose()?
        .unwrap_or(3);
    let only: Option<BTreeSet<(usize, usize)>> = args
        .flag("only")
        .map(|raw| {
            raw.split(',')
                .map(|item| {
                    let (layer, tap) = item
                        .split_once(':')
                        .ok_or_else(|| Fault::Usage("--only 的格式是 l:t[,l:t…]".to_string()))?;
                    let layer = layer
                        .parse()
                        .map_err(|_| Fault::Usage("--only 的层必须是整数".to_string()))?;
                    let tap = tap
                        .parse()
                        .map_err(|_| Fault::Usage("--only 的 tap 必须是整数".to_string()))?;
                    Ok((layer, tap))
                })
                .collect::<Result<BTreeSet<_>, Fault>>()
        })
        .transpose()?;
    let ceiling: Option<f64> = args
        .flag("displacement-ceiling")
        .map(|raw| {
            raw.parse()
                .map_err(|_| Fault::Usage("--displacement-ceiling 必须是正数".to_string()))
        })
        .transpose()?;
    let path = Path::new(solution_path);
    let solution: CouplingSolution = read_json(path)?;
    let run = run_id(path, args.flag("run"));
    let artifact = solve_route(
        &solution,
        &RouteContext {
            run: &run,
            created_at: &now_iso(),
            keep,
            displacement_ceiling: ceiling,
            only,
        },
    )
    .map_err(Fault::Runtime)?;
    write_json(Path::new(out), &artifact)?;

    eprintln!(
        "coupling-route 写入 {out}；run={run} 主路={} covered={} total_gain={:.6} 证书={:?}（schema {SCHEMA_COUPLING_ROUTE}）",
        artifact.primary.id,
        artifact.primary.covered_layers,
        artifact.primary.total_gain_linearized,
        artifact.certificate.kind
    );
    for segment in &artifact.primary.segments {
        eprintln!(
            "  段 {}：{} 层 [{},{}) {}",
            segment.id, segment.tower, segment.from, segment.to, segment.note
        );
    }
    eprintln!("证据 {}", file_receipt("solution", path)?);
    Ok(())
}
