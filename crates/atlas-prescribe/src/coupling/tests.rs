//! 耦合求解器的契约测试：用可手算的线性关系验证增益、谱、约束投影与判定。

use super::solve::{solve, solve_all, SolveContext};
use super::types::*;

fn problem(
    cov_bb: Vec<Vec<f64>>,
    cov_bd: Vec<Vec<f64>>,
    gain_measured: f64,
    null_gain: Vec<f64>,
    cov_bp: Option<Vec<Vec<f64>>>,
    null_margin: Vec<f64>,
    budget: usize,
) -> CouplingProblem {
    let dim_b = cov_bb.len();
    let dim_g = cov_bd[0].len();
    let positions = 128;
    let constraints = if cov_bp.is_some() {
        vec![ConstraintSpec {
            id: "path".to_string(),
            label: "A/B 状态差".to_string(),
            sense: "nonnegative".to_string(),
        }]
    } else {
        Vec::new()
    };
    let constraint_stats = cov_bp.map_or_else(Vec::new, |matrix| {
        vec![ConstraintStats {
            id: "path".to_string(),
            cov_bp: matrix,
            p_norm2: 1.0,
            p_energy_frac: 1.0,
            null_margin,
        }]
    });
    CouplingProblem {
        schema: SCHEMA_COUPLING_PROBLEM.to_string(),
        created_at: "2026-10-23T00:00:00+08:00".to_string(),
        model: CouplingModel {
            id: "joint:test".to_string(),
            small: "test-small".to_string(),
            big: "test-big".to_string(),
            skeleton: "zero_bridge".to_string(),
            small_hidden: 8,
            big_hidden: 8,
        },
        corpus: CouplingCorpus {
            id: "test-corpus".to_string(),
            split: "train".to_string(),
            positions,
            seq_len: 8,
            batches: 2,
        },
        objectives: vec![
            DirectionSpec {
                id: "target".to_string(),
                label: "目标".to_string(),
                role: "objective".to_string(),
            },
            DirectionSpec {
                id: "response".to_string(),
                label: "响应".to_string(),
                role: "diagnostic".to_string(),
            },
        ],
        constraints,
        blocks: vec![BlockSpec {
            id: "same".to_string(),
            lags: vec![0],
            description: "同位置".to_string(),
        }],
        ridge: RidgeSpec { lambda_rel: 0.01 },
        rank: RankSpec {
            budget,
            gain_rule: 1.0,
        },
        null: NullSpec {
            permutations: null_gain.len(),
            seed: 7,
        },
        sites: vec![SiteProblem {
            small_layer: 0,
            big_tap: 0,
            blocks: vec![SiteBlock {
                block: "same".to_string(),
                dim_b,
                dim_g,
                b_rms: 1.0,
                h_rms: 1.0,
                b_energy_frac: 1.0,
                cov_bb,
                objectives: vec![ObjectiveStats {
                    id: "target".to_string(),
                    cov_bd,
                    d_norm2: 1.25,
                    d_energy_frac: 1.0,
                    gain_measured,
                    null_gain,
                }],
                constraints: constraint_stats,
                positions,
            }],
        }],
    }
}

fn ctx() -> SolveContext<'static> {
    SolveContext {
        run: "unit",
        created_at: "2026-10-23T00:00:01+08:00",
    }
}

/// b ~ N(0,I₂)，d = A b，A = diag(1, 0.5)。
fn exact_case() -> CouplingProblem {
    let cov_bb = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
    let cov_bd = vec![vec![1.0, 0.0], vec![0.0, 0.5]];
    // λ=0.01 ⟹ gain=(1+0.25)/1.01。
    let gain = 1.25 / 1.01;
    problem(
        cov_bb,
        cov_bd,
        gain,
        vec![
            0.0008, 0.0011, 0.0009, 0.0012, 0.0007, 0.0010, 0.0013, 0.0006,
        ],
        None,
        Vec::new(),
        2,
    )
}

#[test]
fn exact_linear_relation_captures_all() {
    let solution = solve(&exact_case(), &ctx()).unwrap();
    let site = &solution.sites[0];
    assert!((site.gain - 1.25 / 1.01).abs() < 1e-9, "{}", site.gain);
    assert!((site.capture - site.gain / 1.25).abs() < 1e-9);
    assert!(site.capture > 0.98 && site.capture <= 1.0);
    assert_eq!(site.status, SiteStatus::Solved);
    // 白化谱：σ = (1,0.5)/√1.01。
    assert!((site.spectrum[0] - 1.0 / 1.01f64.sqrt()).abs() < 1e-9);
    assert!(site.required_rank == 2);
    assert!(solution.best.is_some());
    assert_eq!(solution.certificate.kind, CertificateKind::Feasible);
}

#[test]
fn budget_gain_is_not_double_whitened() {
    let solution = solve(&exact_case(), &ctx()).unwrap();
    let site = &solution.sites[0];
    // 预算覆盖全部秩时，预算内增益必须等于全秩增益；多乘一次 Σ^{-1/2}
    // 会把白化谱重复计入并把排序带偏。
    assert!(
        (site.effective_gain_at_budget - site.effective_gain).abs() < 1e-9,
        "{} vs {}",
        site.effective_gain_at_budget,
        site.effective_gain
    );
}

#[test]
fn gain_recompute_mismatch_is_rejected() {
    let mut p = exact_case();
    p.sites[0].blocks[0].objectives[0].gain_measured = 9.0;
    let err = solve(&p, &ctx()).unwrap_err();
    assert!(err.contains("不一致"), "{err}");
}

#[test]
fn all_null_gains_are_not_identifiable() {
    let mut p = exact_case();
    p.sites[0].blocks[0].objectives[0].null_gain = vec![3.0, 2.5, 2.8, 3.1, 2.9, 3.2, 2.7, 3.0];
    let solution = solve(&p, &ctx()).unwrap();
    assert_eq!(solution.sites[0].status, SiteStatus::NotIdentifiable);
    assert_eq!(solution.certificate.kind, CertificateKind::NotIdentifiable);
    assert!(solution.best.is_none());
}

#[test]
fn rank_budget_limits_identifiability() {
    let mut p = exact_case();
    p.rank.budget = 1;
    // 秩 1 的增益是 1/1.01≈0.990，全秩 1.238；零分布放在两者之间。
    p.sites[0].blocks[0].objectives[0].null_gain = vec![1.0; 8];
    let solution = solve(&p, &ctx()).unwrap();
    let site = &solution.sites[0];
    assert!(site.gain > 1.0);
    assert_eq!(site.status, SiteStatus::RankLimited);
    assert_eq!(solution.certificate.kind, CertificateKind::RankLimitedAll);
}

#[test]
fn path_conflict_when_constraint_erases_gain() {
    let mut p = exact_case();
    // p = -0.5 d ⟹ 路径方向完全落在目标方向上；满足 p 约束就把增益抹平。
    let cov_bp = vec![vec![-0.5, 0.0], vec![0.0, -0.25]];
    p.sites[0].blocks[0].constraints = vec![ConstraintStats {
        id: "path".to_string(),
        cov_bp,
        p_norm2: 1.0,
        p_energy_frac: 1.0,
        null_margin: vec![-0.01, 0.0, 0.005, -0.005, 0.002, -0.002, 0.001, -0.001],
    }];
    p.constraints = vec![ConstraintSpec {
        id: "path".to_string(),
        label: "A/B 状态差".to_string(),
        sense: "nonnegative".to_string(),
    }];
    let solution = solve(&p, &ctx()).unwrap();
    let site = &solution.sites[0];
    let path = site.path.as_ref().unwrap();
    assert!(path.binding);
    assert!(path.controllable);
    assert!((path.gain_after - 0.0).abs() < 1e-9, "{}", path.gain_after);
    assert!((path.cost_of_feasibility - site.gain).abs() < 1e-9);
    assert_eq!(site.status, SiteStatus::PathConflict);
    assert_eq!(solution.certificate.kind, CertificateKind::PathConflictAll);
}

#[test]
fn path_margin_within_null_is_not_binding() {
    let mut p = exact_case();
    let cov_bp = vec![vec![0.02, 0.0], vec![0.0, 0.01]];
    p.sites[0].blocks[0].constraints = vec![ConstraintStats {
        id: "path".to_string(),
        cov_bp,
        p_norm2: 1.0,
        p_energy_frac: 1.0,
        null_margin: vec![-0.01, 0.0, 0.005, -0.005, 0.002, -0.002, 0.001, -0.001],
    }];
    p.constraints = vec![ConstraintSpec {
        id: "path".to_string(),
        label: "A/B 状态差".to_string(),
        sense: "nonnegative".to_string(),
    }];
    let solution = solve(&p, &ctx()).unwrap();
    let path = solution.sites[0].path.as_ref().unwrap();
    assert!(!path.binding);
    assert!((path.margin - 0.0247525).abs() < 1e-6, "{}", path.margin);
    assert_eq!(solution.sites[0].status, SiteStatus::Solved);
}

#[test]
fn validation_rejects_null_length_mismatch() {
    let mut p = exact_case();
    p.sites[0].blocks[0].objectives[0].null_gain.truncate(3);
    let err = solve(&p, &ctx()).unwrap_err();
    assert!(err.contains("null_gain"), "{err}");
}

#[test]
fn validation_rejects_bad_schema() {
    let mut p = exact_case();
    p.schema = "atlas.coupling_problem/2".to_string();
    let err = solve(&p, &ctx()).unwrap_err();
    assert!(err.contains("schema"), "{err}");
}

// ---------------------------------------------------------------------------
// coupling_route：逐格点解 → 路
// ---------------------------------------------------------------------------

use std::collections::BTreeMap;

use super::{solve_route, RouteCertificateKind, RouteContext, RouteFamily};

fn solved_site(layer: usize, tap: usize, gain: f64, status: SiteStatus) -> SiteSolution {
    SiteSolution {
        small_layer: layer,
        big_tap: tap,
        block: "same".to_string(),
        gain,
        capture: 0.01,
        null_gain_mean: 0.0,
        null_gain_q95: 0.001,
        null_gain_sd: 1.0,
        null_z: gain,
        capture_null_q95: 0.0,
        spectrum: Vec::new(),
        spectrum_gain_share: Vec::new(),
        capture_at_budget: 0.01,
        required_rank: 1,
        displacement_ratio: 0.1,
        map_fro: 0.1,
        path: None,
        objective_capture: BTreeMap::new(),
        effective_gain: gain,
        effective_gain_at_budget: gain,
        status,
    }
}

fn solution_of(sites: Vec<SiteSolution>) -> CouplingSolution {
    let n_solved = sites
        .iter()
        .filter(|s| s.status == SiteStatus::Solved)
        .count();
    CouplingSolution {
        schema: super::types::SCHEMA_COUPLING_SOLUTION.to_string(),
        run: "unit".to_string(),
        model: "joint:test".to_string(),
        corpus: "test-corpus".to_string(),
        skeleton: "zero_bridge".to_string(),
        assumptions: CouplingAssumptions {
            objective: "target".to_string(),
            n_objectives: 1,
            lambda_rel: 0.01,
            rank_budget: 2,
            gain_rule: 1.0,
            null_permutations: 4,
            null_seed: 7,
            basis: "unit".to_string(),
        },
        sites: sites.clone(),
        best: None,
        region: RegionProfile {
            best_small_layer: None,
            best_big_tap: None,
            layers: Vec::new(),
            taps: Vec::new(),
        },
        certificate: Certificate {
            kind: CertificateKind::Feasible,
            statement: "unit".to_string(),
            witness: None,
            n_sites: sites.len(),
            n_identifiable: n_solved,
            n_solved,
        },
        missing_measurements: Vec::new(),
        evidence: Vec::new(),
        why: Vec::new(),
        created_at: "2026-10-23T00:00:00+08:00".to_string(),
    }
}

fn route_ctx() -> RouteContext<'static> {
    RouteContext {
        run: "unit",
        created_at: "2026-10-23T00:00:02+08:00",
        keep: 2,
        displacement_ceiling: None,
        only: None,
    }
}

#[test]
fn monotone_route_never_goes_back_to_a_shallower_tap() {
    let solution = solution_of(vec![
        solved_site(0, 5, 10.0, SiteStatus::Solved),
        solved_site(1, 2, 100.0, SiteStatus::Solved),
    ]);
    let artifact = solve_route(&solution, &route_ctx()).unwrap();
    let monotone = artifact
        .alternatives
        .iter()
        .chain(std::iter::once(&artifact.primary))
        .find(|plan| plan.family == RouteFamily::Monotone)
        .unwrap();
    // 单调路：要么 l0 用 t5（10）、l1 只能 ≥t5（无格点）；要么跳过 l0、
    // l1 用 t2（100）。后者更大，且没有“l0 t5 + l1 t2”这种回退（=110）。
    assert_eq!(monotone.total_gain_linearized, 100.0);
    assert_eq!(monotone.covered_layers, 1);
    assert_eq!(monotone.weight_update_layers, vec![0]);
    assert_eq!(monotone.exchanges[0].big_tap, 2);
    // 独立路没有流水线约束，两层都能接。
    let independent = artifact
        .alternatives
        .iter()
        .chain(std::iter::once(&artifact.primary))
        .find(|plan| plan.family == RouteFamily::Independent)
        .unwrap();
    assert!((independent.total_gain_linearized - 110.0).abs() < 1e-9);
    assert_eq!(independent.exchanges.len(), 2);
}

#[test]
fn monotone_is_nondecreasing_and_consumes_big_prefix_depth() {
    let solution = solution_of(vec![
        solved_site(0, 3, 1.0, SiteStatus::Solved),
        solved_site(1, 3, 5.0, SiteStatus::Solved),
        solved_site(1, 6, 2.0, SiteStatus::Solved),
    ]);
    let artifact = solve_route(&solution, &route_ctx()).unwrap();
    assert_eq!(artifact.certificate.kind, RouteCertificateKind::Feasible);
    assert_eq!(artifact.primary.total_gain_linearized, 6.0);
    let taps: Vec<usize> = artifact
        .primary
        .exchanges
        .iter()
        .map(|e| e.big_tap)
        .collect();
    assert_eq!(taps, vec![3, 3]);
    assert_eq!(artifact.primary.big_depth_used, 4);
    assert_eq!(artifact.primary.big_depth_available, 7);
}

#[test]
fn no_solved_site_is_a_certificate_not_an_empty_search() {
    let solution = solution_of(vec![
        solved_site(0, 2, 0.0, SiteStatus::NotIdentifiable),
        solved_site(0, 4, 0.0, SiteStatus::PathConflict),
    ]);
    let artifact = solve_route(&solution, &route_ctx()).unwrap();
    assert_eq!(
        artifact.certificate.kind,
        RouteCertificateKind::NoSolvedSite
    );
    assert_eq!(artifact.primary.covered_layers, 0);
    assert_eq!(artifact.primary.weight_update_layers, vec![0]);
    assert!(!artifact.primary.segments.iter().any(|s| s.tower == "big"));
}

#[test]
fn route_rejects_a_solution_from_another_schema() {
    let mut solution = solution_of(vec![solved_site(0, 1, 1.0, SiteStatus::Solved)]);
    solution.schema = "atlas.coupling_solution/2".to_string();
    let err = solve_route(&solution, &route_ctx()).unwrap_err();
    assert!(err.contains("schema"), "{err}");
}

#[test]
fn maps_export_carries_every_site_and_the_constrained_operator() {
    let (solution, maps) = solve_all(&exact_case(), &ctx()).unwrap();
    assert_eq!(maps.schema, SCHEMA_COUPLING_MAPS);
    assert_eq!(maps.maps.len(), solution.sites.len());
    let site = &solution.sites[0];
    let map = &maps.maps[0];
    assert_eq!(
        (map.small_layer, map.big_tap),
        (site.small_layer, site.big_tap)
    );
    assert_eq!((map.dim_b, map.dim_g), (2, 2));
    assert_eq!(map.operator.len(), 4);
    // 没有路径约束时导出的是 W*；Frobenius 必须与解里报的一致。
    let fro = map.operator.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!(
        (fro - site.map_fro).abs() < 1e-9,
        "{fro} vs {}",
        site.map_fro
    );
}
