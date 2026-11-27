//! `atlas check` 对 `atlas.coupling_*` 的语义闸。
//!
//! 契约层只核对字段形状；证书计数、区域剖面、逐格点状态、route 的逐层交换
//! 与总增益、maps 的算子长度都是跨字段规则，必须由语义层拦下。

use atlas_check::{check_artifact, CheckReport};
use atlas_prescribe::coupling::{
    solve_all, solve_route, ConstraintSpec, CouplingCorpus, CouplingMaps, CouplingModel,
    CouplingProblem, CouplingRoute, CouplingSolution, DirectionSpec, RankSpec, RidgeSpec,
    RouteContext, SiteBlock, SiteProblem, SolveContext, SCHEMA_COUPLING_PROBLEM,
};
use serde_json::{json, Value};

const RULE_PROBLEM: &str = "lint:coupling.problem_semantic_contract";
const RULE_SOLUTION: &str = "lint:coupling.semantic_contract";
const RULE_ROUTE: &str = "lint:coupling.route_semantic_contract";
const RULE_MAPS: &str = "lint:coupling.maps_semantic_contract";

fn exact_problem() -> CouplingProblem {
    let cov_bb = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
    let cov_bd = vec![vec![1.0, 0.0], vec![0.0, 0.5]];
    let null_gain = vec![
        0.0008, 0.0011, 0.0009, 0.0012, 0.0007, 0.0010, 0.0013, 0.0006,
    ];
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
            positions: 128,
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
        constraints: Vec::<ConstraintSpec>::new(),
        blocks: vec![atlas_prescribe::coupling::BlockSpec {
            id: "same".to_string(),
            lags: vec![0],
            description: "同位置".to_string(),
        }],
        ridge: RidgeSpec { lambda_rel: 0.01 },
        rank: RankSpec {
            budget: 2,
            gain_rule: 1.0,
        },
        null: atlas_prescribe::coupling::NullSpec {
            permutations: null_gain.len(),
            seed: 7,
        },
        sites: vec![SiteProblem {
            small_layer: 0,
            big_tap: 0,
            blocks: vec![SiteBlock {
                block: "same".to_string(),
                dim_b: 2,
                dim_g: 2,
                b_rms: 1.0,
                h_rms: 1.0,
                b_energy_frac: 1.0,
                cov_bb,
                objectives: vec![atlas_prescribe::coupling::ObjectiveStats {
                    id: "target".to_string(),
                    cov_bd,
                    d_norm2: 1.25,
                    d_energy_frac: 1.0,
                    gain_measured: 1.25 / 1.01,
                    null_gain,
                }],
                constraints: Vec::new(),
                positions: 128,
            }],
        }],
    }
}

fn solved() -> (CouplingSolution, CouplingMaps) {
    solve_all(
        &exact_problem(),
        &SolveContext {
            run: "unit",
            created_at: "2026-10-23T00:00:01+08:00",
        },
    )
    .expect("合成问题应可求解")
}

fn routed(solution: &CouplingSolution) -> CouplingRoute {
    solve_route(
        solution,
        &RouteContext {
            run: "unit",
            created_at: "2026-10-23T00:00:02+08:00",
            keep: 2,
            displacement_ceiling: None,
            only: None,
        },
    )
    .expect("合成解应可拼路")
}

fn rule_name(kind: &str) -> &'static str {
    match kind {
        "coupling_problem" => RULE_PROBLEM,
        "coupling_solution" => RULE_SOLUTION,
        "coupling_route" => RULE_ROUTE,
        "coupling_maps" => RULE_MAPS,
        other => panic!("未知 coupling kind：{other}"),
    }
}

fn entry<'a>(report: &'a CheckReport, kind: &str) -> &'a atlas_check::CheckEntry {
    let name = rule_name(kind);
    report
        .checks
        .iter()
        .find(|check| check.name == name)
        .unwrap_or_else(|| panic!("耦合语义规则 {name} 必须被执行：{:?}", report.checks))
}

fn value<T: serde::Serialize>(artifact: &T) -> Value {
    serde_json::to_value(artifact).expect("产物应可序列化")
}

#[test]
fn legal_coupling_artifacts_pass_the_semantic_gate() {
    let problem = value(&exact_problem());
    let (solution, maps) = solved();
    let route = routed(&solution);

    for (kind, artifact) in [
        ("coupling_problem", problem),
        ("coupling_solution", value(&solution)),
        ("coupling_route", value(&route)),
        ("coupling_maps", value(&maps)),
    ] {
        let report = check_artifact(kind, &artifact);
        let rule = entry(&report, kind);
        assert!(rule.ok, "{kind} 的语义闸不该报错：{:?}", rule.details);
        assert!(report.ok, "{kind} 整份报告不该失败：{:?}", report.checks);
    }
}

#[test]
fn hand_edited_solution_certificate_witness_is_rejected() {
    let (solution, _) = solved();
    let mut artifact = value(&solution);
    artifact["certificate"]["witness"] = json!({
        "small_layer": 99,
        "big_tap": 0,
        "block": "same"
    });
    let report = check_artifact("coupling_solution", &artifact);
    let rule = entry(&report, "coupling_solution");
    assert!(!rule.ok, "证书指向不存在的格点必须被拦下");
    assert!(
        rule.details.iter().any(|detail| detail.contains("witness")),
        "{:?}",
        rule.details
    );
}

#[test]
fn hand_edited_route_certificate_is_rejected() {
    let (solution, _) = solved();
    let mut artifact = value(&routed(&solution));
    // 主路明明有交换点，却把证书改成“没有 solved 格点”。
    artifact["certificate"]["kind"] = json!("no_solved_site");
    artifact["certificate"]["witness"] = Value::Null;
    let report = check_artifact("coupling_route", &artifact);
    let rule = entry(&report, "coupling_route");
    assert!(!rule.ok, "route 证书必须与主路一致");
    assert!(
        rule.details
            .iter()
            .any(|detail| detail.contains("no_solved_site")),
        "{:?}",
        rule.details
    );
}

#[test]
fn truncated_operator_is_rejected_by_dimensions() {
    let (_, maps) = solved();
    let mut artifact = value(&maps);
    artifact["maps"][0]["operator"] = json!([1.0]);
    let report = check_artifact("coupling_maps", &artifact);
    let rule = entry(&report, "coupling_maps");
    assert!(!rule.ok, "算子长度与 dim_b×dim_g 不符必须被拦下");
    assert!(
        rule.details
            .iter()
            .any(|detail| detail.contains("operator")),
        "{:?}",
        rule.details
    );
}
