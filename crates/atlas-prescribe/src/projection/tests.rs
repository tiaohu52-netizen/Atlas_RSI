//! 投影问题的单元测试：集合覆盖、预算、Pareto、ΔΔ 与绑定校验。

use serde_json::{json, Value};

use crate::fitness::FitnessMeasurement;
use crate::verdict::{FieldArtifact, OperatorKind, OperatorRegistry, OperatorRegistryFile};

use super::types::*;
use super::{solve, CoverStatus, DiagnosticKind, ProjectionProblem, SolveContext};

/// 测试用显式策略：生产代码不再提供 `Default`。
fn test_solve_thresholds() -> super::SolveThresholds {
    super::SolveThresholds {
        path_conflict_floor: -0.20,
        support_floor: 1.0,
    }
}

fn field_artifact() -> FieldArtifact {
    serde_json::from_value(json!({
        "schema": "atlas.field.probe/1",
        "model": {"id": "m"},
        "corpus": {"id": "c"},
        "summary": {"target_energy_total": 400.0, "reachable_energy_frac": 0.5},
        "field": {"null": "random rank-8 subspace capture"},
        "modules": [
            module("embed", 100.0, 0.9, 0.01, 0.1),
            module("attn", 100.0, 0.9, 0.01, 0.1),
            module("mlp", 100.0, 0.9, 0.01, 0.1),
            module("ssm", 100.0, 0.9, 0.01, 0.1)
        ]
    }))
    .expect("field")
}

fn module(role: &str, numel: f64, best: f64, random: f64, cos: f64) -> Value {
    json!({
        "module": role,
        "role": role,
        "weight_numel": numel,
        "target_rms_weight": 1.0,
        "reach_lora": 1,
        "best_capture_r": best,
        "random_capture_r": random,
        "cos_response_path": cos
    })
}

fn operator(id: &str, cost: f64) -> Value {
    json!({"id": id, "cost": cost, "budget": {}})
}

fn problem(target_roles: Vec<&str>, operators: Vec<Value>, constraint: Value) -> ProjectionProblem {
    serde_json::from_value(json!({
        "schema": SCHEMA_PROJECTION_PROBLEM,
        "base": {"id": "m"},
        "data": {"id": "c", "split": "train"},
        "objective": {"kind": "sft", "metric": "fisher"},
        "requirement": {
            "capability_vector": ["test"],
            "target_roles": target_roles,
            "target_rungs": ["R0"]
        },
        "operators": operators,
        "resolution": ["R0", "R1"],
        "evidence_level": "corpus",
        "constraint": constraint
    }))
    .expect("problem")
}

fn measurement(arms: Value) -> FitnessMeasurement {
    serde_json::from_value(json!({
        "schema": "atlas.fitness_test/1",
        "model": "m",
        "corpus": "c",
        "base": {"__overall__": {"ce": 2.0, "n": 10}},
        "arms": arms
    }))
    .expect("measurement")
}

fn run(
    problem: &ProjectionProblem,
    measurement: Option<&FitnessMeasurement>,
) -> ProjectionSolution {
    let registry = OperatorRegistry::builtin();
    solve(
        problem,
        &field_artifact(),
        None,
        measurement,
        &registry,
        &SolveContext {
            run: "test",
            created_at: "2026-10-22T00:00:00Z",
            evidence: vec!["field:test".to_string()],
            thresholds: test_solve_thresholds(),
        },
    )
    .expect("solution")
}

fn field_without_role(role: &str) -> FieldArtifact {
    let mut field = field_artifact();
    let removed = field.modules.iter().filter(|m| m.role == role).count();
    assert!(removed > 0, "夹具里必须有 {role} 模块");
    let kept_energy: f64 = field
        .modules
        .iter()
        .filter(|m| m.role != role)
        .map(crate::verdict::module_energy)
        .sum();
    field.modules.retain(|m| m.role != role);
    field.summary.target_energy_total = kept_energy;
    field
}

#[test]
fn missing_target_role_energy_is_named_not_folded_to_zero() {
    let problem = problem(
        vec!["embed-like", "attention-like"],
        vec![operator("lora.attn_mlp", 1.0)],
        json!({}),
    );
    let registry = OperatorRegistry::builtin();
    let err = solve(
        &problem,
        &field_without_role("embed"),
        None,
        None,
        &registry,
        &SolveContext {
            run: "test",
            created_at: "2026-10-22T00:00:00Z",
            evidence: vec!["field:test".to_string()],
            thresholds: test_solve_thresholds(),
        },
    )
    .expect_err("缺 embed 能量时必须具名报错，不能折成 0");
    assert!(err.contains("embed-like"), "错误必须点名缺测角色，实际：{err}");
    assert!(err.contains("没有能量读数"), "错误必须说明缺测语义，实际：{err}");
}

#[test]
fn exact_cover_selects_union_and_marks_missing_interaction() {
    let problem = problem(
        vec!["attention-like", "mlp-like", "embed-like"],
        vec![
            operator("lora.attn_mlp", 1.0),
            operator("embed.adapter", 1.0),
        ],
        json!({}),
    );
    let solution = run(&problem, None);
    assert_eq!(
        solution.selection.operators,
        vec!["embed.adapter", "lora.attn_mlp"]
    );
    assert!((solution.selection.coverage - 1.0).abs() < 1e-9);
    assert_eq!(solution.status, CoverStatus::NeedsInteractionMeasurement);
    assert!(solution
        .diagnostics
        .iter()
        .any(|item| item.kind == DiagnosticKind::MissingInteraction));
    assert!(solution
        .missing_measurements
        .iter()
        .any(|item| item.starts_with("delta_delta:")));
}

#[test]
fn budget_excludes_second_operator_and_reports_gap() {
    let problem = problem(
        vec!["attention-like", "mlp-like", "embed-like"],
        vec![
            operator("lora.attn_mlp", 1.0),
            operator("embed.adapter", 1.0),
        ],
        json!({"max_cost": 1.0}),
    );
    let solution = run(&problem, None);
    assert_eq!(solution.selection.operators, vec!["lora.attn_mlp"]);
    assert!((solution.selection.coverage - 2.0 / 3.0).abs() < 1e-9);
    assert_eq!(solution.status, CoverStatus::InsufficientCoverage);
    assert!(solution
        .diagnostics
        .iter()
        .any(|item| item.kind == DiagnosticKind::UncoveredRole && item.subject == "embed-like"));
    assert!(solution
        .diagnostics
        .iter()
        .any(|item| item.kind == DiagnosticKind::BudgetExcluded));
}

#[test]
fn measured_interaction_is_attached_and_negative_delta_delta_flagged() {
    let problem = problem(
        vec!["attention-like", "mlp-like", "embed-like"],
        vec![
            operator("lora.attn_mlp", 1.0),
            operator("embed.adapter", 1.0),
        ],
        json!({}),
    );
    let measurement = measurement(json!({
        "lora": {"delta_ce": {"__overall__": 0.10}},
        "embed": {"delta_ce": {"__overall__": 0.05}},
        "lora_embed": {"delta_ce": {"__overall__": 0.10}}
    }));
    let solution = run(&problem, Some(&measurement));
    let interaction = solution.selection.interaction.expect("interaction");
    assert!((interaction.delta_delta + 0.05).abs() < 1e-9);
    assert_eq!(solution.status, CoverStatus::Pareto);
    assert!(solution
        .diagnostics
        .iter()
        .any(|item| item.kind == DiagnosticKind::SubadditiveCombination));
}

#[test]
fn pareto_front_reports_tradeoff_instead_of_single_winner() {
    let problem = problem(
        vec!["attention-like", "mlp-like", "ssm-like"],
        vec![operator("lora.attn_mlp", 1.0), operator("ssm.adapter", 1.0)],
        json!({}),
    );
    let measurement = measurement(json!({
        "lora": {"delta_ce": {"__overall__": 0.10}},
        "ssm": {"delta_ce": {"__overall__": 0.03}},
        "lora_ssm": {"delta_ce": {"__overall__": 0.12}}
    }));
    let solution = run(&problem, Some(&measurement));
    assert_eq!(
        solution.selection.operators,
        vec!["lora.attn_mlp", "ssm.adapter"]
    );
    assert!((solution.selection.coverage - 1.0).abs() < 1e-9);
    assert!(solution.pareto.len() > 1);
    assert_eq!(solution.status, CoverStatus::Pareto);
}

#[test]
fn single_operator_full_cover_needs_no_interaction() {
    let problem = problem(
        vec!["attention-like", "mlp-like"],
        vec![operator("lora.attn_mlp", 1.0)],
        json!({}),
    );
    let solution = run(&problem, None);
    assert_eq!(solution.selection.operators, vec!["lora.attn_mlp"]);
    assert!(solution.selection.fully_covered);
    assert_eq!(solution.status, CoverStatus::StructurallyCovered);
    assert!(solution.interactions.is_empty());
}

#[test]
fn impossible_budget_returns_empty_selection_instead_of_error() {
    let problem = problem(
        vec!["attention-like"],
        vec![operator("lora.attn_mlp", 1.0)],
        json!({"max_cost": 0.0}),
    );
    let solution = run(&problem, None);
    assert!(solution.selection.operators.is_empty());
    assert_eq!(solution.selection.coverage, 0.0);
    assert_eq!(solution.status, CoverStatus::InsufficientCoverage);
    assert!(solution
        .diagnostics
        .iter()
        .any(|item| item.kind == DiagnosticKind::BudgetExcluded));
}

#[test]
fn support_operator_reports_support_gap_without_role_energy() {
    let problem = problem(
        vec!["attention-like"],
        vec![operator("ngram.table", 1.0)],
        json!({}),
    );
    let profile: crate::profile::CorpusProfile = serde_json::from_value(json!({
            "schema": "atlas.corpus_profile/1",
            "corpus_id": "c",
            "model_id": "m",
            "tokenizer": {"id": "t", "vocab_size": 32},
            "source": {"path": "c", "fingerprint": "fp", "n_chapters_total": 2},
            "split": {
                "train_chapters": 1, "holdout_chapters": 1,
                "train_tokens": 10, "holdout_tokens": 10,
                "train_chars": 10, "holdout_chars": 10, "tokens_per_char": 1.0
            },
            "tokens": {
                "n_unique": 10, "hapax_ratio": 0.0,
                "unigram_entropy_bits": 1.0, "bigram_conditional_entropy_bits": 1.0,
                "holdout_unseen_rate": 0.2, "top_tokens": []
            },
            "ngram": {
                "orders": [1],
                "coverage": {"1": 0.8},
                "self_repeat": {},
                "ceiling": {
                    "order": 1, "smoothing": "test", "nll_per_token": 1.0,
                    "bpc": 1.0, "bootstrap": [0.9, 1.1], "n_tokens": 10
                },
                "holdout_per_chapter_nll": []
            },
            "structure": {"mean_tokens": 10.0, "p50_tokens": 10.0, "p90_tokens": 10.0, "short_ratio": 0.0},
            "fingerprint": "fp"
        }))
        .expect("profile");
    let registry = OperatorRegistry::builtin();
    let solution = solve(
        &problem,
        &field_artifact(),
        Some(&profile),
        None,
        &registry,
        &SolveContext {
            run: "test",
            created_at: "2026-10-22T00:00:00Z",
            evidence: vec![],
            thresholds: test_solve_thresholds(),
        },
    )
    .expect("solution");
    let candidate = &solution.candidates[0];
    assert_eq!(candidate.kind, OperatorKind::Support);
    assert_eq!(candidate.support_reach, Some(0.8));
    assert!(candidate.coverage.is_none());
    assert!(!candidate.selectable);
    assert_eq!(solution.status, CoverStatus::StructurallyExcluded);
    assert!(solution
        .diagnostics
        .iter()
        .any(|item| item.kind == DiagnosticKind::SupportUnreachable));
}

#[test]
fn capacity_is_not_reused_across_requested_rank() {
    let problem = problem(
        vec!["attention-like", "mlp-like"],
        vec![json!({
            "id": "lora.attn_mlp",
            "cost": 1.0,
            "budget": {"rank": 4}
        })],
        json!({}),
    );
    let solution = run(&problem, None);
    let candidate = &solution.candidates[0];
    assert!(candidate.capacity.is_none());
    assert!(candidate
        .missing_measurements
        .contains(&"capacity:lora.attn_mlp@rank4".to_string()));
    assert!(solution
        .diagnostics
        .iter()
        .any(|item| item.kind == DiagnosticKind::CapacityUnmeasured));
}

#[test]
fn invalid_problem_is_rejected() {
    let registry = OperatorRegistry::builtin();
    let mut wrong_schema = problem(
        vec!["attention-like"],
        vec![operator("lora.attn_mlp", 1.0)],
        json!({}),
    );
    wrong_schema.schema = "atlas.other/1".to_string();
    assert!(wrong_schema.validate(&registry).is_err());

    // 未知角色不再被拒绝；只有投影场分母确实不含的桶（head/norm）才拒绝。
    let untrainable_role = problem(
        vec!["norm"],
        vec![operator("lora.attn_mlp", 1.0)],
        json!({}),
    );
    assert!(untrainable_role.validate(&registry).is_err());

    let open_role = problem(
        vec!["moe-expert"],
        vec![operator("lora.attn_mlp", 1.0)],
        json!({}),
    );
    assert!(open_role.validate(&registry).is_ok());

    let bad_operator = problem(
        vec!["attention-like"],
        vec![operator("unknown.op", 1.0)],
        json!({}),
    );
    assert!(bad_operator.validate(&registry).is_err());

    let zero_budget = problem(
        vec!["attention-like"],
        vec![operator("lora.attn_mlp", 1.0)],
        json!({"max_operators": 0}),
    );
    assert!(zero_budget.validate(&registry).is_err());
}

#[test]
fn binding_mismatch_is_rejected() {
    let problem = problem(
        vec!["attention-like"],
        vec![operator("lora.attn_mlp", 1.0)],
        json!({}),
    );
    let registry = OperatorRegistry::builtin();
    let mut other = field_artifact();
    other.corpus.id = "other".to_string();
    let err = solve(
        &problem,
        &other,
        None,
        None,
        &registry,
        &SolveContext {
            run: "test",
            created_at: "2026-10-22T00:00:00Z",
            evidence: vec![],
            thresholds: test_solve_thresholds(),
        },
    )
    .unwrap_err();
    assert!(err.contains("语料"));
}

#[test]
fn external_registry_operator_enters_cover() {
    let problem = problem(
        vec!["attention-like"],
        vec![operator("custom.attn", 1.0)],
        json!({}),
    );
    assert!(problem
        .validate(&OperatorRegistry::builtin())
        .expect_err("未带注册表必须拒绝")
        .contains("未注册"));

    let file: OperatorRegistryFile = serde_json::from_value(json!({
        "schema": crate::verdict::SCHEMA_OPERATOR_REGISTRY,
        "operators": [{
            "id": "custom.attn",
            "kind": "tangent",
            "target_roles": ["attention-like"],
            "measured_rank": 8,
            "evidence": ["atlas.fitness_test/1:custom"]
        }]
    }))
    .expect("registry file");
    let registry = OperatorRegistry::with_external(&file).expect("registry");
    problem.validate(&registry).expect("外部算子应可进入问题");

    let solution = solve(
        &problem,
        &field_artifact(),
        None,
        None,
        &registry,
        &SolveContext {
            run: "test",
            created_at: "2026-10-22T00:00:00Z",
            evidence: vec!["registry:test".to_string()],
            thresholds: test_solve_thresholds(),
        },
    )
    .expect("solution");
    assert_eq!(solution.selection.operators, vec!["custom.attn"]);
    assert_eq!(solution.status, CoverStatus::StructurallyCovered);
    assert!(solution.evidence.contains(&"registry:test".to_string()));
}
