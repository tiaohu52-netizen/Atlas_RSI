//! M 系列研发线的组件链。
//!
//! 在这之前，`prescribe audit` / `verdict` / `screen` / `ideal` 只有 CLI 子命令，
//! `component compose` 对它们回「operation is not in the current catalog」——和编一个
//! 不存在的名字一样。**CLI 存在不等于可组合**：组合用的是注册 surface，不是命令表。
//!
//! 这里锁的是：`prescribe.verdict` 已经是注册 operation，能用 `component compose`
//! 拼进组合 DAG，并且判定结论与直接调内核一致。

use atlas_assembly::*;
use serde_json::{json, Value};
use std::collections::BTreeMap;

/// 一份最小但合法的投影场：embed 占 95%，LoRA 结构上够不着。
fn field_probe() -> Value {
    json!({
        "schema": "atlas.field.probe/1",
        "model": {"id": "hf:/tmp/model"},
        "corpus": {"id": "/tmp/corpus.json"},
        // 总能量 = Σ target_rms_weight² × weight_numel = 90.25 + 9 + 4。
        "summary": {"target_energy_total": 103.25, "reachable_energy_frac": 0.0},
        "field": {"null": "random rank-8 capture"},
        "modules": [
            {"module": "m.embed", "role": "embed", "weight_numel": 100.0,
             "target_rms_weight": 0.95, "reach_lora": 0,
             "best_capture_r": 0.95, "random_capture_r": 0.03, "cos_response_path": 0.1},
            {"module": "m.attn", "role": "attn", "weight_numel": 100.0,
             "target_rms_weight": 0.3, "reach_lora": 1,
             "best_capture_r": 0.95, "random_capture_r": 0.03, "cos_response_path": 0.4},
            {"module": "m.mlp", "role": "mlp", "weight_numel": 100.0,
             "target_rms_weight": 0.2, "reach_lora": 1,
             "best_capture_r": 0.95, "random_capture_r": 0.03, "cos_response_path": 0.3},
        ],
    })
}

/// 一份带一条外部算子的注册表（内建四项仍在）。
fn registry() -> Value {
    json!({
        "schema": "atlas.operator_registry/1",
        "operators": [
            {"id": "embed.lora", "kind": "tangent", "target_roles": ["embed"],
             "measured_rank": 8, "evidence": ["GPT-2 场与 Qwen2.5 embed 测量"]},
        ],
    })
}

fn thresholds() -> Value {
    json!({
        "struct_floor": 0.95, "role_floor": 0.3, "capacity_floor": 0.85,
        "capacity_null_gap": 0.05, "path_conflict_floor": -0.2, "support_floor": 0.5,
    })
}

fn verdict_step(operator: &str) -> CompositionStep {
    let mut inputs = BTreeMap::new();
    inputs.insert("field".into(), inline("atlas.field.probe/1", field_probe()));
    inputs.insert("registry".into(), inline("atlas.operator_registry/1", registry()));
    inputs.insert("operator".into(), inline("atlas.value.string/1", json!(operator)));
    for (name, value) in [
        ("struct_floor", 0.95),
        ("role_floor", 0.3),
        ("capacity_floor", 0.85),
        ("capacity_null_gap", 0.05),
        ("path_conflict_floor", -0.2),
        ("support_floor", 0.5),
    ] {
        inputs.insert(name.into(), inline("atlas.value.number/1", json!(value)));
    }
    inputs.insert("run".into(), inline("atlas.value.string/1", json!("r0")));
    inputs.insert("created_at".into(), inline("atlas.value.string/1", json!("2026-11-06")));
    CompositionStep { id: "judge".into(), operation: "prescribe.verdict".into(), inputs }
}

fn compose_verdict(operator: &str) -> CompositionResult {
    compose(
        &Catalog::discover(),
        None,
        &Composition {
            schema: "atlas.assembly.composition/1".into(),
            id: "m_series.verdict".into(),
            inputs: BTreeMap::new(),
            steps: vec![verdict_step(operator)],
            outputs: vec!["judge".into()],
        },
    )
}

#[test]
fn prescribe_verdict_is_a_registered_operation() {
    let catalog = Catalog::discover();
    let operation = catalog
        .operation("prescribe.verdict")
        .expect("prescribe.verdict 必须注册，否则 M 系列链条拼不起来");
    assert_eq!(operation.output.schema, "atlas.verdict/1");
    // 语料画像是可选的：没有它 n-gram 支撑只能 needs_probe，而不是整条边不存在。
    let profile = operation
        .inputs
        .iter()
        .find(|port| port.name == "profile")
        .expect("verdict 要有 profile 入口");
    assert!(!profile.required, "画像缺失是缺测，不是必填");
}

#[test]
fn the_m_series_verdict_step_composes_and_judges() {
    let result = compose_verdict("lora.attn_mlp");
    assert!(result.complete, "{:#?}", result.steps);
    let verdict = result.outputs.get("judge").expect("判定要留在组合输出里");
    assert_eq!(verdict.schema, "atlas.verdict/1");
    assert_eq!(verdict.value["verdict"], "structurally_excluded");
    // 结构排除的理由必须点名是哪个角色、多大缺口，不能只给一个状态字。
    let gaps = verdict.value["coverage"]["gaps"].as_object().expect("缺口逐角色");
    // 可达能量 = attn 9 + mlp 4 = 13，总量 103.25 ⇒ 覆盖 0.126，embed 缺口 0.874。
    let embed_gap = gaps["embed"].as_f64().expect("embed 缺口是数");
    assert!((embed_gap - 0.874).abs() < 1e-3, "{:#?}", gaps);
    let coverage = verdict.value["coverage"]["value"].as_f64().expect("覆盖是数");
    assert!((coverage - 0.126).abs() < 1e-3, "{:#?}", verdict.value);
    assert_eq!(verdict.value["coverage"]["basis"], "structural_only");
}

#[test]
fn an_unregistered_operator_is_refused_not_guessed() {
    let result = compose_verdict("embed.lora.unregistered");
    assert!(!result.complete, "未注册算子必须拒收，不能按名字猜一个");
    let issues = &result.steps[0].result.issues;
    assert!(
        issues.iter().any(|issue| issue.message.contains("未注册")),
        "{:#?}",
        issues
    );
}

#[test]
fn prescribe_audit_is_registered_with_the_trajectory_contract() {
    let catalog = Catalog::discover();
    let operation = catalog
        .operation("prescribe.audit")
        .expect("prescribe.audit 必须注册：它是 M2 的核心出口，也是 prescribe.variance 的上游");
    assert_eq!(operation.output.schema, "atlas.audit/1");
    // 审计的输入就是 M2 那条链的产物；缺一样就该 needs_input，而不是猜。
    for expected in [
        "ideal_traj",
        "trace",
        "probe",
        "stream",
        "probe_digest",
        "bootstrap_resamples",
        "nll_tolerance",
        "base_gap_tolerance",
        "created_at",
    ] {
        assert!(
            operation.inputs.iter().any(|port| port.name == expected),
            "audit 缺输入 {expected}"
        );
    }
    let ideal = operation
        .inputs
        .iter()
        .find(|port| port.name == "ideal")
        .expect("audit 要有 ideal 入口");
    assert!(!ideal.required, "没有理想模型时审计仍要能跑（分母缺失如实记）");
}

#[test]
fn audit_step_without_inputs_reports_needs_input_not_a_guess() {
    let result = compose(
        &Catalog::discover(),
        None,
        &Composition {
            schema: "atlas.assembly.composition/1".into(),
            id: "m_series.audit_unbound".into(),
            inputs: BTreeMap::new(),
            steps: vec![CompositionStep {
                id: "audit".into(),
                operation: "prescribe.audit".into(),
                inputs: BTreeMap::new(),
            }],
            outputs: vec!["audit".into()],
        },
    );
    assert!(!result.complete, "缺输入的组合必须停在 needs_input，不能产出审计");
    assert!(
        result.steps[0].result.issues.iter().any(|issue| {
            issue.code == "needs_input" && issue.path == "ideal_traj"
        }),
        "{:#?}",
        result.steps[0].result.issues
    );
}

/// 与 `atlas-prescribe` 的理想模型单测同一口径的最小探针（个位数 token，边界清楚）。
fn probe_json() -> Value {
    json!({
        "schema": "atlas.probe/1",
        "model": {"id": "m", "family": "gpt2", "n_params": 8, "n_layers": 1,
                  "vocab_size": 8, "weight_hash": "wh", "declaration_hash": "dh",
                  "targetable_roles": ["mlp-like"]},
        "corpus": {"id": "c", "path": "c.json", "fingerprint": "fp", "stream": "s.bin",
                   "stream_sha256": "hash", "n_chapters": 2, "n_chapters_total": 2,
                   "train_chapters": 1, "holdout_chapters": 1, "seq_len": 16,
                   "train_tokens": 3, "holdout_tokens": 2, "train_chars": 6,
                   "holdout_chars": 4, "tokens_per_char": 0.5},
        "eval": {"baseline_nll": 3.0, "baseline_bpc": 2.164, "baseline_hit": 0.0,
                 "n_tokens": 1, "aggregation": "macro_by_chapter",
                 "per_chapter": [{"nll": 3.0, "hit": 0.0, "n_tokens": 1, "n_chars": 4}],
                 "holdout_hits": "0"},
        "gradient": {"n_batches": 1, "rank": 8, "null_seeds": 2, "total_norm": 1.0, "snr": 1.0,
                     "role_energy": {"mlp-like": 1.0}, "layers": [], "modules": [],
                     "linearized_gain": {"value": 0.5, "interval": [0.4, 0.6]},
                     "full_gain": {"value": 0.7, "interval": [0.6, 0.8]},
                     "null_gain": {"value": 0.0, "interval": [0.0, 0.0]}},
        "tokenizer": {"id": "tok"},
        "created_at": "2026-10-22T00:00:00+08:00",
        "script": "test",
    })
}

fn stream_json() -> Value {
    json!({
        "schema": "atlas.token_stream/1",
        "vocab_size": 8,
        "chapters": [[1, 2, 1], [1, 2]],
        "sha256": "hash",
        "n_bytes": 0,
    })
}

#[test]
fn the_m_series_ideal_step_composes_from_a_probe() {
    let request = json!({
        "schema": "atlas.ideal_request/1",
        "probe": probe_json(),
        "order": 2,
        "bootstrap_resamples": 16,
        "created_at": "2026-11-06T00:00:00+08:00",
    });
    let mut inputs = BTreeMap::new();
    inputs.insert("request".into(), inline("atlas.ideal_request/1", request));
    inputs.insert("stream".into(), inline("atlas.token_stream/1", stream_json()));
    let result = compose(
        &Catalog::discover(),
        None,
        &Composition {
            schema: "atlas.assembly.composition/1".into(),
            id: "m_series.ideal".into(),
            inputs: BTreeMap::new(),
            steps: vec![CompositionStep {
                id: "ideal".into(),
                operation: "prescribe.ideal".into(),
                inputs,
            }],
            outputs: vec!["ideal".into()],
        },
    );
    assert!(result.complete, "{:#?}", result.steps);
    let ideal = result.outputs.get("ideal").expect("理想模型要留在组合输出里");
    assert_eq!(ideal.schema, "atlas.ideal/1");
    // 零训练构造真的算出了 n-gram 绝对上限，不是空壳。
    let nll = ideal.value["absolute"]["nll_per_token"].as_f64().expect("绝对上限 NLL");
    assert!(nll.is_finite() && nll > 0.0, "{:#?}", ideal.value);
}

#[test]
fn ideal_request_rejects_a_missing_identity_source() {
    // 二选一是身份事实：两侧都不给就没有任何可核对的身份，不能按默认值猜一个。
    let neither = json!({"order": 2, "bootstrap_resamples": 16, "created_at": "t"});
    let parsed: atlas_prescribe::ideal::IdealRequest =
        serde_json::from_value(neither).expect("能解析");
    let error = parsed.resolve().expect_err("两侧都不给必须拒收");
    assert!(error.contains("二选一"), "{error}");
}

#[test]
fn ideal_request_rejects_a_zero_order_or_zero_resample() {
    for (order, resamples) in [(0, 16), (2, 0)] {
        let request = json!({"probe": probe_json(), "order": order,
                             "bootstrap_resamples": resamples, "created_at": "t"});
        let parsed: atlas_prescribe::ideal::IdealRequest =
            serde_json::from_value(request).expect("能解析");
        assert!(parsed.resolve().is_err(), "order/resamples 必须为正");
    }
}

#[test]
fn the_m_series_ideal_traj_step_composes_from_a_probe() {
    let request = json!({
        "schema": "atlas.ideal_traj_request/1",
        "probe": probe_json(),
        "order": 3,
        "threshold": 0.1,
        "cap": 8,
        "min_separation": 0.2,
        "bootstrap_resamples": 16,
        "created_at": "2026-11-06T00:00:00+08:00",
    });
    let mut inputs = BTreeMap::new();
    inputs.insert("request".into(), inline("atlas.ideal_traj_request/1", request));
    inputs.insert("stream".into(), inline("atlas.token_stream/1", stream_json()));
    let result = compose(
        &Catalog::discover(),
        None,
        &Composition {
            schema: "atlas.assembly.composition/1".into(),
            id: "m_series.ideal_traj".into(),
            inputs: BTreeMap::new(),
            steps: vec![CompositionStep {
                id: "traj".into(),
                operation: "prescribe.ideal_traj".into(),
                inputs,
            }],
            outputs: vec!["traj".into()],
        },
    );
    assert!(result.complete, "{:#?}", result.steps);
    let traj = result.outputs.get("traj").expect("理想轨迹要留在组合输出里");
    assert_eq!(traj.schema, "atlas.ideal_traj/1");
    assert_eq!(traj.value["schema"], "atlas.ideal_traj/1");
    // 有 probe 时 R0 是真实读数（source=probe_holdout_hits），不是空壳。
    let rungs = traj.value["rungs"].as_array().expect("档位逐条落盘");
    let r0 = rungs
        .iter()
        .find(|rung| rung["rung"] == "R0")
        .expect("R0 档位要在");
    // 没有 top-k 命中位时 R0 退回 top-1，如实标 proxy（不冒充集合命中）。
    assert_eq!(r0["status"], "proxy", "{:#?}", r0);
    assert_eq!(r0["source"], "probe_holdout_hits", "{:#?}", r0);
}

#[test]
fn ideal_traj_request_rejects_a_bad_parameter_range() {
    for (order, threshold, cap) in [(0, 0.1, 8), (5, 0.1, 8), (3, 0.0, 8), (3, 0.1, 0)] {
        let request = json!({"probe": probe_json(), "order": order, "threshold": threshold,
                             "cap": cap, "min_separation": 0.2,
                             "bootstrap_resamples": 16, "created_at": "t"});
        let parsed: atlas_prescribe::ideal_traj::IdealTrajRequest =
            serde_json::from_value(request).expect("能解析");
        assert!(parsed.resolve().is_err(), "order/threshold/cap 必须在口径内");
    }
}

#[test]
fn ideal_traj_request_requires_a_complete_hand_filled_identity() {
    // 手填模式缺一项就拒收：身份不能靠默认值补。
    let request = json!({"model_id": "m", "order": 3, "threshold": 0.1, "cap": 8,
                         "min_separation": 0.2, "bootstrap_resamples": 16, "created_at": "t"});
    let parsed: atlas_prescribe::ideal_traj::IdealTrajRequest =
        serde_json::from_value(request).expect("能解析");
    let error = parsed.resolve().expect_err("手填缺项必须拒收");
    assert!(error.contains("weight_hash"), "{error}");
}

#[test]
fn the_m_series_profile_step_composes_from_a_probe() {
    let request = json!({
        "schema": "atlas.profile_request/1",
        "probe": probe_json(),
        "ngram_order": 2,
        "bootstrap_resamples": 16,
    });
    let mut inputs = BTreeMap::new();
    inputs.insert("request".into(), inline("atlas.profile_request/1", request));
    inputs.insert("stream".into(), inline("atlas.token_stream/1", stream_json()));
    let result = compose(
        &Catalog::discover(),
        None,
        &Composition {
            schema: "atlas.assembly.composition/1".into(),
            id: "m_series.profile".into(),
            inputs: BTreeMap::new(),
            steps: vec![CompositionStep {
                id: "profile".into(),
                operation: "prescribe.profile".into(),
                inputs,
            }],
            outputs: vec!["profile".into()],
        },
    );
    assert!(result.complete, "{:#?}", result.steps);
    let profile = result.outputs.get("profile").expect("画像要留在组合输出里");
    assert_eq!(profile.schema, "atlas.corpus_profile/1");
    // 切分与 token 数来自探针与流，不是编的。
    assert_eq!(profile.value["corpus_id"], "c");
    assert_eq!(profile.value["split"]["train_tokens"], 3);
    assert_eq!(profile.value["split"]["holdout_tokens"], 2);
}

#[test]
fn profile_then_screen_composes_into_one_m_series_chain() {
    // 真链条：探针 + 流 → 画像 → 处方。两步都在组合里，画像靠 step 绑定传递。
    let profile_request = json!({
        "schema": "atlas.profile_request/1",
        "probe": probe_json(),
        "ngram_order": 2,
        "bootstrap_resamples": 16,
    });
    let screen_request = json!({
        "schema": "atlas.screen_request/1",
        "target_rungs": ["R0"],
        "reachability_floor": 0.0,
        "vram_gib": 16.0,
        "minutes": 60.0,
        "created_at": "2026-11-06T00:00:00+08:00",
        "receipts": [],
    });
    let mut profile_inputs = BTreeMap::new();
    profile_inputs.insert("request".into(), inline("atlas.profile_request/1", profile_request));
    profile_inputs.insert("stream".into(), inline("atlas.token_stream/1", stream_json()));
    let mut screen_inputs = BTreeMap::new();
    screen_inputs.insert("request".into(), inline("atlas.screen_request/1", screen_request));
    screen_inputs.insert("probe".into(), inline("atlas.probe/1", probe_json()));
    screen_inputs.insert(
        "profile".into(),
        InputValue::Step {
            step: "profile".into(),
            pointer: String::new(),
            schema: "atlas.corpus_profile/1".into(),
        },
    );
    let result = compose(
        &Catalog::discover(),
        None,
        &Composition {
            schema: "atlas.assembly.composition/1".into(),
            id: "m_series.profile_to_screen".into(),
            inputs: BTreeMap::new(),
            steps: vec![
                CompositionStep {
                    id: "profile".into(),
                    operation: "prescribe.profile".into(),
                    inputs: profile_inputs,
                },
                CompositionStep {
                    id: "screen".into(),
                    operation: "prescribe.screen".into(),
                    inputs: screen_inputs,
                },
            ],
            outputs: vec!["screen".into()],
        },
    );
    assert!(result.complete, "{:#?}", result.steps);
    let plan = result.outputs.get("screen").expect("处方要留在组合输出里");
    assert_eq!(plan.schema, "atlas.training_plan/1");
    // 五闸门跑完：处方要么给推荐，要么明说 no_recommendation + 理由，不静默回退。
    let recommendation = &plan.value["recommendation"];
    assert!(
        recommendation["method"].is_string() || recommendation["why"].is_array(),
        "{:#?}",
        recommendation
    );
}

/// `atlas prescribe` 的 14 个子命令 → 注册 operation 的对照。
/// 这条锁的是「M 系列链条整体可组合」，而不是某个名字的分派。
#[test]
fn every_prescribe_subcommand_has_a_registered_operation() {
    let catalog = Catalog::discover();
    // (CLI 子命令, 注册 operation id)
    let expected = [
        ("profile", "prescribe.profile"),
        ("ideal", "prescribe.ideal"),
        ("ideal-traj", "prescribe.ideal_traj"),
        ("audit", "prescribe.audit"),
        ("screen", "prescribe.screen"),
        ("calibrate", "prescribe.calibrate"),
        ("verdict", "prescribe.verdict"),
        ("variance", "prescribe.variance"),
        ("fitness", "prescribe.fitness"),
        ("null-band", "prescribe.null_band"),
        ("projection-problem", "prescribe.projection"),
        ("fusion", "prescribe.fusion"),
        ("coupling", "prescribe.coupling"),
        ("coupling-route", "prescribe.coupling_route"),
    ];
    for (subcommand, operation) in expected {
        assert!(
            catalog.operation(operation).is_some(),
            "CLI 子命令 `{subcommand}` 没有对应的注册 operation {operation}：M 系列链条会在这里断掉"
        );
    }
}

#[test]
fn fusion_is_registered_with_the_planning_contract() {
    let catalog = Catalog::discover();
    let operation = catalog.operation("prescribe.fusion").expect("fusion 必须注册");
    assert_eq!(operation.output.schema, "atlas.fusion.plan/1");
    for expected in ["small", "big", "cka", "thresholds", "created_at"] {
        assert!(
            operation.inputs.iter().any(|port| port.name == expected),
            "fusion 缺输入 {expected}"
        );
    }
}

#[test]
fn calibration_request_requires_a_probe_and_profile_for_every_cell() {
    // 有 run 没有格子：不能按 0 个观测拟合，必须点名缺哪个格子。
    let request = json!({
        "schema": "atlas.calibration_request/1",
        "runs": [{"model": "m", "corpus": "c", "gain_nll": 0.1}],
        "cells": [],
        "seed_spread_p90_nll": 0.05,
        "lambda": 0.1,
        "created_at": "2026-11-06T00:00:00+08:00",
    });
    let parsed: atlas_prescribe::calibrate::CalibrationRequest =
        serde_json::from_value(request).expect("能解析");
    let error = parsed.observations().expect_err("缺格子必须拒收");
    assert!(error.contains("m__c"), "{error}");
}

#[test]
fn calibration_request_rejects_a_nonpositive_lambda() {
    let request = json!({
        "schema": "atlas.calibration_request/1",
        "runs": [], "cells": [],
        "seed_spread_p90_nll": 0.05, "lambda": 0.0,
        "created_at": "2026-11-06T00:00:00+08:00",
    });
    let parsed: atlas_prescribe::calibrate::CalibrationRequest =
        serde_json::from_value(request).expect("能解析");
    assert!(parsed.observations().is_err(), "lambda 必须为正");
}

#[test]
fn coupling_route_params_reject_zero_keep_and_a_bad_ceiling() {
    use atlas_prescribe::coupling::validate_route_params;
    assert!(validate_route_params(0, None).is_err(), "keep 必须 > 0");
    assert!(validate_route_params(3, Some(-1.0)).is_err(), "幅度上限必须是正的有限数");
    assert!(validate_route_params(3, Some(0.0)).is_err(), "幅度上限为 0 等于设了一个永远挡住的门");
    assert!(validate_route_params(3, Some(f64::NAN)).is_err(), "幅度上限不能是 NaN");
    assert!(validate_route_params(3, None).is_ok(), "不设门是允许的");
}

#[test]
fn the_four_new_steps_report_needs_input_without_their_request() {
    for operation in [
        "prescribe.null_band",
        "prescribe.fusion",
        "prescribe.coupling_route",
        "prescribe.calibrate",
    ] {
        let result = compose(
            &Catalog::discover(),
            None,
            &Composition {
                schema: "atlas.assembly.composition/1".into(),
                id: format!("m_series.unbound.{operation}"),
                inputs: BTreeMap::new(),
                steps: vec![CompositionStep {
                    id: "step".into(),
                    operation: operation.into(),
                    inputs: BTreeMap::new(),
                }],
                outputs: vec!["step".into()],
            },
        );
        assert!(!result.complete, "{operation} 缺输入必须停在 needs_input");
        assert!(
            result.steps[0]
                .result
                .issues
                .iter()
                .any(|issue| issue.code == "needs_input"),
            "{operation}: {:#?}",
            result.steps[0].result.issues
        );
    }
}
