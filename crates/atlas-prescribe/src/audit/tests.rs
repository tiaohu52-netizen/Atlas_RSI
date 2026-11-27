//! `atlas.audit/1` 与 `atlas.traj_trace/1` 的单元测试。
//!
//! 覆盖三件事：输入轨迹的自洽校验、动力学读数的算术、分层读数的口径。
//! 真实数据链路由 `atlas prescribe audit` 的产物与 `atlas check` 覆盖。

use super::trace::{
    content_digest as trace_digest, validate as validate_trace, TraceBindings, TraceChapter,
    TraceMeta, TraceRun, TraceStep, TrajectoryTrace,
};
use super::types::{
    content_digest, AuditArtifact, AuditBindings, AuditFork, AuditHonesty, AuditManifest,
    AuditMeta, AuditNormalizer, AuditRegionShift, AuditSaturation, AuditStep, StepRung,
};
use super::{dynamics, layers};
use crate::ideal_traj::acceptable::PositionSupport;
use std::collections::BTreeMap;

fn chapter(nll: f64, hit: f64, n_tokens: u64) -> TraceChapter {
    TraceChapter { nll, hit, n_tokens }
}

fn trace_step(step: u64, entropy: Vec<f64>) -> TraceStep {
    TraceStep {
        step,
        nll: 3.0,
        hit: 0.75,
        per_chapter: vec![chapter(2.0, 1.0, 2), chapter(4.0, 0.5, 2)],
        hit_bits: "1101".to_string(),
        hit_bits_at_k: None,
        entropy_bits: entropy,
        nll_per_position: vec![2.0, 2.0, 4.0, 4.0],
        train_loss: if step == 0 { None } else { Some(2.5) },
    }
}

fn trace_fixture() -> TrajectoryTrace {
    TrajectoryTrace {
        schema: super::trace::SCHEMA_TRAJ_TRACE.to_string(),
        meta: TraceMeta {
            created_at: "2026-10-22T00:00:00+08:00".to_string(),
            construction: "training_trace".to_string(),
            atlas_version: "test".to_string(),
        },
        bindings: TraceBindings {
            model_id: "gpt2".to_string(),
            weight_hash: "sha256:weights".to_string(),
            corpus_id: "en_general".to_string(),
            stream_sha256: "sha256:stream".to_string(),
            probe_sha256: "sha256:probe".to_string(),
            train_chapters: 2,
            holdout_chapters: 2,
            n_positions: 4,
            vocab_size: 100,
        },
        run: TraceRun {
            method: "delta_lora".to_string(),
            steps: 20,
            eval_every: 10,
            seed: 0,
            rank: Some(8),
            lr: Some(1e-3),
            best_step: Some(10),
            note: String::new(),
        },
        steps: vec![
            trace_step(0, vec![0.1, 0.2, 0.3, 0.4]),
            trace_step(10, vec![0.1, 0.2, 0.3, 0.4]),
        ],
    }
}

#[test]
fn trace_accepts_consistent_measurement() {
    validate_trace(&trace_fixture()).expect("合法轨迹必须通过自校验");
}

#[test]
fn trace_rejects_non_multiple_step() {
    let mut trace = trace_fixture();
    trace.steps[1].step = 5;
    let error = validate_trace(&trace).expect_err("非 eval_every 整数倍必须拒绝");
    assert!(error.contains("整数倍"), "{error}");
}

#[test]
fn trace_rejects_chapter_aggregate_mismatch() {
    let mut trace = trace_fixture();
    trace.steps[1].hit_bits = "1100".to_string();
    let error = validate_trace(&trace).expect_err("命中位与逐章读数不一致必须拒绝");
    assert!(error.contains("命中位"), "{error}");
}

#[test]
fn trace_rejects_token_count_mismatch() {
    let mut trace = trace_fixture();
    trace.steps[0].per_chapter[0].n_tokens = 3;
    let error = validate_trace(&trace).expect_err("逐章 token 总数必须等于 n_positions");
    assert!(error.contains("n_positions"), "{error}");
}

#[test]
fn trace_digest_ignores_created_at_and_survives_roundtrip() {
    let trace = trace_fixture();
    let first = trace_digest(&trace);
    let mut changed = trace.clone();
    changed.meta.created_at = "2026-10-23T00:00:00+08:00".to_string();
    assert_eq!(first, trace_digest(&changed));
    let bytes = serde_json::to_vec(&trace).expect("轨迹必须可序列化");
    let back: TrajectoryTrace = serde_json::from_slice(&bytes).expect("轨迹必须可反序列化");
    assert_eq!(first, trace_digest(&back));
}

fn audit_step(step: u64, rho_model: Option<f64>, rungs: [(&str, f64, f64); 3]) -> AuditStep {
    AuditStep {
        step,
        nll: 3.0,
        hit: 0.3,
        rho_model,
        rungs: rungs
            .iter()
            .map(|(rung, reading, rho)| StepRung {
                rung: (*rung).to_string(),
                reading: Some(*reading),
                distance: Some(1.0 - *reading),
                rho: Some(*rho),
                bootstrap: None,
            })
            .collect(),
        delta_distance: BTreeMap::new(),
        sign: BTreeMap::new(),
        kappa: BTreeMap::new(),
        mixed_sign: false,
    }
}

fn active() -> Vec<String> {
    vec!["R0".to_string(), "R2".to_string(), "R5".to_string()]
}

#[test]
fn dynamics_marks_first_mixed_sign_as_fork() {
    let mut steps = vec![
        audit_step(
            0,
            Some(0.0),
            [("R0", 0.30, 0.0), ("R2", 0.03, 0.0), ("R5", 0.13, 0.0)],
        ),
        audit_step(
            10,
            Some(0.2),
            [
                ("R0", 0.3518, 0.074),
                ("R2", 0.028, -0.0021),
                ("R5", 0.0911, -0.0447),
            ],
        ),
    ];
    dynamics::annotate(&mut steps, &active());

    let step = &steps[1];
    assert_eq!(step.sign.get("R0"), Some(&Some(-1)));
    assert_eq!(step.sign.get("R2"), Some(&Some(1)));
    assert_eq!(step.sign.get("R5"), Some(&Some(1)));
    assert!(step.mixed_sign);
    let kappa = step.kappa.get("R0").copied().flatten().expect("应可计算 κ");
    assert!((kappa - 0.37).abs() < 1e-12, "κ={kappa}");

    let fork = dynamics::fork(&steps);
    assert!(fork.detected);
    assert_eq!(fork.step, Some(10));
    assert_eq!(fork.positive, vec!["R0".to_string()]);
    assert_eq!(fork.negative, vec!["R2".to_string(), "R5".to_string()]);
}

#[test]
fn dynamics_without_opposite_signs_has_no_fork() {
    let mut steps = vec![
        audit_step(
            0,
            Some(0.0),
            [("R0", 0.30, 0.0), ("R2", 0.03, 0.0), ("R5", 0.13, 0.0)],
        ),
        audit_step(
            10,
            Some(0.2),
            [
                ("R0", 0.3518, 0.074),
                ("R2", 0.0347, 0.0023),
                ("R5", 0.1302, 0.0002),
            ],
        ),
    ];
    dynamics::annotate(&mut steps, &active());
    assert!(!steps[1].mixed_sign);
    assert!(!dynamics::fork(&steps).detected);
}

#[test]
fn saturation_reports_coarse_to_fine_order() {
    let mut steps = vec![
        audit_step(
            0,
            Some(0.0),
            [("R0", 0.30, 0.0), ("R2", 0.03, 0.0), ("R5", 0.13, 0.0)],
        ),
        audit_step(
            10,
            Some(0.2),
            [("R0", 0.58, 0.40), ("R2", 0.61, 0.60), ("R5", 0.13, 0.0)],
        ),
        audit_step(
            20,
            Some(0.4),
            [("R0", 0.79, 0.70), ("R2", 0.66, 0.65), ("R5", 0.13, 0.0)],
        ),
    ];
    dynamics::annotate(&mut steps, &active());
    let saturation = dynamics::saturation(&steps, &active());
    assert_eq!(saturation.order, "coarse_to_fine");
    let r0 = saturation
        .by_rung
        .iter()
        .find(|entry| entry.rung == "R0")
        .expect("R0 必须存在");
    assert_eq!(r0.half_step, Some(20));
    let r2 = saturation
        .by_rung
        .iter()
        .find(|entry| entry.rung == "R2")
        .expect("R2 必须存在");
    assert_eq!(r2.half_step, Some(10));
}

#[test]
fn saturation_is_insufficient_when_no_rung_reaches_half() {
    let mut steps = vec![
        audit_step(
            0,
            Some(0.0),
            [("R0", 0.30, 0.0), ("R2", 0.03, 0.0), ("R5", 0.13, 0.0)],
        ),
        audit_step(
            10,
            Some(0.2),
            [
                ("R0", 0.32, 0.08),
                ("R2", 0.031, 0.002),
                ("R5", 0.12, -0.04),
            ],
        ),
    ];
    dynamics::annotate(&mut steps, &active());
    let saturation = dynamics::saturation(&steps, &active());
    assert_eq!(saturation.order, "insufficient");
    assert!(saturation
        .by_rung
        .iter()
        .all(|entry| entry.half_step.is_none()));
}

fn row(chapter: usize, position: usize, token_count: u64) -> PositionSupport {
    PositionSupport {
        chapter,
        position,
        token: 1,
        token_count,
        context_order: 0,
        context_supported: false,
        set_size: 1,
    }
}

#[test]
fn layers_cover_all_positions_and_leave_empty_bins_null() {
    let trace = trace_fixture();
    let rows = vec![row(0, 1, 0), row(0, 2, 1), row(1, 70, 3), row(1, 100, 10)];
    let (series, region) = layers::build(&rows, &trace);
    assert_eq!(series.len(), 4);
    assert_eq!(series[0].stratum, "entropy_quartile");
    assert_eq!(series[0].membership, "fixed_t0");
    assert_eq!(series[0].steps.len(), trace.steps.len());
    for step in &series[0].steps {
        let total: u64 = step.bins.iter().map(|bin| bin.n_positions).sum();
        assert_eq!(total, rows.len() as u64, "四分位必须覆盖所有位置");
    }

    let frequency = &series[2];
    let counts: Vec<u64> = frequency.steps[0]
        .bins
        .iter()
        .map(|bin| bin.n_positions)
        .collect();
    assert_eq!(counts, vec![1, 1, 1, 0, 1]);
    let empty = &frequency.steps[0].bins[3];
    assert!(empty.nll.is_none());
    assert!(empty.top1_hit.is_none());

    assert_eq!(region.fixed_high_entropy_positions, 1);
    assert_eq!(region.overlap, 1);
    assert_eq!(region.jaccard, Some(1.0));
}

#[test]
fn region_shift_detects_moved_high_entropy_set() {
    let mut trace = trace_fixture();
    trace.steps[1].entropy_bits = vec![0.4, 0.3, 0.2, 0.1];
    let rows = vec![row(0, 1, 5), row(0, 2, 5), row(1, 70, 5), row(1, 100, 5)];
    let (_, region) = layers::build(&rows, &trace);
    assert_eq!(region.fixed_high_entropy_positions, 1);
    assert_eq!(region.final_high_entropy_positions, 1);
    assert_eq!(region.overlap, 0);
    assert_eq!(region.jaccard, Some(0.0));
}

fn audit_fixture() -> AuditArtifact {
    AuditArtifact {
        schema: super::types::SCHEMA_AUDIT.to_string(),
        meta: AuditMeta {
            created_at: "2026-10-22T00:00:00+08:00".to_string(),
            construction: "read_only_audit".to_string(),
            atlas_version: "test".to_string(),
        },
        bindings: AuditBindings {
            ideal_traj_digest: "sha256:ideal_traj".to_string(),
            trace_digest: "sha256:trace".to_string(),
            probe_digest: "sha256:probe".to_string(),
            ideal_digest: None,
            model_id: "gpt2".to_string(),
            weight_hash: "sha256:weights".to_string(),
            corpus_id: "en_general".to_string(),
            stream_sha256: "sha256:stream".to_string(),
            holdout_chapters: 2,
            n_positions: 4,
        },
        normalizer: AuditNormalizer {
            source: "class".to_string(),
            l0_nll: Some(3.9),
            l_star_nll: Some(3.84),
            denominator: Some(0.06),
            status: "usable".to_string(),
            first_exceeded_step: None,
            max_rho_model: Some(0.8),
            note: String::new(),
        },
        rungs: Vec::new(),
        steps: Vec::new(),
        fork: AuditFork {
            detected: false,
            step: None,
            positive: Vec::new(),
            negative: Vec::new(),
            note: String::new(),
        },
        saturation: AuditSaturation {
            by_rung: Vec::new(),
            order: "insufficient".to_string(),
            note: String::new(),
        },
        layers: Vec::new(),
        region_shift: AuditRegionShift {
            fixed_high_entropy_positions: 0,
            final_high_entropy_positions: 0,
            overlap: 0,
            jaccard: None,
            note: String::new(),
        },
        honesty: AuditHonesty {
            evidence_level: "test".to_string(),
            missing_measurements: Vec::new(),
            assumptions: Vec::new(),
            limitations: Vec::new(),
        },
        manifest: AuditManifest {
            trace_steps: 0,
            rungs_in_dynamics: Vec::new(),
            static_rungs: Vec::new(),
            missing_rungs: Vec::new(),
            bootstrap_resamples: 0,
            bootstrap_seed: 0,
            nll_tolerance: 1e-2,
            base_gap_tolerance: 0.03,
            recomputable: true,
        },
        digest: String::new(),
    }
}

#[test]
fn audit_digest_ignores_created_at_and_detects_content_change() {
    let artifact = audit_fixture();
    let first = content_digest(&artifact);
    let mut changed = artifact.clone();
    changed.meta.created_at = "2026-10-23T00:00:00+08:00".to_string();
    assert_eq!(first, content_digest(&changed));

    changed.normalizer.status = "exceeded".to_string();
    changed.normalizer.first_exceeded_step = Some(20);
    assert_ne!(first, content_digest(&changed));
}
