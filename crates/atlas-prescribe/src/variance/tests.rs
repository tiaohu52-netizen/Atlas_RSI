use super::*;
use crate::audit::types::{
    AuditBindings, AuditFork, AuditHonesty, AuditManifest, AuditMeta, AuditNormalizer,
    AuditRegionShift, AuditRung, AuditSaturation, AuditStep, StepRung,
};

fn audit(seed: f64, l_star: Option<f64>, traj_distance: f64) -> AuditArtifact {
    AuditArtifact {
        schema: SCHEMA_AUDIT.to_string(),
        meta: AuditMeta {
            created_at: "now".to_string(),
            construction: "read_only_audit".to_string(),
            atlas_version: "test".to_string(),
        },
        bindings: AuditBindings {
            ideal_traj_digest: "i".to_string(),
            trace_digest: "t".to_string(),
            probe_digest: "p".to_string(),
            ideal_digest: None,
            model_id: "m".to_string(),
            weight_hash: "w".to_string(),
            corpus_id: "c".to_string(),
            stream_sha256: "s".to_string(),
            holdout_chapters: 1,
            n_positions: 1,
        },
        normalizer: AuditNormalizer {
            source: "class".to_string(),
            l0_nll: Some(2.0),
            l_star_nll: l_star,
            denominator: l_star.map(|value| 2.0 - value),
            status: "usable".to_string(),
            first_exceeded_step: None,
            max_rho_model: None,
            note: String::new(),
        },
        rungs: vec![AuditRung {
            rung: "R0".to_string(),
            statistic: "hit".to_string(),
            axis: "token_set".to_string(),
            reference_status: "measured".to_string(),
            reading_source: "trace_holdout_hits".to_string(),
            base_at_t0: None,
            reference_base: None,
            base_gap: None,
            used_in_dynamics: true,
            missing_measurements: vec![],
            note: String::new(),
        }],
        steps: vec![AuditStep {
            step: 10,
            nll: 2.0 - seed,
            hit: 0.5,
            rho_model: None,
            rungs: vec![StepRung {
                rung: "R0".to_string(),
                reading: Some(0.5),
                distance: Some(traj_distance),
                rho: None,
                bootstrap: None,
            }],
            delta_distance: BTreeMap::new(),
            sign: BTreeMap::new(),
            kappa: BTreeMap::new(),
            mixed_sign: false,
        }],
        fork: AuditFork {
            detected: false,
            step: None,
            positive: vec![],
            negative: vec![],
            note: String::new(),
        },
        saturation: AuditSaturation {
            by_rung: vec![],
            order: "insufficient".to_string(),
            note: String::new(),
        },
        layers: vec![],
        region_shift: AuditRegionShift {
            fixed_high_entropy_positions: 0,
            final_high_entropy_positions: 0,
            overlap: 0,
            jaccard: None,
            note: String::new(),
        },
        honesty: AuditHonesty {
            evidence_level: "test".to_string(),
            missing_measurements: vec![],
            assumptions: vec![],
            limitations: vec![],
        },
        manifest: AuditManifest {
            trace_steps: 1,
            rungs_in_dynamics: vec!["R0".to_string()],
            static_rungs: vec![],
            missing_rungs: vec![],
            bootstrap_resamples: 10,
            bootstrap_seed: 1,
            nll_tolerance: 0.01,
            base_gap_tolerance: 0.02,
            recomputable: true,
        },
        digest: "d".to_string(),
    }
}

fn set() -> VarianceSet {
    VarianceSet {
        schema: SCHEMA_VARIANCE_SET.to_string(),
        model: "m".to_string(),
        corpus: "c".to_string(),
        rung: "R0".to_string(),
        step: Some(10),
        arms: vec![
            VarianceArm {
                arm: "a".to_string(),
                runs: vec![
                    VarianceRun {
                        seed: 1,
                        audit: "a1".to_string(),
                    },
                    VarianceRun {
                        seed: 2,
                        audit: "a2".to_string(),
                    },
                ],
            },
            VarianceArm {
                arm: "b".to_string(),
                runs: vec![
                    VarianceRun {
                        seed: 3,
                        audit: "b1".to_string(),
                    },
                    VarianceRun {
                        seed: 4,
                        audit: "b2".to_string(),
                    },
                ],
            },
        ],
    }
}

fn map(entries: &[(&str, AuditArtifact)]) -> BTreeMap<String, AuditArtifact> {
    entries
        .iter()
        .map(|(path, audit)| (path.to_string(), audit.clone()))
        .collect()
}

#[test]
fn traj_variance_larger_than_model_supports_hypothesis() {
    // D_model 在臂间几乎不动；D_traj 在臂间差异大。
    let audits = map(&[
        ("a1", audit(0.01, Some(1.0), 0.1)),
        ("a2", audit(0.02, Some(1.0), 0.15)),
        ("b1", audit(0.03, Some(1.0), 0.6)),
        ("b2", audit(0.04, Some(1.0), 0.65)),
    ]);
    let out = decompose(&set(), &audits, "now").expect("分解应成功");
    assert_eq!(out.supported, Some(true));
    assert!(out.variance_ratio.unwrap() > 1.0);
    assert_eq!(out.d_traj.n_arms, 2);
    assert_eq!(out.d_model.n_runs, 4);
}

#[test]
fn larger_model_variance_does_not_support() {
    let audits = map(&[
        ("a1", audit(0.01, Some(1.0), 0.3)),
        ("a2", audit(0.02, Some(1.0), 0.31)),
        ("b1", audit(0.8, Some(1.0), 0.35)),
        ("b2", audit(0.9, Some(1.0), 0.36)),
    ]);
    let out = decompose(&set(), &audits, "now").expect("分解应成功");
    assert_eq!(out.supported, Some(false));
}

#[test]
fn missing_l_star_and_rung_stay_missing() {
    let audits = map(&[
        ("a1", audit(0.01, None, 0.1)),
        ("a2", audit(0.02, None, 0.1)),
        ("b1", audit(0.03, None, 0.2)),
        ("b2", audit(0.04, None, 0.2)),
    ]);
    let out = decompose(&set(), &audits, "now").expect("分解应成功");
    assert!(out.variance_ratio.is_none());
    assert!(out.missing.iter().any(|item| item.contains("d_model")));
}

#[test]
fn model_or_corpus_mismatch_is_rejected() {
    let mut wrong = audit(0.01, Some(1.0), 0.1);
    wrong.bindings.model_id = "other".to_string();
    let audits = map(&[
        ("a1", wrong),
        ("a2", audit(0.02, Some(1.0), 0.15)),
        ("b1", audit(0.03, Some(1.0), 0.6)),
        ("b2", audit(0.04, Some(1.0), 0.65)),
    ]);
    assert!(decompose(&set(), &audits, "now").is_err());
}

#[test]
fn different_final_steps_are_rejected() {
    let mut late = audit(0.02, Some(1.0), 0.15);
    late.steps[0].step = 20;
    let mut set = set();
    set.step = None;
    let audits = map(&[
        ("a1", audit(0.01, Some(1.0), 0.1)),
        ("a2", late),
        ("b1", audit(0.03, Some(1.0), 0.6)),
        ("b2", audit(0.04, Some(1.0), 0.65)),
    ]);
    let error = decompose(&set, &audits, "now").expect_err("跨 step 应拒绝");
    assert!(error.contains("step 不一致"), "{error}");
}

#[test]
fn set_requires_two_arms_and_unique_seeds() {
    let mut one = set();
    one.arms.pop();
    assert!(one.validate().is_err());

    let mut duplicate = set();
    duplicate.arms[0].runs[1].seed = 1;
    assert!(duplicate.validate().is_err());
}
