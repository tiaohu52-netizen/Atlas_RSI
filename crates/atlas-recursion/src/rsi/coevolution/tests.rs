use super::*;
use crate::rsi::projection::{ProjectionRequest, projection_violations, run_projection};
use crate::rsi::virtual_model::{evaluate_challenge, observe_virtual_model};

#[test]
fn projection_preserves_declared_semantics_and_updates_a_real_policy() {
    let request = ProjectionRequest {
        schema: SCHEMA_PROJECTION_REQUEST.into(),
        seed: 17,
        expert_trajectory: vec!["a".into(), "b".into(), "c".into(), "seal".into()],
        prior_trajectories: vec![vec!["c".into(), "b".into(), "a".into(), "seal".into()]],
        mcmc_steps: 128,
        sft_steps: 16,
        learning_rate: 0.2,
        smoothing: 0.1,
    };
    let report = run_projection(&request).expect("投影与 SFT 可运行");
    let mut body = report.projected_trajectory[..3].to_vec();
    body.sort();
    assert_eq!(body, vec!["a", "b", "c"]);
    assert_eq!(report.projected_trajectory[3], "seal");
    assert_eq!(report.semantic_rejections, 0);
    assert!(report.accepted_transitions > 0);
    assert!(
        report.projected_trained_log_likelihood > report.projected_base_log_likelihood,
        "SFT 应提高训练轨迹在更新后提案器下的似然"
    );
    assert!(projection_violations(&report).is_empty());
}

#[test]
fn virtual_model_has_editable_controls_and_real_representation_math() {
    let spec = VirtualModelSpec::standard(23);
    let observation = observe_virtual_model(&spec, 23).expect("虚构模型可物化");
    let representation = observation
        .certificate
        .representation
        .as_ref()
        .expect("BF16 表征证书存在");
    assert!(representation.parameter_count > 0);
    assert!(representation.initial_loss.is_finite());
    assert!(representation.final_loss.is_finite());
    assert!(representation.activation_participation_ratio.is_some());
    assert!(representation.parameter_participation_ratio.is_some());
    assert!(observation.certificate.independent_truth_examples > 0);
    assert!(observation.certificate.substrate_violations.is_empty());

    let edited = spec
        .apply(&std::collections::BTreeMap::from([(
            "median_rule".into(),
            MEDIAN_MEAN.into(),
        )]))
        .expect("声明轴可编辑");
    let after = observe_virtual_model(&edited, 23).expect("修改后的模型可物化");
    let challenge = CoevolutionRequest::standard(23).challenges.remove(0);
    let receipt = evaluate_challenge(&observation, &after, &challenge).expect("挑战可复算");
    assert_eq!(receipt.status, "accepted_valid_gap");
}

#[test]
fn coevolution_runs_both_ratchets_and_two_projection_channels() {
    let request = CoevolutionRequest::standard(29);
    let report = run_coevolution(&request).expect("共进化可运行");
    assert_eq!(report.accepted_challenges, 1);
    assert_eq!(
        report.final_certificate.spec.substrate.median_rule,
        MEDIAN_MEAN
    );
    assert_eq!(report.rounds.len(), 1);
    let atlas = report.rounds[0].atlas.as_ref().expect("Atlas 实际响应");
    assert!(!atlas.rsi_report.main.rounds.is_empty());
    assert!(atlas.regression_before.is_finite());
    assert!(atlas.regression_after.is_finite());
    assert_eq!(report.constructor_projection.semantic_rejections, 0);
    assert_eq!(report.atlas_projection.semantic_rejections, 0);
    assert!(report.final_certificate.representation.is_some());
    assert!(coevolution_violations(&report).is_empty());
}
