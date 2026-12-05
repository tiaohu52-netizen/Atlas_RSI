//! 涌现信号域：同一族、同一指标上被选定律与常数零模型在 sealed 上的误差对比。

use super::super::*;

/// 被选定律的 sealed_rmse 对常数零模型的 constant_sealed_rmse；跨族比较已移除。
pub(super) fn collect(
    seed: u64,
    probes: &mut Vec<FactorProbe>,
    signals: &mut BTreeMap<String, SignalReading>,
) -> Result<(), RsiError> {
    let family = "rank1";
    let target = "spectral_participation_ratio";
    let request = EmergenceRequest {
        schema: SCHEMA_EMERGENCE_REQUEST.into(),
        seed: seed ^ 0xE001_0000_0000_0001,
        families: vec![EmergenceFamily {
            name: family.into(),
            kind: "low_rank_plus_noise".into(),
            planted_rank: 1,
            noise_scale: 0.01,
            density: 1.0,
        }],
        calibration_widths: vec![3],
        dev_widths: vec![4],
        sealed_widths: vec![5],
        aspect_ratio: 1,
        replicates: 1,
        targets: vec![target.into()],
        probe_plan: CompressionPlan {
            id: "svd1".into(),
            base: BaseCodec::LowRankSvd { rank: 1 },
            residual: ResidualCodec::None,
        },
        min_sealed_gain: 0.0,
        spectral_relative_tolerance: 1e-10,
        spectral_entropy_floor: 1e-12,
        spectral_top_k: 2,
        aspect_scans: vec![],
        bootstrap_ci: false,
    };
    let report = run_emergence(&request)?;
    let mut outcomes: Vec<OutcomeReading> = Vec::new();
    let mut proxy_score = None;
    let conclusion = report
        .conclusions
        .iter()
        .find(|item| item.family == family && item.target == target);
    match conclusion {
        Some(conclusion) => {
            for (suffix, value) in [
                ("sealed_rmse", conclusion.sealed_rmse),
                ("constant_sealed_rmse", conclusion.constant_sealed_rmse),
                ("dev_rmse", conclusion.dev_rmse),
                ("sealed_gain", conclusion.sealed_gain),
            ] {
                signals.insert(
                    format!("emergence.{family}.{suffix}"),
                    option_signal(
                        value,
                        STATUS_UNDETERMINED,
                        format!("涌现族 `{family}` 结论状态 `{}`", conclusion.status),
                    )?,
                );
            }
            signals.insert(
                format!("emergence.{family}.conclusion_status"),
                absent_signal(&conclusion.status, "涌现组件的原始结论状态"),
            );
            signals.insert(
                "emergence.selection_scope".into(),
                absent_signal(
                    "same_object_competing_laws",
                    format!(
                        "族 `{family}`、指标 `{target}` 上被选定律 vs 常数零模型；不再跨族比较"
                    ),
                ),
            );
            proxy_score = conclusion.dev_rmse.filter(|value| value.is_finite());
            outcomes.push(OutcomeReading {
                variant: "constant".into(),
                metric: "emergence.sealed_rmse".into(),
                kind: VARIANT_HYPOTHESIS.into(),
                hypothesis: "law:constant".into(),
                proxy: None,
                sealed: conclusion.constant_sealed_rmse,
                split: "sealed".into(),
                is_baseline: true,
                status: if conclusion.constant_sealed_rmse.is_some() {
                    STATUS_MEASURED.into()
                } else {
                    STATUS_UNDETERMINED.into()
                },
                note: "同一 calibration 上的常数零模型；与同族被选定律共享 sealed 对象".into(),
            });
            outcomes.push(OutcomeReading {
                variant: conclusion.selected_id.clone(),
                metric: "emergence.sealed_rmse".into(),
                kind: VARIANT_HYPOTHESIS.into(),
                hypothesis: format!("law:{}", conclusion.selected_id),
                proxy: conclusion.dev_rmse,
                sealed: conclusion.sealed_rmse,
                split: "sealed".into(),
                is_baseline: false,
                status: if conclusion.sealed_rmse.is_some() {
                    STATUS_MEASURED.into()
                } else {
                    STATUS_UNDETERMINED.into()
                },
                note: format!(
                    "族 `{family}` 指标 `{target}` 的 dev 选式结论 `{}`",
                    conclusion.status
                ),
            });
        }
        None => {
            signals.insert(
                format!("emergence.{family}.sealed_rmse"),
                absent_signal(STATUS_UNDETERMINED, "涌现报告缺少该族结论"),
            );
            outcomes.push(OutcomeReading {
                variant: "constant".into(),
                metric: "emergence.sealed_rmse".into(),
                kind: VARIANT_HYPOTHESIS.into(),
                hypothesis: "law:constant".into(),
                proxy: None,
                sealed: None,
                split: "sealed".into(),
                is_baseline: true,
                status: STATUS_UNDETERMINED.into(),
                note: "涌现报告缺少该族结论，常数零模型误差未知".into(),
            });
            outcomes.push(OutcomeReading {
                variant: "selected".into(),
                metric: "emergence.sealed_rmse".into(),
                kind: VARIANT_HYPOTHESIS.into(),
                hypothesis: "law:unknown".into(),
                proxy: None,
                sealed: None,
                split: "sealed".into(),
                is_baseline: false,
                status: STATUS_UNDETERMINED.into(),
                note: "涌现报告缺少该族结论，被选定律未知".into(),
            });
        }
    }
    probes.push(FactorProbe {
        factor_id: "emergence.scaling_residual".into(),
        domain: "emergence".into(),
        role: ROLE_CONTEXT.into(),
        layout_key: String::new(),
        target_gap: "emergence.sealed_scaling_rmse".into(),
        edits: BTreeMap::new(),
        component_edits: BTreeMap::from([
            ("family".into(), family.into()),
            ("law".into(), "constant".into()),
        ]),
        metric: "emergence.sealed_rmse".into(),
        comparator: "lt".into(),
        cost: 3.0,
        produced_schemas: vec![SCHEMA_EMERGENCE_REPORT.into()],
        prerequisite_schemas: vec![SCHEMA_EMERGENCE_REQUEST.into()],
        proxy_score,
        intervention: INTERVENTION_COMPONENT_MEASUREMENT.into(),
        outcomes,
        note: "同一族 rank1、同一指标 spectral_participation_ratio 上，被选定律的 sealed RMSE 对常数零模型的 sealed RMSE；误差越小越好".into(),
    });
    Ok(())
}
