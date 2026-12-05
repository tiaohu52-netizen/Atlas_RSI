//! 标本信号域：同一 target 上两个竞争理论由 sealed 题面真值裁决的绝对误差。

use super::super::*;

pub(super) fn collect(
    probes: &mut Vec<FactorProbe>,
    signals: &mut BTreeMap<String, SignalReading>,
) -> Result<(), RsiError> {
    let request = LabRequest {
        schema: SCHEMA_SPECIMEN_LAB_REQUEST.into(),
        cases: vec![
            Sample {
                case_id: "factor-median-dev".into(),
                cohort: "probe-dev".into(),
                split: Split::Dev,
                specimen: Specimen::Median(MedianCase {
                    spectrum: vec![1.0, 2.0, 3.0, 4.0],
                    median_rule: MedianRule::MedianUpper,
                    rotation: None,
                    programs: vec!["median_upper".into(), "spectral_mean".into()],
                }),
            },
            Sample {
                case_id: "factor-median-sealed".into(),
                cohort: "probe-sealed".into(),
                split: Split::Sealed,
                specimen: Specimen::Median(MedianCase {
                    spectrum: vec![2.0, 3.0, 5.0, 7.0],
                    median_rule: MedianRule::MedianUpper,
                    rotation: None,
                    programs: vec!["median_upper".into(), "spectral_mean".into()],
                }),
            },
        ],
        arena: ArenaConfig {
            rounds: 1,
            candidates_per_round: 1,
            max_protocol_units_per_arm: 64,
            absolute_tolerance: 1e-6,
            calibration_z: 1.96,
        },
        theories: None,
        transfer: None,
        cooperation: None,
        provenance: "factor-rsi-probe".into(),
    };
    let report = run_specimen_lab(&request)
        .map_err(|reason| RsiError::Invalid(format!("specimen_lab: {reason}")))?;
    let mut errors: BTreeMap<&'static str, BTreeMap<String, (Option<f64>, String, String)>> =
        BTreeMap::new();
    for record in &report.records {
        let split = match record.split {
            Split::Dev => "dev",
            Split::Sealed => "sealed",
            _ => continue,
        };
        for trial in &record.trials {
            signals.insert(
                format!("specimen_lab.{split}.truth"),
                option_signal(
                    match trial.truth {
                        Answer::Value(value) if value.is_finite() => Some(value),
                        _ => None,
                    },
                    STATUS_UNDETERMINED,
                    format!("题面 `{}` 的独立构造真值", trial.question.target),
                )?,
            );
            for hypothesis in &trial.question.hypotheses {
                if !SPECIMEN_COMPETING_THEORIES.contains(&hypothesis.theory.as_str()) {
                    continue;
                }
                let error = arbitration_error(hypothesis.prediction, trial.truth);
                signals.insert(
                    format!("specimen_lab.{}.{split}.prediction", hypothesis.theory),
                    option_signal(
                        match hypothesis.prediction {
                            Answer::Value(value) if value.is_finite() => Some(value),
                            _ => None,
                        },
                        STATUS_UNDETERMINED,
                        format!(
                            "理论 `{}` 对题面 `{}` 的预报",
                            hypothesis.theory, trial.question.target
                        ),
                    )?,
                );
                signals.insert(
                    format!("specimen_lab.{}.{split}.absolute_error", hypothesis.theory),
                    option_signal(error.0, &error.1, error.2.clone())?,
                );
                errors
                    .entry(split)
                    .or_default()
                    .insert(hypothesis.theory.clone(), error);
            }
        }
    }
    let mut outcomes: Vec<OutcomeReading> = Vec::new();
    for theory in SPECIMEN_COMPETING_THEORIES {
        let (sealed, status, note) = errors
            .get("sealed")
            .and_then(|values| values.get(theory))
            .cloned()
            .unwrap_or_else(|| (None, STATUS_UNDETERMINED.into(), "缺少 sealed 记录".into()));
        let proxy = errors
            .get("dev")
            .and_then(|values| values.get(theory))
            .and_then(|(value, _, _)| *value);
        outcomes.push(OutcomeReading {
            variant: theory.into(),
            metric: "specimen_lab.sealed_absolute_error".into(),
            kind: VARIANT_HYPOTHESIS.into(),
            hypothesis: format!("theory:{theory}"),
            proxy,
            sealed,
            split: "sealed".into(),
            is_baseline: theory == "median_upper",
            status,
            note,
        });
    }
    signals.insert(
        "specimen_lab.records".into(),
        measured_signal(report.records.len() as f64, "标本报告记录数")?,
    );
    signals.insert(
        "specimen_lab.arena_tasks".into(),
        measured_signal(report.arena.tasks.len() as f64, "竞技场任务数")?,
    );
    signals.insert(
        "specimen_lab.arbitration_scope".into(),
        absent_signal(
            "same_object_competing_theories",
            "两个竞争理论对同一 target 给出不同预报，由 sealed 题面的独立构造真值裁决；不再把同一谱上的三种定义性口径当成竞争假设",
        ),
    );
    let proxy_score = outcomes
        .iter()
        .find(|outcome| outcome.is_baseline)
        .and_then(|outcome| outcome.proxy);
    probes.push(FactorProbe {
        factor_id: "specimen_lab.theory_arbitration".into(),
        domain: "specimen_lab".into(),
        role: ROLE_CONTEXT.into(),
        layout_key: String::new(),
        target_gap: "specimen_lab.theory_arbitration".into(),
        edits: BTreeMap::new(),
        component_edits: BTreeMap::from([
            ("theories".into(), "median_upper|spectral_mean".into()),
            ("decision".into(), "sealed_trial".into()),
        ]),
        metric: "specimen_lab.sealed_absolute_error".into(),
        comparator: "lt".into(),
        cost: 4.0,
        produced_schemas: vec![SCHEMA_SPECIMEN_LAB_REPORT.into()],
        prerequisite_schemas: vec![SCHEMA_SPECIMEN_LAB_REQUEST.into()],
        proxy_score,
        intervention: INTERVENTION_COMPONENT_MEASUREMENT.into(),
        outcomes,
        note: "同一 target 上 median_upper 与 spectral_mean 两个竞争理论，由 sealed 题面真值裁决；绝对误差越小越好".into(),
    });
    Ok(())
}
