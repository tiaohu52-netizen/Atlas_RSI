//! 虚构模型侧的探针构造：指标读数、载体声明编辑探针与后端缺失探针。

use super::*;

pub(super) struct MetricReading {
    pub(super) value: Option<f64>,
    pub(super) status: String,
    pub(super) note: String,
}

pub(super) fn virtual_metric_reading(
    observation: &VirtualModelObservation,
    metric: &str,
) -> Result<MetricReading, RsiError> {
    let arms = &observation.substrate.arms;
    let in_grammar = arms
        .iter()
        .filter(|arm| arm.family.starts_with("in_grammar:"))
        .count();
    if arms.is_empty() {
        return Ok(MetricReading {
            value: None,
            status: STATUS_UNDETERMINED.into(),
            note: "substrate 报告没有任何 arm".into(),
        });
    }
    if matches!(metric, METRIC_FORMULA_EXACT | METRIC_FORMULA_ADVANTAGE) && in_grammar == 0 {
        return Ok(MetricReading {
            value: None,
            status: STATUS_UNDETERMINED.into(),
            note: "substrate 报告没有 in_grammar arm".into(),
        });
    }
    match metric {
        METRIC_TRAINING_LOSS_REDUCTION => {
            if observation.certificate.representation.is_none() {
                return Ok(MetricReading {
                    value: None,
                    status: STATUS_BACKEND_REQUIRED.into(),
                    note: "该指标需要 trained_representation".into(),
                });
            }
        }
        METRIC_ACTIVATION_RANK => {
            let available = observation
                .certificate
                .representation
                .as_ref()
                .and_then(|certificate| certificate.activation_participation_ratio)
                .is_some();
            if !available {
                return Ok(MetricReading {
                    value: None,
                    status: STATUS_BACKEND_REQUIRED.into(),
                    note: "激活谱参与比不可计算".into(),
                });
            }
        }
        _ => {}
    }
    let value = virtual_metric(observation, metric)?;
    if !value.is_finite() {
        return Err(RsiError::Invalid(format!("指标 `{metric}` 返回非有限值")));
    }
    Ok(MetricReading {
        value: Some(value),
        status: STATUS_MEASURED.into(),
        note: format!("virtual_metric({metric}) = {value:.6}"),
    })
}

pub(super) fn virtual_proxy(observation: &VirtualModelObservation, metric: &str) -> Option<f64> {
    match metric {
        METRIC_TRAINING_LOSS_REDUCTION | METRIC_ACTIVATION_RANK => observation
            .certificate
            .representation
            .as_ref()
            .map(|certificate| certificate.final_accuracy),
        _ => {
            let mut total = 0.0;
            let mut count = 0usize;
            for arm in &observation.substrate.arms {
                if arm.family.starts_with("in_grammar:") {
                    total += if arm.formula.train_exact { 1.0 } else { 0.0 };
                    count += 1;
                }
            }
            if count == 0 {
                None
            } else {
                Some(total / count as f64)
            }
        }
    }
}

pub(super) fn virtual_split(metric: &str) -> &'static str {
    match metric {
        METRIC_TRAINING_LOSS_REDUCTION | METRIC_ACTIVATION_RANK => "train",
        _ => "sealed",
    }
}

pub(super) fn edit_label(edits: &BTreeMap<String, String>) -> String {
    edits
        .iter()
        .map(|(axis, value)| format!("{axis}={value}"))
        .collect::<Vec<_>>()
        .join(",")
}

pub(super) fn build_virtual_probe(
    factor_id: &str,
    layout_key: &str,
    target_gap: &str,
    edits: BTreeMap<String, String>,
    metric: &str,
    comparator: &str,
    cost: f64,
    baseline_observation: &VirtualModelObservation,
    model: &VirtualModelSpec,
    seed: u64,
) -> Result<FactorProbe, RsiError> {
    normalize_comparator(comparator)?;
    if edits.is_empty() {
        return Err(RsiError::Invalid(format!(
            "虚拟模型因子 `{factor_id}` 没有编辑轴"
        )));
    }
    let edited_spec = model.apply(&edits)?;
    if edited_spec.digest() == model.digest() {
        return Err(RsiError::Invalid(format!(
            "虚拟模型因子 `{factor_id}` 的编辑没有改变声明（no-op）"
        )));
    }
    let edited_observation = observe_virtual_model(&edited_spec, seed)?;
    if !edited_observation
        .certificate
        .substrate_violations
        .is_empty()
    {
        return Err(RsiError::Invalid(format!(
            "因子 `{factor_id}` 的编辑后 substrate 自检存在违例：{}",
            edited_observation
                .certificate
                .substrate_violations
                .join("；")
        )));
    }
    let baseline_reading = virtual_metric_reading(baseline_observation, metric)?;
    let edited_reading = virtual_metric_reading(&edited_observation, metric)?;
    let baseline_proxy = virtual_proxy(baseline_observation, metric);
    let edited_proxy = virtual_proxy(&edited_observation, metric);
    let split = virtual_split(metric);
    let edit_hypothesis = format!("edit:{}", edit_label(&edits));
    let outcomes = vec![
        OutcomeReading {
            variant: "baseline".into(),
            metric: metric.into(),
            kind: VARIANT_HYPOTHESIS.into(),
            hypothesis: HYPOTHESIS_NULL_NO_EFFECT.into(),
            proxy: baseline_proxy,
            sealed: baseline_reading.value,
            split: split.into(),
            is_baseline: true,
            status: baseline_reading.status,
            note: baseline_reading.note,
        },
        OutcomeReading {
            variant: format!("edit:{}", edit_label(&edits)),
            metric: metric.into(),
            kind: VARIANT_HYPOTHESIS.into(),
            hypothesis: edit_hypothesis,
            proxy: edited_proxy,
            sealed: edited_reading.value,
            split: split.into(),
            is_baseline: false,
            status: edited_reading.status,
            note: edited_reading.note,
        },
    ];
    let proxy_score = baseline_proxy.or(edited_proxy);
    Ok(FactorProbe {
        factor_id: factor_id.into(),
        domain: "virtual_model".into(),
        role: ROLE_CHALLENGE_CARRIER.into(),
        layout_key: layout_key.into(),
        target_gap: target_gap.into(),
        edits,
        component_edits: BTreeMap::new(),
        metric: metric.into(),
        comparator: comparator.into(),
        cost,
        produced_schemas: Vec::new(),
        prerequisite_schemas: Vec::new(),
        proxy_score,
        intervention: INTERVENTION_DECLARATION_EDIT.into(),
        outcomes,
        note: format!(
            "同一 seed 下基线 / 编辑实测；metric={metric}，split={split}；virtual_model 未导出观测 / 证书契约常量，produced_schemas 留空"
        ),
    })
}

pub(super) fn backend_required_probe(
    factor_id: &str,
    target_gap: &str,
    metric: &str,
    comparator: &str,
    cost: f64,
    note: String,
) -> Result<FactorProbe, RsiError> {
    normalize_comparator(comparator)?;
    Ok(FactorProbe {
        factor_id: factor_id.into(),
        domain: "virtual_model".into(),
        role: ROLE_CONTEXT.into(),
        layout_key: String::new(),
        target_gap: target_gap.into(),
        edits: BTreeMap::new(),
        component_edits: BTreeMap::new(),
        metric: metric.into(),
        comparator: comparator.into(),
        cost,
        produced_schemas: Vec::new(),
        prerequisite_schemas: Vec::new(),
        proxy_score: None,
        intervention: INTERVENTION_BACKEND_REQUIRED.into(),
        outcomes: Vec::new(),
        note,
    })
}
