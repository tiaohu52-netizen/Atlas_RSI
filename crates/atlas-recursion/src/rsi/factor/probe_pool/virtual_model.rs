//! 虚拟模型信号域：把声明编辑物化成基线与编辑后的两份实测，得到出题载体探针。

use super::super::*;
use crate::rsi::virtual_model::{placebo_signal_state, PlaceboReading, PlaceboSignalState};

pub(super) fn collect(
    seed: u64,
    model: &VirtualModelSpec,
    probes: &mut Vec<FactorProbe>,
    mut signals: &mut BTreeMap<String, SignalReading>,
) -> Result<(), RsiError> {
    let baseline = observe_virtual_model(model, seed)?;
    if !baseline.certificate.substrate_violations.is_empty() {
        return Err(RsiError::Invalid(format!(
            "虚构模型基线 substrate 自检存在违例：{}",
            baseline.certificate.substrate_violations.join("；")
        )));
    }

    // median_rule：换成另一个已注册口径。
    let current_rule = model.substrate.median_rule.as_str();
    let edited_rule = if current_rule == MEDIAN_LOWER {
        MEDIAN_UPPER
    } else {
        MEDIAN_LOWER
    };
    let mut median_edits = BTreeMap::new();
    median_edits.insert("median_rule".into(), edited_rule.into());
    let median_probe = build_virtual_probe(
        "virtual_model.median_rule",
        "semantic_median",
        "virtual_model.median_rule_exact",
        median_edits,
        METRIC_FORMULA_EXACT,
        "gt",
        1.0 + (model.substrate.train_n + model.substrate.sealed_n) as f64,
        &baseline,
        model,
        seed,
    )?;
    insert_outcome_signals(
        "virtual_model.median_rule",
        &median_probe.outcomes,
        &mut signals,
    )?;
    probes.push(median_probe);

    // family+width：dense → block（宽度必须 "none"），否则 block → dense（声明宽度）。
    let mut family_edits = BTreeMap::new();
    if model.substrate.family == FAMILY_DENSE {
        family_edits.insert("family".into(), FAMILY_BLOCK.into());
        family_edits.insert("width".into(), "none".into());
    } else {
        family_edits.insert("family".into(), FAMILY_DENSE.into());
        family_edits.insert(
            "width".into(),
            model.substrate.width.unwrap_or(4).to_string(),
        );
    }
    let family_probe = build_virtual_probe(
        "virtual_model.family_width",
        "spectral_structure",
        "virtual_model.family_width_advantage",
        family_edits,
        METRIC_FORMULA_ADVANTAGE,
        "gt",
        1.0 + model.substrate.width.unwrap_or(4) as f64,
        &baseline,
        model,
        seed,
    )?;
    insert_outcome_signals(
        "virtual_model.family_width",
        &family_probe.outcomes,
        &mut signals,
    )?;
    probes.push(family_probe);

    // spectral_spread：只在 dense 族有测量通道；block 族显式留 backend_required。
    if model.substrate.family == FAMILY_DENSE {
        if !model.substrate.spectral_spread.is_finite() {
            return Err(RsiError::Invalid(
                "spectral_spread 必须有限才能构造因子".into(),
            ));
        }
        let edited_spread = model.substrate.spectral_spread + 0.5;
        let mut spread_edits = BTreeMap::new();
        spread_edits.insert("spectral_spread".into(), edited_spread.to_string());
        let spread_probe = build_virtual_probe(
            "virtual_model.spectral_spread",
            "spectral_structure",
            "virtual_model.spectral_spread_advantage",
            spread_edits,
            METRIC_FORMULA_ADVANTAGE,
            "gt",
            1.0 + (model.substrate.train_n + model.substrate.sealed_n) as f64,
            &baseline,
            model,
            seed,
        )?;
        insert_outcome_signals(
            "virtual_model.spectral_spread",
            &spread_probe.outcomes,
            &mut signals,
        )?;
        probes.push(spread_probe);
    } else {
        let probe = backend_required_probe(
            "virtual_model.spectral_spread",
            "virtual_model.spectral_spread_advantage",
            METRIC_FORMULA_ADVANTAGE,
            "gt",
            1.0 + (model.substrate.train_n + model.substrate.sealed_n) as f64,
            "block 族忽略 spectral_spread；该因子在当前声明上没有测量通道".into(),
        )?;
        signals.insert(
            "virtual_model.spectral_spread.status".into(),
            absent_signal(
                STATUS_BACKEND_REQUIRED,
                "block 族忽略 spectral_spread，需要 dense 声明才能测量",
            ),
        );
        probes.push(probe);
    }

    // sim.steps：需要 trained_representation；缺席时显式 backend_required。
    match &model.trained_representation {
        Some(config) => {
            let steps = config.steps;
            let edited_steps = if steps == 0 {
                1
            } else if steps < 8 {
                steps + 1
            } else {
                steps - 1
            };
            let mut step_edits = BTreeMap::new();
            step_edits.insert("sim.steps".into(), edited_steps.to_string());
            let step_probe = build_virtual_probe(
                "virtual_model.sim_steps",
                "nonlinear_representation",
                "virtual_model.sim_steps_loss_reduction",
                step_edits,
                METRIC_TRAINING_LOSS_REDUCTION,
                "gt",
                1.0 + edited_steps as f64,
                &baseline,
                model,
                seed,
            )?;
            insert_outcome_signals(
                "virtual_model.sim_steps",
                &step_probe.outcomes,
                &mut signals,
            )?;
            probes.push(step_probe);
        }
        None => {
            let probe = backend_required_probe(
                "virtual_model.sim_steps",
                "virtual_model.sim_steps_loss_reduction",
                METRIC_TRAINING_LOSS_REDUCTION,
                "gt",
                2.0,
                "trained_representation 缺席；sim.steps 因子不可执行".into(),
            )?;
            signals.insert(
                "virtual_model.sim_steps.status".into(),
                absent_signal(
                    STATUS_BACKEND_REQUIRED,
                    "trained_representation 缺席，需要先声明 BF16 表征",
                ),
            );
            probes.push(probe);
        }
    }

    // role+placebo：F2 ↔ F3 有证标准物质；F3 必须带安慰剂维度。
    // 已是 F3 时加第二条安慰剂轴，出题仍落在有证标准物质上。
    let mut calibration_edits = BTreeMap::new();
    if model.role == ROLE_F3_CALIBRATION {
        calibration_edits.insert("placebo".into(), "dead-path-v2:weight_zero".into());
    } else {
        calibration_edits.insert("role".into(), ROLE_F3_CALIBRATION.into());
        calibration_edits.insert("placebo".into(), "dead-path-v1:structural_zero".into());
    }
    let calibration_probe = build_virtual_probe(
        "virtual_model.role_calibration",
        "semantic_median",
        "virtual_model.role_calibration_exact",
        calibration_edits,
        METRIC_FORMULA_EXACT,
        "gt",
        1.0 + (model.substrate.train_n + model.substrate.sealed_n) as f64,
        &baseline,
        model,
        seed,
    )?;
    insert_outcome_signals(
        "virtual_model.role_calibration",
        &calibration_probe.outcomes,
        &mut signals,
    )?;
    probes.push(calibration_probe);

    let dynamic_edits = model.propose_edits("virtual_model.operation_space", f64::INFINITY);
    for proposal in dynamic_edits.into_iter().filter(|proposal| {
        !matches!(
            proposal.axis.axis.as_str(),
            "median_rule" | "family" | "spectral_spread" | "sim.steps"
        )
    }) {
        let edited_model = model.apply_proposal(&proposal)?;
        if edited_model.digest() == model.digest() {
            continue;
        }
        let edits = BTreeMap::from([(proposal.axis.axis.clone(), proposal.value.clone())]);
        let metric = proposal.axis.metric.as_str();
        let probe = build_virtual_probe(
            &format!(
                "virtual_model.dynamic.{}.{}",
                proposal.axis.axis.replace('.', "_"),
                proposal.value.replace('.', "_")
            ),
            &proposal.axis.axis,
            &proposal.target_gap,
            edits,
            metric,
            &proposal.axis.comparator,
            proposal.axis.cost,
            &baseline,
            model,
            seed,
        )?;
        insert_outcome_signals(
            &format!("virtual_model.dynamic.{}", proposal.axis.axis),
            &probe.outcomes,
            &mut signals,
        )?;
        signals.insert(
            format!(
                "virtual_model.dynamic.{}.proposal",
                proposal.axis.axis.replace('.', "_")
            ),
            absent_signal(
                &proposal.axis.precision,
                format!(
                    "父摘要={}；候选值={}；{}",
                    proposal.parent_digest, proposal.value, proposal.rationale
                ),
            ),
        );
        probes.push(probe);
    }

    signals.insert(
        "virtual_model.baseline.substrate_violations".into(),
        measured_signal(
            baseline.certificate.substrate_violations.len() as f64,
            "基线 substrate 自检违例数（必须为 0）",
        )?,
    );
    // 安慰剂读数：没有测量就没有读数（None 一律传播为 absent，不补零）；
    // 闸门没通过时读数一律作废：坏仪器的读数不能进因子信号表。
    let placebo_gate = baseline.certificate.placebo_violations.clone();
    for reading in &baseline.certificate.placebo_readings {
        let key = format!("virtual_model.placebo.{}.effect", reading.axis);
        signals.insert(key, placebo_signal_reading(reading, &placebo_gate)?);
    }
    Ok(())
}

/// 把一条安慰剂读数映射成因子信号。
///
/// 没有测量就没有读数：`observed_effect` 为 `None` 时一律映射成 absent 信号，
/// 绝不补零；闸门没通过时读数一律作废（坏仪器的读数不进因子信号表）。
pub(crate) fn placebo_signal_reading(
    reading: &PlaceboReading,
    gate_violations: &[String],
) -> Result<SignalReading, RsiError> {
    match placebo_signal_state(reading, gate_violations) {
        PlaceboSignalState::Measured { value, note } => measured_signal(value, note),
        PlaceboSignalState::Absent { status, note } => Ok(absent_signal(&status, note)),
        PlaceboSignalState::Invalid { note } => Ok(absent_signal(STATUS_INVALID, note)),
    }
}
