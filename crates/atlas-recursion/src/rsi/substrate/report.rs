use std::collections::BTreeSet;

use crate::contract::{canonical, sha256_text};
use crate::rsi::env::RsiError;
use crate::rsi::tasks::TASK_KINDS;

use super::basis::{Basis, Ridge};
use super::contract::{
    BasisReading, ParameterReading, SteeringReading, SubstrateArm, SubstrateReport,
    SubstrateRequest,
    FAMILY_BLOCK, FAMILY_DENSE, GRAMMAR_LIBRARY, GRAMMAR_SCALED, MEDIAN_RULES,
    SCHEMA_SUBSTRATE_REPORT,
};
use super::examples::{apply_grid_scale, examples_from_family, quadratic_examples, Example};
use super::formula::{baseline_program_solved, formula_reading};
use super::parameter::{
    bf16_bits, mean, parameter_reading, quantize_mlp, rmse_and_exact, std, train_mlp,
    Mlp, Standardizer,
};

fn program_edit_bits(
    left: Option<&Vec<String>>,
    right: Option<&Vec<String>>,
    opcode_bits: u32,
) -> Option<u32> {
    let (left, right) = (left?, right?);
    let common = left.iter().zip(right.iter()).filter(|(a, b)| a == b).count();
    let differences = left.len() + right.len() - 2 * common;
    Some(differences as u32 * opcode_bits)
}

/// 跑一次载体对照实验。
pub fn run_substrate(request: &SubstrateRequest) -> Result<SubstrateReport, RsiError> {
    if request.train_n == 0 || request.sealed_n == 0 {
        return Err(RsiError::Invalid("train_n / sealed_n 都必须非空".into()));
    }
    if request.hidden == 0 || request.basis == 0 {
        return Err(RsiError::Invalid("hidden / basis 都必须 >= 1".into()));
    }
    if !(request.lr > 0.0) || !request.lr.is_finite() {
        return Err(RsiError::Invalid("lr 必须为正有限值".into()));
    }
    if request.family != FAMILY_BLOCK && request.family != FAMILY_DENSE {
        return Err(RsiError::Invalid(format!(
            "未知矩阵族 `{}`；只支持 {FAMILY_BLOCK} / {FAMILY_DENSE}",
            request.family
        )));
    }
    if !MEDIAN_RULES.contains(&request.median_rule.as_str()) {
        return Err(RsiError::Invalid(format!(
            "未知 median_rule `{}`；已注册口径为 {}",
            request.median_rule,
            MEDIAN_RULES.join(" / ")
        )));
    }
    if request.grammar != GRAMMAR_LIBRARY && request.grammar != GRAMMAR_SCALED {
        return Err(RsiError::Invalid(format!(
            "未知语法层 `{}`；只支持 {GRAMMAR_LIBRARY} / {GRAMMAR_SCALED}",
            request.grammar
        )));
    }
    if request.grammar == GRAMMAR_SCALED {
        if request.scales.is_empty() {
            return Err(RsiError::Invalid(
                "scaled 层需要非空的 scales 常数网格（不许用代码常数顶替）".into(),
            ));
        }
        if request.scales.iter().any(|scale| !scale.is_finite()) {
            return Err(RsiError::Invalid("scales 网格必须全部有限".into()));
        }
    }
    if !(request.ridge_lambda > 0.0) || !request.ridge_lambda.is_finite() {
        return Err(RsiError::Invalid("ridge_lambda 必须为正有限值".into()));
    }
    let accounting = &request.accounting;
    if accounting.opcode_bits == 0
        || accounting.scale_bits == 0
        || accounting.weight_bits == 0
        || accounting.seed_bits == 0
    {
        return Err(RsiError::Invalid("比特记账口径的每一项都必须 >= 1".into()));
    }
    let mut results = Vec::new();
    std::thread::scope(|scope| {
        let handles: Vec<_> = TASK_KINDS
            .iter()
            .enumerate()
            .map(|(index, _)| scope.spawn(move || in_grammar_arm(index, request)))
            .chain(std::iter::once(scope.spawn(move || quadratic_arm(request))))
            .collect();
        for handle in handles {
            results.push(handle.join());
        }
    });
    let mut arms = Vec::with_capacity(results.len());
    for result in results {
        match result {
            Ok(Ok(arm)) => arms.push(arm),
            Ok(Err(error)) => return Err(error),
            Err(payload) => std::panic::resume_unwind(payload),
        }
    }
    let mut report = SubstrateReport {
        schema: SCHEMA_SUBSTRATE_REPORT.into(),
        request: request.clone(),
        arms,
        boundary: "虚构模型上的载体对照：in_grammar 真值在程序空间内（请求 scales 非空时整族乘常数），\
                   out_of_grammar 用随机二次型；比特与算量口径全部取自请求 accounting，不是真实模型压缩率"
            .into(),
        digest: String::new(),
    };
    report.digest = sha256_text(&canonical(&report));
    Ok(report)
}

fn grid_scale(scales: &[f64], index: usize) -> Option<f64> {
    if scales.is_empty() {
        None
    } else {
        Some(scales[index % scales.len()])
    }
}

fn in_grammar_data(
    index: usize,
    request: &SubstrateRequest,
) -> Result<(Vec<Example>, Vec<Example>), RsiError> {
    let kind = TASK_KINDS[index];
    let mut train = examples_from_family(
        request.seed ^ 0x51B5_7A7E_0000_0001,
        request.difficulty,
        request.train_n,
        &BTreeSet::new(),
        &[kind],
        &request.family,
        request.width,
        request.spectral_spread,
        &request.median_rule,
        &request.placebo_plants,
    )?;
    let mut sealed = examples_from_family(
        request.seed ^ 0x51B5_7A7E_0000_0002,
        request.difficulty,
        request.sealed_n,
        &train.iter().map(|e| e.tensor.name.clone()).collect(),
        &[kind],
        &request.family,
        request.width,
        request.spectral_spread,
        &request.median_rule,
        &request.placebo_plants,
    )?;
    // 每个 arm 一个目标函数：常数由声明的网格按 arm 取，同一 arm 内恒定。
    if let Some(scale) = grid_scale(&request.scales, index) {
        apply_grid_scale(&mut train, scale);
        apply_grid_scale(&mut sealed, scale);
    }
    Ok((train, sealed))
}

fn parameter_carrier(
    train: &[Example],
    sealed: &[Example],
    request: &SubstrateRequest,
) -> Result<(Mlp, ParameterReading), RsiError> {
    let train_rows: Vec<Vec<f64>> = train.iter().map(|e| e.tensor.data.clone()).collect();
    let train_targets: Vec<f64> = train.iter().map(|e| e.truth).collect();
    let sealed_rows: Vec<Vec<f64>> = sealed.iter().map(|e| e.tensor.data.clone()).collect();
    let sealed_targets: Vec<f64> = sealed.iter().map(|e| e.truth).collect();
    let input = train_rows
        .first()
        .map(Vec::len)
        .ok_or_else(|| RsiError::Invalid("build_arm 训练集为空".into()))?;
    let mut mlp = Mlp::init(input, request.hidden, request.seed ^ 0x51B5_7A7E_0000_1000);
    let reading = parameter_reading(
        &mut mlp,
        &train_rows,
        &train_targets,
        &sealed_rows,
        &sealed_targets,
        request,
    )?;
    Ok((mlp, reading))
}

/// 语法内一臂的参数载体读数：与 in_grammar_arm 同一份数据、同一个读数函数。
pub(crate) fn in_grammar_parameter_carrier(
    index: usize,
    request: &SubstrateRequest,
) -> Result<ParameterReading, RsiError> {
    let (train, sealed) = in_grammar_data(index, request)?;
    parameter_carrier(&train, &sealed, request).map(|(_, reading)| reading)
}

pub(crate) fn in_grammar_arm(
    index: usize,
    request: &SubstrateRequest,
) -> Result<SubstrateArm, RsiError> {
    let kind = TASK_KINDS[index];
    let next_kind = TASK_KINDS[(index + 1) % TASK_KINDS.len()];
    let (train, sealed) = in_grammar_data(index, request)?;
    // 同族第二目标：切到下一个任务种类（公式编辑比特、参数微调、随机基重拟合）。
    let mut steer_train = examples_from_family(
        request.seed ^ 0x51B5_7A7E_0000_0009,
        request.difficulty,
        request.train_n,
        &BTreeSet::new(),
        &[next_kind],
        &request.family,
        request.width,
        request.spectral_spread,
        &request.median_rule,
        &request.placebo_plants,
    )?;
    let mut steer_sealed = examples_from_family(
        request.seed ^ 0x51B5_7A7E_0000_000A,
        request.difficulty,
        request.sealed_n,
        &steer_train.iter().map(|e| e.tensor.name.clone()).collect(),
        &[next_kind],
        &request.family,
        request.width,
        request.spectral_spread,
        &request.median_rule,
        &request.placebo_plants,
    )?;
    if let Some(scale) = grid_scale(&request.scales, index + 1) {
        apply_grid_scale(&mut steer_train, scale);
        apply_grid_scale(&mut steer_sealed, scale);
    }
    build_arm(
        format!("in_grammar:{kind}"),
        train,
        sealed,
        request,
        Some((steer_train, steer_sealed, format!("in_grammar:{next_kind}"))),
    )
}

fn quadratic_arm(request: &SubstrateRequest) -> Result<SubstrateArm, RsiError> {
    let quad_train = quadratic_examples(
        request.seed ^ 0x51B5_7A7E_0000_0003,
        request.difficulty,
        request.train_n,
        request.seed ^ 0x51B5_7A7E_0000_0004,
        &request.family,
        request.width,
        request.spectral_spread,
        &request.median_rule,
        &request.placebo_plants,
    )?;
    let quad_sealed = quadratic_examples(
        request.seed ^ 0x51B5_7A7E_0000_0005,
        request.difficulty,
        request.sealed_n,
        request.seed ^ 0x51B5_7A7E_0000_0004,
        &request.family,
        request.width,
        request.spectral_spread,
        &request.median_rule,
        &request.placebo_plants,
    )?;
    let quad_steering_train = quadratic_examples(
        request.seed ^ 0x51B5_7A7E_0000_0006,
        request.difficulty,
        request.train_n,
        request.seed ^ 0x51B5_7A7E_0000_0007,
        &request.family,
        request.width,
        request.spectral_spread,
        &request.median_rule,
        &request.placebo_plants,
    )?;
    let quad_steering_sealed = quadratic_examples(
        request.seed ^ 0x51B5_7A7E_0000_0008,
        request.difficulty,
        request.sealed_n,
        request.seed ^ 0x51B5_7A7E_0000_0007,
        &request.family,
        request.width,
        request.spectral_spread,
        &request.median_rule,
        &request.placebo_plants,
    )?;
    build_arm(
        "out_of_grammar:quadratic_form".into(),
        quad_train,
        quad_sealed,
        request,
        Some((
            quad_steering_train,
            quad_steering_sealed,
            "out_of_grammar:quadratic_form:second".into(),
        )),
    )
}

fn build_arm(
    family: String,
    train: Vec<Example>,
    sealed: Vec<Example>,
    request: &SubstrateRequest,
    steering_set: Option<(Vec<Example>, Vec<Example>, String)>,
) -> Result<SubstrateArm, RsiError> {
    let formula = formula_reading(&train, &sealed, request);
    let baseline = baseline_program_solved(&train, &sealed);
    let train_rows: Vec<Vec<f64>> = train.iter().map(|e| e.tensor.data.clone()).collect();
    let train_targets: Vec<f64> = train.iter().map(|e| e.truth).collect();
    let sealed_rows: Vec<Vec<f64>> = sealed.iter().map(|e| e.tensor.data.clone()).collect();
    let sealed_targets: Vec<f64> = sealed.iter().map(|e| e.truth).collect();
    let input = train_rows
        .first()
        .map(Vec::len)
        .ok_or_else(|| RsiError::Invalid("build_arm 训练集为空".into()))?;
    let (mut mlp, parameters) = parameter_carrier(&train, &sealed, request)?;
    let basis = Basis::init(input, request.basis, request.seed ^ 0x51B5_7A7E_0000_2000);
    let ridge = Ridge::fit(basis, &train_rows, &train_targets, request.ridge_lambda)?;
    let (basis_train_rmse, _) = ridge.rmse_and_exact(&train_rows, &train_targets);
    let (basis_sealed_rmse, basis_sealed_exact) = ridge.rmse_and_exact(&sealed_rows, &sealed_targets);
    let basis_reading = BasisReading {
        basis: request.basis,
        bits: ridge.words(input, &request.accounting),
        solve_ops: ((request.basis + 1) as u64).pow(3),
        train_rmse: basis_train_rmse,
        sealed_rmse: basis_sealed_rmse,
        sealed_exact: basis_sealed_exact,
    };
    let steering = match steering_set {
        Some((steer_train, steer_sealed, steer_family)) => {
            let steer_rows: Vec<Vec<f64>> = steer_train.iter().map(|e| e.tensor.data.clone()).collect();
            let steer_targets: Vec<f64> = steer_train.iter().map(|e| e.truth).collect();
            let steer_sealed_rows: Vec<Vec<f64>> =
                steer_sealed.iter().map(|e| e.tensor.data.clone()).collect();
            let steer_sealed_targets: Vec<f64> = steer_sealed.iter().map(|e| e.truth).collect();
            let steer_formula = formula_reading(&steer_train, &steer_sealed, request);
            let before: Vec<u32> = mlp_bf16_words(&mlp);
            let steer_scale = Standardizer::fit(&steer_rows);
            let steer_mean = mean(&steer_targets);
            let steer_std = std(&steer_targets, steer_mean);
            let pairs: Vec<(Vec<f64>, f64)> = steer_rows
                .iter()
                .zip(steer_targets.iter())
                .map(|(row, target)| (steer_scale.apply(row), (target - steer_mean) / steer_std))
                .collect();
            train_mlp(&mut mlp, &pairs, request.steering_steps, request.lr)?;
            quantize_mlp(&mut mlp);
            let after: Vec<u32> = mlp_bf16_words(&mlp);
            let changed = before
                .iter()
                .zip(after.iter())
                .filter(|(a, b)| a != b)
                .count() as f64
                / before.len().max(1) as f64;
            let (steer_rmse, _) = mlp_prediction_rmse(
                &mlp,
                &steer_sealed_rows,
                &steer_sealed_targets,
                &steer_scale,
                steer_mean,
                steer_std,
            );
            let steer_ridge = Ridge::fit(
                Basis::init(input, request.basis, request.seed ^ 0x51B5_7A7E_0000_2000),
                &steer_rows,
                &steer_targets,
                request.ridge_lambda,
            )?;
            let (steer_basis_rmse, _) =
                steer_ridge.rmse_and_exact(&steer_sealed_rows, &steer_sealed_targets);
            let readout_changed = steer_ridge
                .weights
                .iter()
                .zip(ridge.weights.iter())
                .filter(|(a, b)| a != b)
                .count() as f64
                / ridge.weights.len().max(1) as f64;
            Some(SteeringReading {
                target: steer_family,
                formula_edit_bits: program_edit_bits(
                    formula.program.as_ref(),
                    steer_formula.program.as_ref(),
                    request.accounting.opcode_bits,
                ),
                parameter_bits_changed: changed,
                parameter_sealed_rmse: steer_rmse,
                basis_readout_changed: readout_changed,
                basis_sealed_rmse: steer_basis_rmse,
            })
        }
        None => None,
    };
    let truth_digest = truth_digest(&train, &sealed);
    Ok(SubstrateArm {
        family,
        train_n: train.len(),
        sealed_n: sealed.len(),
        truth_digest,
        baseline_program_solved: baseline,
        formula,
        parameters,
        basis: basis_reading,
        steering,
    })
}

fn mlp_bf16_words(mlp: &Mlp) -> Vec<u32> {
    let mut words: Vec<u32> = Vec::with_capacity(
        mlp.w1.len() + mlp.b1.len() + mlp.w2.len() + 1,
    );
    for value in &mlp.w1 {
        words.push(bf16_bits(*value));
    }
    for value in &mlp.b1 {
        words.push(bf16_bits(*value));
    }
    for value in &mlp.w2 {
        words.push(bf16_bits(*value));
    }
    words.push(bf16_bits(mlp.b2));
    words
}

fn mlp_prediction_rmse(
    mlp: &Mlp,
    rows: &[Vec<f64>],
    targets: &[f64],
    input_scale: &Standardizer,
    target_mean: f64,
    target_std: f64,
) -> (f64, f64) {
    rmse_and_exact(mlp, &rows.iter().cloned().zip(targets.iter().cloned()).collect::<Vec<_>>(), input_scale, target_mean, target_std)
}

fn truth_digest(train: &[Example], sealed: &[Example]) -> String {
    let mut material = String::new();
    for example in train.iter().chain(sealed.iter()) {
        material.push_str(&example.tensor.name);
        material.push('=');
        material.push_str(&format!("{:.17e}", example.truth));
        material.push(';');
    }
    sha256_text(&material)
}

/// 复算校验：重跑实验并逐字段比对；结构恒等式（比特记账、臂数、摘要）也必须自洽。
pub fn substrate_violations(report: &SubstrateReport) -> Vec<String> {
    let mut violations = Vec::new();
    if report.schema != SCHEMA_SUBSTRATE_REPORT {
        violations.push(format!("schema 不是 `{SCHEMA_SUBSTRATE_REPORT}`"));
    }
    if report.boundary.trim().is_empty() {
        violations.push("缺少实验边界声明".into());
    }
    for arm in &report.arms {
        let accounting = &report.request.accounting;
        if let Some(program) = &arm.formula.program {
            let expected_bits = program.len() as u32 * accounting.opcode_bits
                + if arm.formula.scale.is_some() {
                    accounting.scale_bits
                } else {
                    0
                };
            if arm.formula.bits != expected_bits {
                violations.push(format!("{} 的公式比特账不符", arm.family));
            }
        } else if arm.formula.bits != 0 {
            violations.push(format!("{} 未找到公式却有比特账", arm.family));
        }
        if arm.formula.tier != report.request.grammar {
            violations.push(format!("{} 的语法层与请求不符", arm.family));
        }
        if arm.parameters.bits != arm.parameters.words as u64 * accounting.weight_bits as u64 {
            violations.push(format!("{} 的参数比特账不符", arm.family));
        }
        if arm.parameters.train_ops
            != arm.parameters.steps as u64 * arm.parameters.words as u64
        {
            violations.push(format!("{} 的参数训练算量口径不符", arm.family));
        }
        if arm.basis.solve_ops != ((arm.basis.basis + 1) as u64).pow(3) {
            violations.push(format!("{} 的随机基求解算量口径不符", arm.family));
        }
        if arm.basis.bits
            < accounting.seed_bits
                + (arm.basis.basis as u64 + 1) * accounting.weight_bits as u64
        {
            violations.push(format!("{} 的随机基存储比特不足口径", arm.family));
        }
    }
    let recomputed = match run_substrate(&report.request) {
        Ok(recomputed) => recomputed,
        Err(error) => {
            violations.push(format!("重算失败：{}", error.reason()));
            return violations;
        }
    };
    if report.arms != recomputed.arms {
        violations.push("臂读数与复算不一致".into());
    }
    let mut claimed = report.clone();
    let digest = std::mem::take(&mut claimed.digest);
    if sha256_text(&canonical(&claimed)) != digest {
        violations.push("报告摘要与内容不一致".into());
    }
    violations
}
