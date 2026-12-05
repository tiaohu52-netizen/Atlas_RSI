//! 基质（substrate）侧的证书发射点。

use std::collections::BTreeSet;

use serde_json::{json, Value};

use crate::rsi::env::RsiError;
use crate::rsi::sim::symmetric_eigenvalues;
use crate::rsi::substrate::{
    examples_from_family, in_grammar_parameter_carrier, run_substrate, Accounting, PlaceboPlant,
    SubstrateRequest, FAMILY_BLOCK, FAMILY_DENSE, GRAMMAR_LIBRARY, GRAMMAR_SCALED, MEDIAN_MEAN,
    MEDIAN_UPPER,
};
use crate::rsi::tasks::{
    close, TASK_BOTTOM_EIGEN, TASK_KINDS, TASK_MEAN_ABS, TASK_MEDIAN_EIGEN, TASK_TOP_EIGEN,
};

use super::{
    all_of, certificate, chain, expectation, measurement, metric, metric_on, rational, Emission,
};

/// 证书用的基质请求（与载体对照实验的默认读数同一口径）。
fn request() -> SubstrateRequest {
    SubstrateRequest {
        seed: 7,
        family: FAMILY_BLOCK.into(),
        grammar: GRAMMAR_LIBRARY.into(),
        scales: Vec::new(),
        width: None,
        median_rule: MEDIAN_UPPER.into(),
        accounting: Accounting {
            opcode_bits: 8,
            scale_bits: 2,
            weight_bits: 16,
            seed_bits: 64,
        },
        ridge_lambda: 1e-6,
        spectral_spread: 1.5,
        difficulty: 1,
        train_n: 24,
        sealed_n: 12,
        hidden: 6,
        basis: 24,
        steps: 120,
        lr: 0.05,
        steering_steps: 60,
        placebo_plants: Vec::new(),
    }
}

/// 载体曲线的声明配置（与 `showcase_family_separation` 同一组旋钮）。
fn showcase_request(family: &str, width: Option<usize>) -> SubstrateRequest {
    let mut request = request();
    request.seed = 20261117;
    request.family = family.into();
    request.width = width;
    request.train_n = 120;
    request.sealed_n = 60;
    request.hidden = 32;
    request.basis = 128;
    request.steps = 700;
    request.lr = 0.01;
    request.steering_steps = 0;
    request
}

/// 一次实验里每个语法内臂的公式读数。
fn formula_readings(
    experiment: &str,
    request: &SubstrateRequest,
) -> Result<Vec<Value>, RsiError> {
    let report = run_substrate(request)?;
    let mut rows = Vec::new();
    for arm in &report.arms {
        if !arm.family.starts_with("in_grammar:") {
            continue;
        }
        rows.push(measurement(
            &format!("{experiment}:{}", arm.family),
            &["in_grammar", experiment],
            json!({
                "experiment": experiment,
                "family": arm.family,
                "found": if arm.formula.found { 1 } else { 0 },
                "train_exact": if arm.formula.train_exact { 1 } else { 0 },
                "sealed_exact": rational(arm.formula.sealed_exact)?,
                "bits": arm.formula.bits,
            }),
        ));
    }
    if rows.is_empty() {
        return Err(RsiError::Invalid(format!(
            "{experiment} 没有语法内臂，公式读数无法投影"
        )));
    }
    Ok(rows)
}

/// 稠密族某一任务种类的种植真值。
fn dense_truth(kind: &str) -> Result<f64, RsiError> {
    let set = examples_from_family(
        1,
        0,
        4,
        &BTreeSet::new(),
        &[kind],
        FAMILY_DENSE,
        None,
        1.5,
        MEDIAN_UPPER,
        &[],
    )?;
    set.first()
        .map(|example| example.truth)
        .ok_or_else(|| RsiError::Invalid(format!("{kind} 没有生成样例")))
}

fn formula_sealed_exact(emission: &Emission) -> Result<Option<Value>, RsiError> {
    const CLAIM: &str = "atlas.rsi.substrate.formula_sealed_exact";
    if !emission.selects(CLAIM) {
        return Ok(None);
    }
    let mut scaled = request();
    scaled.grammar = GRAMMAR_SCALED.into();
    scaled.scales = vec![0.5, 3.0];
    let mut readings = formula_readings("scaled", &scaled)?;
    readings.extend(formula_readings("library", &request())?);
    let mut dense = request();
    dense.family = FAMILY_DENSE.into();
    readings.extend(formula_readings("dense", &dense)?);
    Ok(Some(certificate(
        CLAIM,
        "crates/atlas-recursion/src/rsi/substrate/tests.rs:51,96,186",
        expectation("1", "0"),
        all_of(vec![metric(
            &["in_grammar"],
            "sealed_exact",
            "eq",
            "1",
        )]),
        readings,
        emission,
    )))
}

fn spectral_truth_ordering(emission: &Emission) -> Result<Option<Value>, RsiError> {
    const CLAIM: &str = "atlas.rsi.substrate.spectral_truth_ordering";
    if !emission.selects(CLAIM) {
        return Ok(None);
    }
    let bottom = dense_truth(TASK_BOTTOM_EIGEN)?;
    let median = dense_truth(TASK_MEDIAN_EIGEN)?;
    let top = dense_truth(TASK_TOP_EIGEN)?;
    let mean_abs = dense_truth(TASK_MEAN_ABS)?;
    let separation = rational(1e-9)?;
    let rows = vec![
        measurement("bottom", &["dense"], json!({"truth": rational(bottom)?})),
        measurement("median", &["dense"], json!({"truth": rational(median)?})),
        measurement("top", &["dense"], json!({"truth": rational(top)?})),
        measurement(
            "mean_abs",
            &["dense"],
            json!({
                "truth": rational(mean_abs)?,
                "abs_diff_from_top": rational((mean_abs - top).abs())?,
            }),
        ),
    ];
    Ok(Some(certificate(
        CLAIM,
        "crates/atlas-recursion/src/rsi/substrate/tests.rs:246",
        expectation(&separation, "0"),
        all_of(vec![
            chain(&["bottom", "median", "top"], "truth", "lt"),
            metric_on("mean_abs", "abs_diff_from_top", "gt", &separation),
        ]),
        rows,
        emission,
    )))
}

fn median_mean_tolerance(emission: &Emission) -> Result<Option<Value>, RsiError> {
    const CLAIM: &str = "atlas.rsi.substrate.median_mean_tolerance";
    if !emission.selects(CLAIM) {
        return Ok(None);
    }
    let even = examples_from_family(
        3,
        0,
        1,
        &BTreeSet::new(),
        &[TASK_MEDIAN_EIGEN],
        FAMILY_DENSE,
        Some(4),
        1.5,
        MEDIAN_MEAN,
        &[],
    )?;
    let example = even
        .first()
        .ok_or_else(|| RsiError::Invalid("median_mean 没有生成样例".into()))?;
    let mut spectrum = symmetric_eigenvalues(&example.tensor.data, 4);
    spectrum.sort_by(f64::total_cmp);
    let recomputed = (spectrum[1] + spectrum[2]) / 2.0;
    let residual = (example.truth - recomputed).abs();
    let tolerance = 1e-6 * (1.0 + recomputed.abs());
    let close_holds = if close(example.truth, recomputed) { 1 } else { 0 };
    let row = measurement(
        "median_mean",
        &["median_eigen"],
        json!({
            "truth": rational(example.truth)?,
            "recomputed": rational(recomputed)?,
            "residual": rational(residual)?,
            "declared_tolerance": rational(tolerance)?,
            "close_holds": close_holds,
            "width": 4,
        }),
    );
    Ok(Some(certificate(
        CLAIM,
        "crates/atlas-recursion/src/rsi/substrate/tests.rs:250",
        expectation("0", &rational(tolerance)?),
        all_of(vec![metric_on(
            "median_mean",
            "close_holds",
            "eq",
            "1",
        )]),
        vec![row],
        emission,
    )))
}

fn dense_carrier_degradation(emission: &Emission) -> Result<Option<Value>, RsiError> {
    const CLAIM: &str = "atlas.rsi.substrate.dense_carrier_degradation";
    if !emission.selects(CLAIM) {
        return Ok(None);
    }
    let configs: [(&str, &str, Option<usize>); 4] = [
        ("block", FAMILY_BLOCK, None),
        ("dense", FAMILY_DENSE, None),
        ("dense_width_5", FAMILY_DENSE, Some(5)),
        ("dense_width_15", FAMILY_DENSE, Some(15)),
    ];
    let top_eigen = TASK_KINDS
        .iter()
        .position(|kind| *kind == TASK_TOP_EIGEN)
        .ok_or_else(|| RsiError::Invalid("TASK_KINDS 缺少 top_eigen".into()))?;
    let mut readings = Vec::new();
    std::thread::scope(|scope| {
        let handles: Vec<_> = configs
            .iter()
            .map(|(_, family, width)| {
                let request = showcase_request(family, *width);
                scope.spawn(move || in_grammar_parameter_carrier(top_eigen, &request))
            })
            .collect();
        for handle in handles {
            readings.push(handle.join());
        }
    });
    let mut rmse = Vec::new();
    for ((subject, _, width), result) in configs.into_iter().zip(readings) {
        let reading = result.unwrap_or_else(|payload| std::panic::resume_unwind(payload))?;
        rmse.push((
            subject.to_string(),
            reading.sealed_rmse,
            reading.bits,
            width,
        ));
    }
    let block = rmse[0].1;
    let dense = rmse[1].1;
    let mut rows = Vec::new();
    for (subject, value, bits, width) in &rmse {
        let mut fields = json!({
            "sealed_rmse": rational(*value)?,
            "bits": *bits,
            "width": match width { Some(width) => Value::from(*width), None => Value::Null },
            "ratio_vs_block": rational(*value / block)?,
        });
        if *subject == "dense" {
            fields["ratio_vs_dense"] = json!(rational(*value / dense)?);
        }
        if *subject == "dense_width_15" {
            fields["ratio_vs_dense"] = json!(rational(*value / dense)?);
        }
        rows.push(measurement(subject, &["carrier"], fields));
    }
    Ok(Some(certificate(
        CLAIM,
        "crates/atlas-recursion/src/rsi/substrate/tests.rs:366,367",
        expectation(&rational(2.0)?, "0"),
        all_of(vec![
            metric_on("dense", "ratio_vs_block", "gt", &rational(2.0)?),
            metric_on("dense_width_15", "ratio_vs_dense", "gt", &rational(1.0)?),
        ]),
        rows,
        emission,
    )))
}

fn zeroing_sites(emission: &Emission) -> Result<Option<Value>, RsiError> {
    const CLAIM: &str = "atlas.rsi.substrate.zeroing_sites";
    if !emission.selects(CLAIM) {
        return Ok(None);
    }
    let mut dense = request();
    dense.family = FAMILY_DENSE.into();
    dense.width = Some(4);
    let kinds = [TASK_TOP_EIGEN];
    let generate = |plants: &[PlaceboPlant]| {
        examples_from_family(
            11,
            dense.difficulty,
            4,
            &BTreeSet::new(),
            &kinds,
            dense.family.as_str(),
            dense.width,
            dense.spectral_spread,
            dense.median_rule.as_str(),
            plants,
        )
    };
    let bare = generate(&[])?;
    let dead = PlaceboPlant::from_kind("dead-path", "weight_zero")?;
    let planted = generate(&[dead])?;
    let mismatched_bits = planted
        .iter()
        .zip(bare.iter())
        .filter(|(left, right)| left.truth.to_bits() != right.truth.to_bits())
        .count();
    let mut attenuating = PlaceboPlant::from_kind("attenuating", "resolution_bounded")?;
    attenuating.weight = Some(1e-3);
    let perturbed = generate(&[attenuating])?;
    let shift = perturbed
        .iter()
        .zip(bare.iter())
        .map(|(left, right)| left.truth - right.truth)
        .sum::<f64>()
        / perturbed.len() as f64;
    let residual = perturbed
        .iter()
        .zip(bare.iter())
        .map(|(left, right)| (left.truth - shift - right.truth).abs())
        .fold(0.0f64, f64::max);
    let rows = vec![
        measurement(
            "dead_path",
            &["injection_point"],
            json!({
                "examples": bare.len(),
                "mismatched_bits": mismatched_bits,
            }),
        ),
        measurement(
            "midpath",
            &["midpath"],
            json!({
                "examples": bare.len(),
                "mean_shift": rational(shift)?,
                "residual": rational(residual)?,
            }),
        ),
    ];
    Ok(Some(certificate(
        CLAIM,
        "crates/atlas-recursion/src/rsi/substrate/tests.rs:486",
        expectation("0", "0"),
        all_of(vec![
            metric_on("dead_path", "mismatched_bits", "eq", "0"),
            metric_on("midpath", "residual", "gt", "0"),
        ]),
        rows,
        emission,
    )))
}

/// 基质侧的全部证书。
pub(super) fn claims(emission: &Emission) -> Result<Vec<Value>, RsiError> {
    let mut claims = Vec::new();
    for claim in [
        formula_sealed_exact(emission)?,
        spectral_truth_ordering(emission)?,
        median_mean_tolerance(emission)?,
        dense_carrier_degradation(emission)?,
        zeroing_sites(emission)?,
    ] {
        if let Some(claim) = claim {
            claims.push(claim);
        }
    }
    Ok(claims)
}
