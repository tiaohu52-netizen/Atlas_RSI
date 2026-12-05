//! 虚构模型（virtual_model）侧的证书发射点。

use serde_json::{json, Value};

use crate::rsi::env::RsiError;
use crate::rsi::virtual_model::{
    observe_virtual_model, PlaceboAxis, PlaceboReading, VirtualModelSpec, PLACEBO_STATUS_MEASURED,
};

use super::{
    all_of, certificate, expectation, measurement, metric_on, rational, text_metric_on, Emission,
};

/// 证书里的 V3 轴：声明容差 1e-4 的分辨率受限轴。
const AXIS: &str = "below-resolution";
const AXIS_TOLERANCE: f64 = 1e-4;

fn reading() -> Result<PlaceboReading, RsiError> {
    let mut model = VirtualModelSpec::calibration_standard(7);
    model.placebo_axes.push(PlaceboAxis {
        name: AXIS.into(),
        kind: "resolution_bounded".into(),
        tolerance: Some(AXIS_TOLERANCE),
    });
    let observed = observe_virtual_model(&model, 7)?;
    observed
        .certificate
        .placebo_readings
        .into_iter()
        .find(|reading| reading.axis == AXIS)
        .ok_or_else(|| RsiError::Invalid(format!("证书缺少 {AXIS} 轴的读数")))
}

fn axis_measurements(reading: &PlaceboReading) -> Result<Value, RsiError> {
    let observed = reading
        .observed_effect
        .ok_or_else(|| RsiError::Invalid(format!("{AXIS} 轴没有配对效应读数")))?;
    let probe = reading
        .probe_effect
        .ok_or_else(|| RsiError::Invalid(format!("{AXIS} 轴没有权重探针读数")))?;
    Ok(measurement(
        AXIS,
        &["placebo"],
        json!({
            "axis": reading.axis,
            "kind": reading.kind,
            "status": reading.status,
            "injection": match &reading.injection {
                Some(injection) => Value::from(injection.clone()),
                None => Value::Null,
            },
            "declared_tolerance": match reading.tolerance {
                Some(value) => Value::from(rational(value)?),
                None => Value::Null,
            },
            "observed_effect": rational(observed)?,
            "abs_effect": rational(observed.abs())?,
            "probe_effect": rational(probe)?,
            "abs_probe_effect": rational(probe.abs())?,
            "expected_effect_is_null": match reading.expected_effect {
                Some(_) => 0,
                None => 1,
            },
        }),
    ))
}

fn measured_effect(emission: &Emission) -> Result<Option<Value>, RsiError> {
    const CLAIM: &str = "atlas.rsi.virtual_model.v3_measured_effect";
    if !emission.selects(CLAIM) {
        return Ok(None);
    }
    let reading = reading()?;
    let tolerance = rational(AXIS_TOLERANCE)?;
    Ok(Some(certificate(
        CLAIM,
        "crates/atlas-recursion/src/rsi/virtual_model/tests.rs:56,57",
        expectation("0", &tolerance),
        all_of(vec![
            text_metric_on(AXIS, "status", PLACEBO_STATUS_MEASURED),
            metric_on(AXIS, "expected_effect_is_null", "eq", "1"),
            metric_on(AXIS, "abs_effect", "le", &tolerance),
            metric_on(AXIS, "abs_effect", "gt", "0"),
        ]),
        vec![axis_measurements(&reading)?],
        emission,
    )))
}

fn axis_probe(emission: &Emission) -> Result<Option<Value>, RsiError> {
    const CLAIM: &str = "atlas.rsi.virtual_model.v3_axis_probe";
    if !emission.selects(CLAIM) {
        return Ok(None);
    }
    let reading = reading()?;
    Ok(Some(certificate(
        CLAIM,
        "crates/atlas-recursion/src/rsi/virtual_model/tests.rs:59",
        expectation("0", "0"),
        all_of(vec![metric_on(AXIS, "abs_probe_effect", "gt", "0")]),
        vec![axis_measurements(&reading)?],
        emission,
    )))
}

fn declared_tolerance(emission: &Emission) -> Result<Option<Value>, RsiError> {
    const CLAIM: &str = "atlas.rsi.virtual_model.v3_declared_tolerance";
    if !emission.selects(CLAIM) {
        return Ok(None);
    }
    let reading = reading()?;
    let tolerance = rational(AXIS_TOLERANCE)?;
    Ok(Some(certificate(
        CLAIM,
        "crates/atlas-recursion/src/rsi/virtual_model/tests.rs:60",
        expectation(&tolerance, "0"),
        all_of(vec![metric_on(AXIS, "declared_tolerance", "eq", &tolerance)]),
        vec![axis_measurements(&reading)?],
        emission,
    )))
}

/// 虚构模型侧的全部证书。
pub(super) fn claims(emission: &Emission) -> Result<Vec<Value>, RsiError> {
    let mut claims = Vec::new();
    for claim in [
        measured_effect(emission)?,
        axis_probe(emission)?,
        declared_tolerance(emission)?,
    ] {
        if let Some(claim) = claim {
            claims.push(claim);
        }
    }
    Ok(claims)
}
