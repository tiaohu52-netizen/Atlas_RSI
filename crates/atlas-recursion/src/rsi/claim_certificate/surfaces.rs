//! 决策面（协同编辑 / 发现 / 裁判）的证书发射点。

use serde_json::{json, Value};

use crate::rsi::cooperative_edit::{decide, DecisionRequest, SCHEMA_DECISION_REQUEST};
use crate::rsi::discovery::{run_discovery, RsiDiscoveryRequest};
use crate::rsi::env::{RsiError, RsiSplitSizes};
use crate::rsi::ledger::{run_rsi, RsiRequest};

use super::{
    all_of, certificate, expectation, measurement, metric, metric_on, rational, text_metric_on,
    Emission,
};

/// 协同编辑的比对请求：三个候选（左 / 右 / 合并），基线逐例相等。
fn decision_request() -> Value {
    json!({
        "schema": SCHEMA_DECISION_REQUEST,
        "phase": "validation",
        "cases": [
            {"id": "g", "split": "validation", "role": "goal", "group": "new", "weight": 1},
            {"id": "a", "split": "validation", "role": "retain", "group": "old", "weight": 1},
            {"id": "b", "split": "validation", "role": "retain", "group": "old", "weight": 1},
        ],
        "baseline": [2.0, 2.0, 2.0],
        "candidates": [
            {"id": "left", "regions": ["r"], "scale": 1, "losses": [1.8, 2.0, 2.0]},
            {"id": "right", "regions": ["s"], "scale": 1, "losses": [1.9, 2.0, 2.0]},
            {"id": "both", "regions": ["s", "r"], "scale": 1, "losses": [1.3, 1.8, 2.2]},
        ],
        "policy": {
            "min_gain": 0.01,
            "max_global_regression": 0.05,
            "max_group_regression": 0.11,
            "max_case_regression": 0.11,
            "numeric_tolerance": 0.000001,
        },
    })
}

fn cooperative_gain(emission: &Emission) -> Result<Option<Value>, RsiError> {
    const CLAIM: &str = "atlas.rsi.cooperative_edit.gain_and_worst_retention";
    if !emission.selects(CLAIM) {
        return Ok(None);
    }
    let request: DecisionRequest = serde_json::from_value(decision_request())
        .map_err(|error| RsiError::Invalid(format!("协同编辑请求无法解析：{error}")))?;
    let decision =
        decide(&request).map_err(|error| RsiError::Invalid(format!("协同编辑判定失败：{error}")))?;
    let mut rows = Vec::new();
    for candidate in &decision.candidates {
        rows.push(measurement(
            &candidate.id,
            &["candidate"],
            json!({
                "gain": rational(candidate.gain)?,
                "worst_retention": rational(candidate.worst_retention)?,
                "eligible": if candidate.eligible { 1 } else { 0 },
                "global_regression": rational(candidate.global_regression)?,
                "selected": match &decision.selected {
                    Some(id) => Value::from(id.clone()),
                    None => Value::Null,
                },
                "unit": decision.unit,
            }),
        ));
    }
    let gain_floor = rational(0.6)?;
    let retention_floor = rational(0.19)?;
    Ok(Some(certificate(
        CLAIM,
        "crates/atlas-recursion/src/rsi/cooperative_edit/tests.rs:76",
        expectation(&gain_floor, "0"),
        all_of(vec![
            metric_on("both", "gain", "gt", &gain_floor),
            metric_on("both", "worst_retention", "gt", &retention_floor),
            metric_on("both", "eligible", "eq", "0"),
            text_metric_on("left", "selected", "left"),
        ]),
        rows,
        emission,
    )))
}

fn discovery_wilson(emission: &Emission) -> Result<Option<Value>, RsiError> {
    const CLAIM: &str = "atlas.rsi.discovery.wilson_low";
    if !emission.selects(CLAIM) {
        return Ok(None);
    }
    let request = RsiDiscoveryRequest {
        seed: 7,
        difficulty: 3,
        split: RsiSplitSizes {
            train: 4,
            dev: 8,
            sealed: 10,
        },
    };
    let report = run_discovery(&request)?;
    let gap = report
        .discovered
        .iter()
        .find(|formula| formula.solves_kinds.iter().any(|kind| kind == "spectral_gap"))
        .ok_or_else(|| RsiError::Invalid("发现报告缺少 spectral_gap 公式".into()))?;
    let row = measurement(
        &gap.name,
        &["discovered"],
        json!({
            "sealed_solved": gap.sealed_solved,
            "sealed_total": gap.sealed_total,
            "wilson_low": rational(gap.wilson_low)?,
            "wilson_high": rational(gap.wilson_high)?,
            "solves_kinds": gap.solves_kinds,
        }),
    );
    Ok(Some(certificate(
        CLAIM,
        "crates/atlas-recursion/src/rsi/discovery/tests.rs:62",
        expectation("0", "0"),
        all_of(vec![metric(&["discovered"], "wilson_low", "gt", "0")]),
        vec![row],
        emission,
    )))
}

fn judge_gain(emission: &Emission) -> Result<Vec<Value>, RsiError> {
    let request = RsiRequest::capture(
        7,
        3,
        RsiSplitSizes {
            train: 40,
            dev: 60,
            sealed: 80,
        },
    )?;
    let report = run_rsi(&request)?;
    let mut rows = Vec::new();
    let youden = report.judge_gain.youden_j;
    let true_accept = report.judge_gain.true_accept_rate;
    let false_accept = report.judge_gain.false_accept_rate;
    rows.push(measurement(
        "judge_gain",
        &["judge"],
        json!({
            "judge_version": report.judge_gain.judge_version,
            "sealed_digest": report.judge_gain.sealed_digest,
            "youden_j": rational(youden)?,
            "true_accept_rate": rational(true_accept)?,
            "false_accept_rate": rational(false_accept)?,
            "discriminative": if report.judge_gain.discriminative { 1 } else { 0 },
        }),
    ));
    let mut claims = Vec::new();
    let discriminations: [(&str, &str, &str, f64); 3] = [
        (
            "atlas.rsi.judge.youden_j",
            "crates/atlas-recursion/src/rsi/tests/judge.rs:78",
            "youden_j",
            youden,
        ),
        (
            "atlas.rsi.judge.true_accept_rate",
            "crates/atlas-recursion/src/rsi/tests/judge.rs:79",
            "true_accept_rate",
            true_accept,
        ),
        (
            "atlas.rsi.judge.false_accept_rate",
            "crates/atlas-recursion/src/rsi/tests/judge.rs:80",
            "false_accept_rate",
            false_accept,
        ),
    ];
    for (claim_id, statement_ref, field, _value) in discriminations {
        if !emission.selects(claim_id) {
            continue;
        }
        let (relation, expected) = match field {
            "youden_j" => ("gt", rational(0.0)?),
            "true_accept_rate" => ("eq", rational(1.0)?),
            "false_accept_rate" => ("eq", rational(0.0)?),
            _ => ("eq", rational(0.0)?),
        };
        claims.push(certificate(
            claim_id,
            statement_ref,
            expectation(&expected, "0"),
            all_of(vec![metric_on("judge_gain", field, relation, &expected)]),
            rows.clone(),
            emission,
        ));
    }
    Ok(claims)
}

/// 决策面侧的全部证书。
pub(super) fn claims(emission: &Emission) -> Result<Vec<Value>, RsiError> {
    let mut claims = Vec::new();
    if let Some(claim) = cooperative_gain(emission)? {
        claims.push(claim);
    }
    if let Some(claim) = discovery_wilson(emission)? {
        claims.push(claim);
    }
    if emission.selects("atlas.rsi.judge.") {
        claims.extend(judge_gain(emission)?);
    }
    Ok(claims)
}
