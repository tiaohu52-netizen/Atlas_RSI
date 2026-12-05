//! 测试夹具：构造假设空间、读数与实验结果的公共助手。

use atlas_core::{BundleKind, Caliber, Scope, Unit};
use serde_json::Map;

use crate::{
    ExperimentOutcome, Factor, FactorRole, FactorValue, HypothesisSpace, InterventionRequest,
    Readout,
};

// -----------------------------------------------------------------------
// 测试夹具
// -----------------------------------------------------------------------

pub(super) fn text(value: &str) -> FactorValue {
    FactorValue::Text(value.to_string())
}

pub(super) fn sample_space() -> HypothesisSpace {
    HypothesisSpace::new(vec![
        Factor {
            name: "adapter".to_string(),
            values: vec![text("none"), text("lora.s2000")],
            role: FactorRole::Adapter,
        },
        Factor {
            name: "base_bits".to_string(),
            values: vec![FactorValue::Int(8), FactorValue::Int(4)],
            role: FactorRole::Bits,
        },
    ])
    .expect("空间合法")
}

pub(super) fn sample_caliber(rowset: &str, n: u64) -> Caliber {
    Caliber {
        estimator: "atlas_forward.run_row".to_string(),
        rowset: rowset.to_string(),
        n,
        aggregation: "mean_over_rows(mean_over_positions)".to_string(),
        scope: Scope::NotApplicable,
        extra: Map::new(),
    }
}

pub(super) fn sample_readout(key: &str, rowset: &str, values: Vec<f64>) -> Readout {
    let shape = vec![values.len() as u64];
    Readout {
        key: key.to_string(),
        kind: BundleKind::Vector,
        unit: Unit::Count,
        shape,
        values,
        caliber: sample_caliber(rowset, 32),
        source: None,
    }
}

pub(super) fn base_request() -> InterventionRequest {
    InterventionRequest::new("bonsai2:2000")
}

pub(super) fn outcome(score: f64) -> ExperimentOutcome {
    ExperimentOutcome {
        score,
        arms: Vec::new(),
        snapshot_digests: Vec::new(),
        deltas: Vec::new(),
        gpu_sec: 1,
        rows: 4,
        created: "2026-10-21T13:00:00+0800".to_string(),
    }
}

