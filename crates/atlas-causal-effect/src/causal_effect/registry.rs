//! 契约 / 注册表骨架与无执行后端的诚实延迟态。

use std::collections::BTreeMap;

use super::types::{Provenance, Readout, Reference, Status, Uncertainty};
use crate::SCHEMA_CAUSAL_EFFECT;

// --------------------------------------------------------------------------- //
// 契约 / 注册表骨架（数据，不是 CLI 分支）。经 Catalog::discover() 发现。
// --------------------------------------------------------------------------- //

/// 一个 operation 的端口骨架：`(port_name, kind, direction)`。
pub type Port = (&'static str, &'static str, &'static str);

/// 一个 operation 的契约骨架。
#[derive(Debug, Clone, PartialEq)]
pub struct OpContract {
    /// operation id。
    pub operation: &'static str,
    /// `@effect=read`（测量，不是行动）。
    pub effect: &'static str,
    /// 输入端口。
    pub inputs: Vec<Port>,
    /// 输出端口。
    pub outputs: Vec<Port>,
    /// 级别：L1 raw / L2 derived / L3 composite。
    pub level: &'static str,
}

/// 组件契约。`causal_effect.patch_effect` 是填 Y14 `MechanismCandidate.effect`
/// 的 L1 生产者；其余是 L2/L3。
pub fn contract() -> Vec<OpContract> {
    vec![
        OpContract {
            operation: "causal_effect.patch_effect",
            effect: "read",
            inputs: vec![
                ("model", "atlas.model_ref/1", "in"),
                ("patch_spec", "atlas.causal_patch_spec/1", "in"),
                ("readout_node", "atlas.pathway_ref/1", "in"),
                ("control_spec", "atlas.causal_patch_spec/1", "in"),
            ],
            outputs: vec![
                ("effect", SCHEMA_CAUSAL_EFFECT, "out"),
                ("witness", "atlas.observation_witness/1", "out"),
            ],
            level: "L1",
        },
        OpContract {
            operation: "causal_effect.path_effect",
            effect: "read",
            inputs: vec![
                ("model", "atlas.model_ref/1", "in"),
                ("path_spec", "atlas.causal_patch_spec/1", "in"),
                ("readout_node", "atlas.pathway_ref/1", "in"),
            ],
            outputs: vec![("path_effect", SCHEMA_CAUSAL_EFFECT, "out")],
            level: "L1",
        },
        OpContract {
            operation: "causal_effect.decompose",
            effect: "read",
            inputs: vec![
                ("total", SCHEMA_CAUSAL_EFFECT, "in"),
                ("direct", SCHEMA_CAUSAL_EFFECT, "in"),
                ("indirect", SCHEMA_CAUSAL_EFFECT, "in"),
            ],
            outputs: vec![("residual", SCHEMA_CAUSAL_EFFECT, "out")],
            level: "L2",
        },
        OpContract {
            operation: "causal_effect.abstraction_check",
            effect: "read",
            inputs: vec![
                ("low_readouts", SCHEMA_CAUSAL_EFFECT, "in"),
                ("high_model", "atlas.causal_model/1", "in"),
                ("alignment", "atlas.causal_alignment/1", "in"),
            ],
            outputs: vec![("iia", "atlas.causal_iia/1", "out")],
            level: "L3",
        },
        OpContract {
            operation: "causal_effect.circuit_faithfulness",
            effect: "read",
            inputs: vec![
                ("full_effect", SCHEMA_CAUSAL_EFFECT, "in"),
                ("circuit_effect", SCHEMA_CAUSAL_EFFECT, "in"),
            ],
            outputs: vec![("faithfulness", "atlas.causal_faithfulness/1", "out")],
            level: "L3",
        },
    ]
}

/// 注册表骨架（operation → 输出个数），数据驱动的发现风格。
pub fn registry_summary() -> BTreeMap<String, usize> {
    let mut m = BTreeMap::new();
    for op in contract() {
        *m.entry(op.operation.to_string()).or_insert(0) += op.outputs.len();
    }
    m
}

/// 无执行后端时的诚实延迟态：保留已算出的部分。
pub fn needs_backend_no_executor(computed: Vec<String>) -> Status {
    Status::NeedsBackend {
        missing: "a forward-with-patch executor (extend intervention.py with an interchange/path "
            .to_string()
            + "patch primitive) and a readout producer; no real model loaded",
        reachable: "L1 patch_effect/path_effect on a real model -> L2 decompose -> L3 IIA/faithfulness"
            .to_string(),
        computed,
    }
}

/// 由效应样本摘要构造四元组读数（与 numpy 输出同构）。
pub fn readout_from_summary(
    value: f64,
    ci: (f64, f64),
    null_half: f64,
    provenance: Provenance,
) -> Readout {
    Readout {
        value: Some(value),
        reference: Reference::Control {
            value: 0.0,
            null_half_width: null_half,
        },
        uncertainty: Uncertainty::Ci95 {
            lo: ci.0,
            hi: ci.1,
            method: None,
        },
        provenance,
    }
}
