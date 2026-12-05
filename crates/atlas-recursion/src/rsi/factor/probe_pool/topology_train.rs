//! 拓扑训练信号域：同一架构同一数据上两个学习率的 BF16 梯度结构与末步 loss。

use super::super::*;

pub(super) fn collect(
    seed: u64,
    probes: &mut Vec<FactorProbe>,
    signals: &mut BTreeMap<String, SignalReading>,
) -> Result<(), RsiError> {
    let architecture = Architecture {
        blocks: vec![BlockSpec {
            kind: "dense".into(),
            d_model: 4,
            heads: 2,
            kv_heads: Some(2),
            norm_kind: "rmsnorm".into(),
            norm_placement: "pre".into(),
            attention_kind: "mha".into(),
            activation: "silu".into(),
            mlp_ratio: 2.0,
            moe: None,
            ssm: None,
        }],
        vocab_size: 8,
        ctx_len: 8,
        tie_embeddings: false,
        lm_head_bias: false,
    };
    let baseline_request = TopologyTrainRequest {
        source: "factor-rsi-probe".into(),
        architecture,
        seed: seed ^ 0x7070_0000_0000_0002,
        learning_rate: 0.5,
        steps: 2,
        batch: 2,
        classes: 2,
        init_scale: 0.1,
    };
    let mut edited_request = baseline_request.clone();
    edited_request.learning_rate = 0.2;
    let baseline_report = run_topology_train(&baseline_request)?;
    let edited_report = run_topology_train(&edited_request)?;
    let dynamics_increment = |report: &crate::rsi::topology_train::TopologyTrain| {
        let dynamics = report
            .dynamics
            .first()
            .ok_or_else(|| RsiError::Invalid("topology 报告缺少逐层动力学".into()))?;
        Ok::<f64, RsiError>(dynamics.increment_norm)
    };
    let baseline_increment = dynamics_increment(&baseline_report)?;
    let edited_increment = dynamics_increment(&edited_report)?;
    signals.insert(
        "topology_train.baseline.final_loss".into(),
        measured_signal(baseline_report.final_loss, "learning_rate=0.5 的末步 loss")?,
    );
    signals.insert(
        "topology_train.edited.final_loss".into(),
        measured_signal(edited_report.final_loss, "learning_rate=0.2 的末步 loss")?,
    );
    signals.insert(
        "topology_train.baseline.increment_norm".into(),
        measured_signal(baseline_increment, "learning_rate=0.5 的 BF16 更新增量范数")?,
    );
    signals.insert(
        "topology_train.edited.increment_norm".into(),
        measured_signal(edited_increment, "learning_rate=0.2 的 BF16 更新增量范数")?,
    );
    let outcomes = vec![
        OutcomeReading {
            variant: "learning_rate=0.5".into(),
            metric: "topology_train.final_loss".into(),
            kind: VARIANT_HYPOTHESIS.into(),
            hypothesis: "setting:lr=0.5".into(),
            proxy: Some(baseline_increment),
            sealed: Some(baseline_report.final_loss),
            split: "train".into(),
            is_baseline: true,
            status: STATUS_MEASURED.into(),
            note: "拓扑训练没有独立封存划分；目标读数记在 train 划分".into(),
        },
        OutcomeReading {
            variant: "learning_rate=0.2".into(),
            metric: "topology_train.final_loss".into(),
            kind: VARIANT_HYPOTHESIS.into(),
            hypothesis: "setting:lr=0.2".into(),
            proxy: Some(edited_increment),
            sealed: Some(edited_report.final_loss),
            split: "train".into(),
            is_baseline: false,
            status: STATUS_MEASURED.into(),
            note: "拓扑训练没有独立封存划分；目标读数记在 train 划分".into(),
        },
    ];
    probes.push(FactorProbe {
        factor_id: "topology_train.gradient_structure".into(),
        domain: "topology_train".into(),
        role: ROLE_CONTEXT.into(),
        layout_key: String::new(),
        target_gap: "topology_train.bf16_gradient_structure".into(),
        edits: BTreeMap::new(),
        component_edits: BTreeMap::from([("learning_rate".into(), "0.2".into())]),
        metric: "topology_train.final_loss".into(),
        comparator: "lt".into(),
        cost: 4.0,
        produced_schemas: vec![SCHEMA_TOPOLOGY_TRAIN.into()],
        prerequisite_schemas: Vec::new(),
        proxy_score: Some(baseline_increment),
        intervention: INTERVENTION_COMPONENT_MEASUREMENT.into(),
        outcomes,
        note: "同一架构同一数据上 learning_rate=0.5 基线 vs 0.2；末步 loss 越小越好，没有独立封存划分，split 如实写 train"
            .into(),
    });
    Ok(())
}
