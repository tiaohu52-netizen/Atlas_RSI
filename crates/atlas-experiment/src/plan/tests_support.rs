use super::*;

/// 一个完整的预注册定义，供本 crate 的单元测试复用。
pub(crate) fn complete_definition() -> ExperimentDefinition {
    ExperimentDefinition {
        id: "kv-ab-1".into(),
        question: "donor 键值是否真的被目标模型使用".into(),
        candidates: vec!["donor 内容被使用".into(), "只是位置或长度效应".into()],
        target_effect: Some("NLL 差值 > 0 且方向稳定".into()),
        model: ModelAccess {
            model: "fixture".into(),
            access: vec!["weights".into(), "activations".into()],
            backend: Some("fixture".into()),
            missing_capabilities: Vec::new(),
        },
        splits: vec![
            Split { name: "calibration".into(), held_out: false, role: None, note: None },
            Split { name: "held_out".into(), held_out: true, role: None, note: None },
        ],
        arms: vec![
            Arm { id: "base".into(), kind: "baseline".into(), description: "no intervention".into(), control_of: None, cost_forwards: Some(8.0) },
            Arm { id: "donor_correct".into(), kind: "intervention".into(), description: "correct donor".into(), control_of: None, cost_forwards: Some(8.0) },
            Arm { id: "donor_reversed".into(), kind: "control".into(), description: "reversed order".into(), control_of: Some("donor_correct".into()), cost_forwards: Some(8.0) },
        ],
        negative_controls: vec!["donor_reversed".into()],
        sample: SamplePlan { unit: "pair".into(), planned: Some(32), basis: Some("declared".into()), seed: 7 },
        statistics: vec![
            Statistic { name: "nll_delta".into(), role: "primary".into(), unit: Some("nat/token".into()) },
            Statistic { name: "entropy".into(), role: "secondary".into(), unit: None },
        ],
        stopping_rule: Some("固定 32 对，不足不补".into()),
        success_criteria: vec!["primary 差值方向在留出集一致".into()],
        failure_criteria: vec!["负对照与正确 donor 无差别".into()],
    }
}
