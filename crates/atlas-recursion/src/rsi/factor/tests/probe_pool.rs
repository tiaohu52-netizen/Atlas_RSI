//! 探针池职责的测试：五条信号域的探针、两种角色分离与公开指标常量。

use super::super::*;
use super::support::*;
use crate::rsi::proposals::{run_proposals, RsiProposalsRequest};

#[test]
fn gather_is_deterministic_across_five_signals() {
    let model = test_model();
    let proposals = empty_proposals();
    let ledger = proposals.ledger.clone();
    let history: Vec<FactorAuditRecord> = Vec::new();

    let (first_probes, first_signals) =
        gather_factor_probes(11, &model, &ledger, &proposals, &policy(), &history).expect("gather");
    let (second_probes, second_signals) =
        gather_factor_probes(11, &model, &ledger, &proposals, &policy(), &history).expect("gather");

    assert_eq!(first_probes, second_probes);
    assert_eq!(first_signals, second_signals);
    assert_eq!(first_probes.len(), 17);

    let domains: std::collections::BTreeSet<&str> = first_probes
        .iter()
        .map(|probe| probe.domain.as_str())
        .collect();
    for domain in FACTOR_DOMAINS {
        assert!(domains.contains(domain), "缺少信号域 {domain}");
    }

    let virtual_probes: Vec<&FactorProbe> = first_probes
        .iter()
        .filter(|probe| probe.domain == "virtual_model")
        .collect();
    assert_eq!(virtual_probes.len(), 13);
    assert!(virtual_probes.iter().any(|probe| probe.factor_id.starts_with("virtual_model.dynamic.")));
    for probe in &virtual_probes {
        assert!(
            !probe.edits.is_empty(),
            "虚拟模型因子 {} 必须带真实编辑",
            probe.factor_id
        );
        assert_eq!(probe.role, ROLE_CHALLENGE_CARRIER);
        assert!(!probe.layout_key.is_empty(), "载体必须有 layout_key");
        let edited = model.apply(&probe.edits).expect("apply edit");
        assert_ne!(
            edited.digest(),
            model.digest(),
            "因子 {} 的编辑必须是 no-op 之外的真实干预",
            probe.factor_id
        );
        assert!(
            probe
                .outcomes
                .iter()
                .any(|outcome| outcome.sealed.is_some() && outcome.is_baseline),
            "因子 {} 必须有实测基线",
            probe.factor_id
        );
        assert!(
            probe.produced_schemas.is_empty(),
            "virtual_model 没有导出契约常量，produced_schemas 必须留空"
        );
    }
    for probe in first_probes
        .iter()
        .filter(|probe| probe.role == ROLE_CONTEXT)
    {
        assert!(probe.edits.is_empty(), "上下文因子不能携带声明编辑");
        assert!(
            probe.layout_key.is_empty(),
            "上下文因子 layout_key 必须为空"
        );
    }
    for signal in first_signals.values() {
        if let Some(value) = signal.value {
            assert!(value.is_finite(), "信号值必须有限：{signal:?}");
        }
        assert!(!signal.status.is_empty(), "信号状态不能为空：{signal:?}");
    }
}

#[test]
fn carrier_and_context_are_separated_in_closed_loop_sample() {
    let model = VirtualModelSpec::standard(7);
    let proposals = run_proposals(&RsiProposalsRequest {
        closure: sample_closure(),
    });
    let ledger = proposals.ledger.clone();
    let policy = loop_policy();
    let history: Vec<FactorAuditRecord> = Vec::new();
    let round = 1u32;
    let round_seed = 7u64 ^ ((round as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let (probes, _signals) =
        gather_factor_probes(round_seed, &model, &ledger, &proposals, &policy, &history)
            .expect("gather");

    for probe in &probes {
        match probe.role.as_str() {
            ROLE_CHALLENGE_CARRIER => {
                assert!(!probe.edits.is_empty());
                assert!(!probe.layout_key.is_empty());
            }
            ROLE_CONTEXT => {
                assert!(probe.edits.is_empty());
                assert!(probe.layout_key.is_empty());
            }
            other => panic!("未注册角色 {other}"),
        }
    }

    let selection =
        select_research_round(&probes, &ledger, &proposals, &policy, &history, &model, 1)
            .expect("research selection");
    assert_eq!(selection.carrier.role, ROLE_CHALLENGE_CARRIER);
    assert!(!selection.carrier.edits.is_empty());
    assert!(!selection.challenge.edits.is_empty());
    assert!(selection.challenge.threshold.is_finite());
    assert_eq!(selection.challenge.edits, selection.carrier.edits);
    assert!(selection.challenge.metric == selection.carrier.metric);
    if let Some(context) = &selection.context {
        assert_eq!(context.role, ROLE_CONTEXT);
        assert!(context.edits.is_empty());
        assert_eq!(
            selection.summary.context_factor_id.as_deref(),
            Some(context.factor_id.as_str())
        );
    }
}

// 保留旧测试里对指标名的引用，确保公共常量仍被真实使用。
#[test]
fn metric_constants_remain_available() {
    assert!(!METRIC_ACTIVATION_RANK.is_empty());
}
