//! factor 模块的单元测试：两种探针角色、信息增益、债务杠杆、近因排他与挑战阈值。

use super::*;
use std::collections::BTreeMap;

use atlas_capability::{
    CapabilityClosureRequest, OperationPort, OperationSpec, SCHEMA_CLOSURE_REQUEST,
};

use crate::rsi::debt::inventory_debts;
use crate::rsi::proposals::{
    run_proposals, CapabilityProposal, RsiProposals, RsiProposalsRequest, SCHEMA_RSI_PROPOSALS,
};
use crate::rsi::specimen_round::Policy;
use crate::rsi::virtual_model::{VirtualModelSpec, METRIC_ACTIVATION_RANK};

fn empty_closure() -> CapabilityClosureRequest {
    CapabilityClosureRequest {
        schema: SCHEMA_CLOSURE_REQUEST.into(),
        available: vec!["atlas.seed/1".into()],
        operations: vec![],
        max_depth: 4,
        max_nodes: 16,
    }
}

fn sample_closure() -> CapabilityClosureRequest {
    CapabilityClosureRequest {
        schema: SCHEMA_CLOSURE_REQUEST.into(),
        available: vec!["atlas.input/1".into()],
        operations: vec![OperationSpec {
            id: "demo.derive".into(),
            component: "demo".into(),
            inputs: vec![OperationPort {
                role: "source".into(),
                schema: "atlas.missing/1".into(),
                required: true,
                value: None,
            }],
            constraints: vec![],
            output_schema: "atlas.derived/1".into(),
            read_only: true,
            deterministic: true,
        }],
        max_depth: 16,
        max_nodes: 256,
    }
}

fn empty_proposals() -> RsiProposals {
    run_proposals(&RsiProposalsRequest {
        closure: empty_closure(),
    })
}

fn policy() -> Policy {
    Policy {
        layout_weights: BTreeMap::from([("default".to_string(), 1.0)]),
        instrument_utility: BTreeMap::from([("probe".to_string(), 1.0)]),
    }
}

fn loop_policy() -> Policy {
    Policy {
        layout_weights: BTreeMap::from([
            ("semantic_median".into(), 1.0),
            ("spectral_structure".into(), 1.0),
            ("nonlinear_representation".into(), 1.0),
        ]),
        instrument_utility: BTreeMap::from([("greedy".into(), 1.0), ("random".into(), 0.5)]),
    }
}

fn test_model() -> VirtualModelSpec {
    let mut model = VirtualModelSpec::standard(7);
    model.substrate.train_n = 3;
    model.substrate.sealed_n = 2;
    model.substrate.steps = 2;
    if let Some(representation) = model.trained_representation.as_mut() {
        representation.steps = 1;
        representation.batch = 2;
    }
    model
}

fn outcome(
    variant: &str,
    metric: &str,
    kind: &str,
    hypothesis: &str,
    proxy: Option<f64>,
    sealed: Option<f64>,
    baseline: bool,
) -> OutcomeReading {
    OutcomeReading {
        variant: variant.into(),
        metric: metric.into(),
        kind: kind.into(),
        hypothesis: hypothesis.into(),
        proxy,
        sealed,
        split: "sealed".into(),
        is_baseline: baseline,
        status: STATUS_MEASURED.into(),
        note: "test".into(),
    }
}

fn mk_probe(id: &str, gap: &str) -> FactorProbe {
    mk_probe_with_cost(id, gap, 1.0)
}

fn mk_probe_with_cost(id: &str, gap: &str, cost: f64) -> FactorProbe {
    FactorProbe {
        factor_id: id.into(),
        domain: "storage".into(),
        role: ROLE_CONTEXT.into(),
        layout_key: String::new(),
        target_gap: gap.into(),
        edits: BTreeMap::new(),
        component_edits: BTreeMap::from([("plan".into(), "svd1".into())]),
        metric: "storage.rmse".into(),
        comparator: "lt".into(),
        cost,
        produced_schemas: vec![SCHEMA_STORAGE_REPORT.into()],
        prerequisite_schemas: Vec::new(),
        proxy_score: Some(1.0),
        intervention: INTERVENTION_COMPONENT_MEASUREMENT.into(),
        outcomes: vec![
            outcome(
                "bf16",
                "storage.rmse",
                VARIANT_HYPOTHESIS,
                "plan:bf16",
                Some(1.0),
                Some(1.0),
                true,
            ),
            outcome(
                "svd1",
                "storage.rmse",
                VARIANT_HYPOTHESIS,
                "plan:svd1",
                Some(0.8),
                Some(0.8),
                false,
            ),
        ],
        note: "test".into(),
    }
}

fn mk_identical_probe(id: &str, gap: &str) -> FactorProbe {
    let mut probe = mk_probe(id, gap);
    probe.outcomes[1].proxy = Some(1.0);
    probe.outcomes[1].sealed = Some(1.0);
    probe.note = "identical outcomes".into();
    probe
}

fn mk_measurement_probe(id: &str, hypotheses: [&str; 2], values: [f64; 2]) -> FactorProbe {
    FactorProbe {
        factor_id: id.into(),
        domain: "storage".into(),
        role: ROLE_CONTEXT.into(),
        layout_key: String::new(),
        target_gap: "measurement".into(),
        edits: BTreeMap::new(),
        component_edits: BTreeMap::from([("plan".into(), "svd1".into())]),
        metric: "storage.rmse".into(),
        comparator: "lt".into(),
        cost: 1.0,
        produced_schemas: vec![SCHEMA_STORAGE_REPORT.into()],
        prerequisite_schemas: Vec::new(),
        proxy_score: Some(values[0]),
        intervention: INTERVENTION_COMPONENT_MEASUREMENT.into(),
        outcomes: vec![
            outcome(
                "first",
                "storage.rmse",
                VARIANT_MEASUREMENT,
                hypotheses[0],
                Some(values[0]),
                Some(values[0]),
                true,
            ),
            outcome(
                "second",
                "storage.rmse",
                VARIANT_MEASUREMENT,
                hypotheses[1],
                Some(values[1]),
                Some(values[1]),
                false,
            ),
        ],
        note: "跨对象 / 定义性读数，不构成竞争假设".into(),
    }
}

fn mk_carrier(id: &str, baseline: f64, edited: f64) -> FactorProbe {
    let edits = BTreeMap::from([("median_rule".to_string(), "median_lower".to_string())]);
    let label = edit_label(&edits);
    FactorProbe {
        factor_id: id.into(),
        domain: "virtual_model".into(),
        role: ROLE_CHALLENGE_CARRIER.into(),
        layout_key: "semantic_median".into(),
        target_gap: "virtual_model.median_rule_exact".into(),
        edits,
        component_edits: BTreeMap::new(),
        metric: METRIC_FORMULA_EXACT.into(),
        comparator: "gt".into(),
        cost: 1.0,
        produced_schemas: Vec::new(),
        prerequisite_schemas: Vec::new(),
        proxy_score: Some(baseline),
        intervention: INTERVENTION_DECLARATION_EDIT.into(),
        outcomes: vec![
            outcome(
                "baseline",
                METRIC_FORMULA_EXACT,
                VARIANT_HYPOTHESIS,
                HYPOTHESIS_NULL_NO_EFFECT,
                Some(baseline),
                Some(baseline),
                true,
            ),
            outcome(
                &format!("edit:{label}"),
                METRIC_FORMULA_EXACT,
                VARIANT_HYPOTHESIS,
                &format!("edit:{label}"),
                Some(edited),
                Some(edited),
                false,
            ),
        ],
        note: "test carrier".into(),
    }
}

fn cap_prop(
    rank: usize,
    ticket: &str,
    target: &str,
    missing_inputs: Vec<String>,
    unlocks: usize,
) -> CapabilityProposal {
    CapabilityProposal {
        rank,
        ticket_id: ticket.into(),
        target_schema: target.into(),
        debt_kind: "needs_backend".into(),
        resolve_kind: "build_producer".into(),
        remedy_action: "extend_producer".into(),
        registry_handler: "handler".into(),
        authority: "proposal".into(),
        missing_inputs,
        reachable_after: String::new(),
        unlocks,
        rationale: String::new(),
    }
}

fn proposals_with(items: Vec<CapabilityProposal>, ledger: DebtLedger) -> RsiProposals {
    RsiProposals {
        schema: SCHEMA_RSI_PROPOSALS.into(),
        request: RsiProposalsRequest {
            closure: empty_closure(),
        },
        ledger,
        proposals: items,
        counts_by_remedy: BTreeMap::new(),
        proposals_digest: String::new(),
    }
}

fn ledger_with_tickets(ids: &[&str]) -> DebtLedger {
    let mut ledger = inventory_debts(&sample_closure());
    let template = ledger
        .tickets
        .first()
        .expect("闭环样例闭包应产生至少一个债务工单")
        .clone();
    ledger.tickets = ids
        .iter()
        .map(|id| {
            let mut ticket = template.clone();
            ticket.id = (*id).to_string();
            ticket.status = STATUS_OPEN.into();
            ticket
        })
        .collect();
    ledger
}

fn audit_record(
    id: &str,
    proxy_delta: Option<f64>,
    sealed_delta: Option<f64>,
    argmax_proxy: Option<&str>,
    argmax_sealed: Option<&str>,
    status: &str,
) -> FactorAuditRecord {
    FactorAuditRecord {
        factor_id: id.into(),
        round: 0,
        selected_as: None,
        information_gain: 0.0,
        information_gain_status: STATUS_MEASURED.into(),
        information_gain_evidence: String::new(),
        debt_leverage: 0.0,
        debt_leverage_evidence: String::new(),
        proxy_harm_penalty: 0.0,
        calibration_contribution: 0.0,
        total_score: 0.0,
        measured_proxy_delta: proxy_delta,
        measured_sealed_delta: sealed_delta,
        argmax_proxy: argmax_proxy.map(str::to_string),
        argmax_sealed: argmax_sealed.map(str::to_string),
        blind_spot_detected: status == BLIND_DETECTED,
        blind_spot_status: status.into(),
        blind_spot_evidence: String::new(),
    }
}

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
fn information_gain_is_zero_for_identical_and_positive_for_divergent() {
    let identical = mk_identical_probe("a", "gap");
    let identical_gain = information_gain(&identical, &policy()).expect("identical gain");
    assert_eq!(identical_gain.value, 0.0);
    assert_eq!(identical_gain.status.as_str(), "identical_outcomes");

    let divergent = mk_probe("b", "gap");
    let divergent_gain = information_gain(&divergent, &policy()).expect("divergent gain");
    assert!(
        divergent_gain.value > 0.0,
        "分歧结果必须有正信息增益，得到 {}",
        divergent_gain.value
    );
    assert_eq!(divergent_gain.status.as_str(), STATUS_MEASURED);
}

#[test]
fn debt_leverage_cost_changes_ordering() {
    let ledger = ledger_with_tickets(&["t:consumer"]);
    let proposals = proposals_with(
        vec![cap_prop(
            1,
            "t:consumer",
            "schema.consumer",
            vec![SCHEMA_STORAGE_REPORT.into()],
            2,
        )],
        ledger.clone(),
    );

    let cheap_a = mk_probe_with_cost("a", "gap_a", 1.0);
    let expensive_b = mk_probe_with_cost("b", "gap_b", 4.0);
    let (a_leverage, _) = debt_leverage(&cheap_a, &ledger, &proposals).expect("cheap a leverage");
    let (b_leverage, _) =
        debt_leverage(&expensive_b, &ledger, &proposals).expect("expensive b leverage");
    assert!(a_leverage > b_leverage, "低成本因子应得到更高杠杆");

    let expensive_a = mk_probe_with_cost("a", "gap_a", 4.0);
    let cheap_b = mk_probe_with_cost("b", "gap_b", 1.0);
    let (a_leverage, _) =
        debt_leverage(&expensive_a, &ledger, &proposals).expect("expensive a leverage");
    let (b_leverage, _) = debt_leverage(&cheap_b, &ledger, &proposals).expect("cheap b leverage");
    assert!(b_leverage > a_leverage, "成本互换后排序必须反转");
}

#[test]
fn debt_leverage_uses_downstream_depth_and_correct_direction() {
    let ledger = ledger_with_tickets(&["t:root", "t:mid", "t:leaf", "t:prereq"]);
    let proposals = proposals_with(
        vec![
            cap_prop(1, "t:root", SCHEMA_STORAGE_REPORT, Vec::new(), 0),
            cap_prop(
                2,
                "t:mid",
                "schema_mid",
                vec![SCHEMA_STORAGE_REPORT.into()],
                1,
            ),
            cap_prop(3, "t:leaf", "schema_leaf", vec!["schema_mid".into()], 2),
            cap_prop(4, "t:prereq", SCHEMA_STORAGE_REQUEST, Vec::new(), 5),
        ],
        ledger.clone(),
    );

    let mut root = mk_probe("root", "schema_root");
    root.produced_schemas = vec![SCHEMA_STORAGE_REPORT.into()];
    let (root_leverage, root_evidence) =
        debt_leverage(&root, &ledger, &proposals).expect("root leverage");
    assert!(root_leverage > 0.0);
    assert!(root_evidence.contains("深度="));

    let mut unrelated = mk_probe("unrelated", "schema_other");
    unrelated.produced_schemas.clear();
    let (unrelated_leverage, _) =
        debt_leverage(&unrelated, &ledger, &proposals).expect("unrelated leverage");
    assert_eq!(unrelated_leverage, 0.0);

    // 反向对照：probe 的 prerequisite 不是提案的 missing_input，不能算作满足。
    let mut wrong_direction = mk_probe("wrong", "schema_x");
    wrong_direction.produced_schemas.clear();
    wrong_direction
        .prerequisite_schemas
        .push("schema_probe_prereq".into());
    let (wrong_leverage, _) =
        debt_leverage(&wrong_direction, &ledger, &proposals).expect("wrong leverage");
    assert_eq!(wrong_leverage, 0.0);

    // 正确方向：提案产出 probe 的 prerequisite，probe 作为消费者随之解锁。
    let mut consumer = mk_probe("consumer", "schema_consumer");
    consumer.produced_schemas.clear();
    consumer
        .prerequisite_schemas
        .push(SCHEMA_STORAGE_REQUEST.into());
    let (consumer_leverage, _) =
        debt_leverage(&consumer, &ledger, &proposals).expect("consumer leverage");
    assert!(consumer_leverage > 0.0);
}

#[test]
fn blind_spot_detects_delta_and_argmax_mismatch() {
    let current = mk_identical_probe("a", "gap");

    let delta_history = vec![audit_record(
        "a",
        Some(0.5),
        Some(-0.01),
        Some("bf16"),
        Some("bf16"),
        BLIND_DETECTED,
    )];
    let delta = blind_spot_analysis(&current, &delta_history).expect("delta analysis");
    assert!(delta.detected);
    assert_eq!(delta.status, BLIND_DETECTED);
    assert!(delta.penalty > 0.0);

    let argmax_history = vec![audit_record(
        "a",
        Some(0.0),
        Some(0.0),
        Some("bf16"),
        Some("svd1"),
        BLIND_NONE,
    )];
    let argmax = blind_spot_analysis(&current, &argmax_history).expect("argmax analysis");
    assert!(argmax.detected);
    assert!(argmax.evidence.contains("argmax_proxy"));

    let clean_history = vec![audit_record(
        "a",
        Some(0.0),
        Some(0.0),
        Some("svd1"),
        Some("svd1"),
        BLIND_NONE,
    )];
    let clean = blind_spot_analysis(&current, &clean_history).expect("clean analysis");
    assert!(!clean.detected);
    assert_eq!(clean.status.as_str(), BLIND_NONE);
}

#[test]
fn invalid_or_non_finite_inputs_are_rejected() {
    let base = empty_proposals();
    let ledger = base.ledger.clone();
    let model = VirtualModelSpec::standard(7);

    let mut nan_cost = mk_carrier("a", 1.0, 0.8);
    nan_cost.cost = f64::NAN;
    assert!(matches!(
        select_research_round(&[nan_cost], &ledger, &base, &policy(), &[], &model, 1),
        Err(RsiError::Invalid(_))
    ));

    let mut inf_outcome = mk_carrier("a", 1.0, 0.8);
    inf_outcome.outcomes[1].sealed = Some(f64::INFINITY);
    assert!(matches!(
        select_research_round(&[inf_outcome], &ledger, &base, &policy(), &[], &model, 1),
        Err(RsiError::Invalid(_))
    ));

    let mut inf_proxy = mk_carrier("a", 1.0, 0.8);
    inf_proxy.proxy_score = Some(f64::INFINITY);
    assert!(matches!(
        select_research_round(&[inf_proxy], &ledger, &base, &policy(), &[], &model, 1),
        Err(RsiError::Invalid(_))
    ));

    let mut bad_comparator = mk_carrier("a", 1.0, 0.8);
    bad_comparator.comparator = "approx".into();
    assert!(matches!(
        select_research_round(&[bad_comparator], &ledger, &base, &policy(), &[], &model, 1),
        Err(RsiError::Invalid(_))
    ));

    let mut empty_metric = mk_carrier("a", 1.0, 0.8);
    empty_metric.metric.clear();
    assert!(matches!(
        select_research_round(&[empty_metric], &ledger, &base, &policy(), &[], &model, 1),
        Err(RsiError::Invalid(_))
    ));

    let duplicate = vec![mk_carrier("a", 1.0, 0.8), mk_carrier("a", 1.0, 0.4)];
    assert!(matches!(
        select_research_round(&duplicate, &ledger, &base, &policy(), &[], &model, 1),
        Err(RsiError::Invalid(_))
    ));
}

#[test]
fn tie_break_and_audit_order_are_stable() {
    let base = empty_proposals();
    let ledger = base.ledger.clone();
    let model = VirtualModelSpec::standard(7);
    let probes = vec![
        mk_carrier("carrier.b", 1.0, 0.8),
        mk_carrier("carrier.a", 1.0, 0.8),
    ];

    let selection = select_research_round(&probes, &ledger, &base, &policy(), &[], &model, 1)
        .expect("tie select");
    assert_eq!(selection.carrier.factor_id, "carrier.a");

    let order: Vec<&str> = selection
        .summary
        .audit_trail
        .iter()
        .map(|record| record.factor_id.as_str())
        .collect();
    assert_eq!(order, vec!["carrier.a", "carrier.b"]);

    let reversed = vec![
        mk_carrier("carrier.a", 1.0, 0.8),
        mk_carrier("carrier.b", 1.0, 0.8),
    ];
    let selection_reversed =
        select_research_round(&reversed, &ledger, &base, &policy(), &[], &model, 1)
            .expect("reversed tie select");
    assert_eq!(selection_reversed.carrier.factor_id, "carrier.a");
    assert_eq!(
        selection.summary.audit_trail,
        selection_reversed.summary.audit_trail
    );
}

#[test]
fn challenge_threshold_comes_from_selected_measured_baseline() {
    let base = empty_proposals();
    let ledger = base.ledger.clone();
    let model = VirtualModelSpec::standard(7);
    // 基线 1.0，编辑后 0.8：lt，阈值 = 1.0 + 0.5 × (0.8 − 1.0) = 0.9。
    let probes = vec![mk_carrier("carrier.a", 1.0, 0.8)];

    let selection = select_research_round(&probes, &ledger, &base, &policy(), &[], &model, 1)
        .expect("challenge select");
    assert_eq!(selection.challenge.threshold, 0.9);
    assert_eq!(selection.challenge.comparator.as_str(), "lt");
    assert_eq!(
        selection.summary.challenge_scope.as_str(),
        INTERVENTION_DECLARATION_EDIT
    );
    assert!(selection.challenge.falsifier.contains("一半"));
    assert!(selection
        .summary
        .challenge_evidence
        .contains("baseline=1.000000"));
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

#[test]
fn carrier_threshold_is_direction_aware() {
    let base = empty_proposals();
    let ledger = base.ledger.clone();
    let model = VirtualModelSpec::standard(7);

    let down = mk_carrier("carrier.down", 1.0, 0.8);
    let down_selection =
        select_research_round(&[down.clone()], &ledger, &base, &policy(), &[], &model, 1)
            .expect("down selection");
    assert_eq!(down_selection.challenge.comparator, "lt");
    assert!((down_selection.challenge.threshold - 0.9).abs() < 1e-12);

    let up = mk_carrier("carrier.up", 0.2, 0.6);
    let up_selection = select_research_round(&[up], &ledger, &base, &policy(), &[], &model, 1)
        .expect("up selection");
    assert_eq!(up_selection.challenge.comparator, "gt");
    assert!((up_selection.challenge.threshold - 0.4).abs() < 1e-12);

    let equal = mk_carrier("carrier.equal", 1.0, 1.0);
    assert!(!carrier_challengeable(&equal));
    assert!(matches!(
        select_research_round(&[equal], &ledger, &base, &policy(), &[], &model, 1),
        Err(RsiError::Invalid(_))
    ));
}

#[test]
fn recency_exclusion_moves_research_frontier() {
    let base = empty_proposals();
    let ledger = base.ledger.clone();
    let model = VirtualModelSpec::standard(7);
    // A 的封存分歧更大，原始信息增益更高；B 效应很小。
    let probes = vec![
        mk_carrier("carrier.a", 1.0, 0.0),
        mk_carrier("carrier.b", 1.0, 0.95),
    ];

    let mut previous = audit_record(
        "carrier.a",
        Some(0.0),
        Some(0.0),
        Some("baseline"),
        Some("baseline"),
        BLIND_NONE,
    );
    previous.round = 9;
    previous.selected_as = Some(ROLE_CHALLENGE_CARRIER.into());
    let history = vec![previous];

    // 窗口 = 载体候选数 2；第 10 轮距第 9 轮只有 1 轮，A 被排除。
    let near = select_research_round(&probes, &ledger, &base, &policy(), &history, &model, 10)
        .expect("near selection");
    assert_eq!(near.carrier.factor_id, "carrier.b");
    let near_record = near
        .summary
        .audit_trail
        .iter()
        .find(|record| record.factor_id == "carrier.b")
        .expect("carrier.b record");
    assert_eq!(
        near_record.selected_as.as_deref(),
        Some(ROLE_CHALLENGE_CARRIER)
    );
    assert_eq!(near_record.round, 10);

    // 第 12 轮距第 9 轮为 3，超出窗口，A 重新可选且原始增益更高。
    let far = select_research_round(&probes, &ledger, &base, &policy(), &history, &model, 12)
        .expect("far selection");
    assert_eq!(far.carrier.factor_id, "carrier.a");
}

#[test]
fn cross_object_and_definitional_gain_is_zero() {
    let cross = mk_measurement_probe("cross", ["rank1", "rank2"], [1.0, 0.5]);
    let cross_gain = information_gain(&cross, &policy()).expect("cross gain");
    assert_eq!(cross_gain.value, 0.0);
    assert_eq!(
        cross_gain.status.as_str(),
        "insufficient_competing_hypotheses"
    );

    let definitional =
        mk_measurement_probe("definitional", ["median_lower", "median_upper"], [3.0, 5.0]);
    let definitional_gain = information_gain(&definitional, &policy()).expect("definitional gain");
    assert_eq!(definitional_gain.value, 0.0);
    assert_eq!(
        definitional_gain.status.as_str(),
        "insufficient_competing_hypotheses"
    );

    let same_hypothesis = mk_measurement_probe("same", ["law:x", "law:x"], [1.0, 2.0]);
    let same_gain = information_gain(&same_hypothesis, &policy()).expect("same gain");
    assert_eq!(same_gain.value, 0.0);
    assert_eq!(
        same_gain.status.as_str(),
        "insufficient_competing_hypotheses"
    );
}

#[test]
fn produced_schemas_matches_proposal_missing_inputs() {
    let ledger = ledger_with_tickets(&["t:consumer"]);
    let proposals = proposals_with(
        vec![cap_prop(
            1,
            "t:consumer",
            "schema.consumer",
            vec![SCHEMA_STORAGE_REPORT.into()],
            2,
        )],
        ledger.clone(),
    );
    let mut probe = mk_probe_with_cost("producer", "unrelated_gap_name", 2.0);
    probe.produced_schemas = vec![SCHEMA_STORAGE_REPORT.into()];
    let (leverage, evidence) =
        debt_leverage(&probe, &ledger, &proposals).expect("produced schema leverage");
    assert!(leverage > 0.0);
    assert!(evidence.contains("探针生产"));
}

#[test]
fn unknown_ticket_id_returns_error() {
    let ledger = ledger_with_tickets(&["t:known"]);
    let proposals = proposals_with(
        vec![cap_prop(
            1,
            "t:unknown",
            "schema.consumer",
            vec![SCHEMA_STORAGE_REPORT.into()],
            1,
        )],
        ledger.clone(),
    );
    let probe = mk_probe("producer", "gap");
    let error = debt_leverage(&probe, &ledger, &proposals).expect_err("未知工单必须失败");
    assert!(error.reason().contains("不在台账"));
}

#[test]
fn two_calls_are_field_equal() {
    let base = empty_proposals();
    let ledger = base.ledger.clone();
    let model = VirtualModelSpec::standard(7);
    let probes = vec![
        mk_carrier("carrier.a", 1.0, 0.6),
        mk_probe("context.b", "gap"),
    ];

    let first = select_research_round(&probes, &ledger, &base, &policy(), &[], &model, 1)
        .expect("first selection");
    let second = select_research_round(&probes, &ledger, &base, &policy(), &[], &model, 1)
        .expect("second selection");
    assert_eq!(first, second);
}

// 保留旧测试里对指标名的引用，确保公共常量仍被真实使用。
#[test]
fn metric_constants_remain_available() {
    assert!(!METRIC_ACTIVATION_RANK.is_empty());
}
