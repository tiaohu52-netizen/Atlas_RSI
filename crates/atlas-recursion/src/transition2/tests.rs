use super::*;
use atlas_proposition::{
    accept_reference, attack_proposition, crystallize_law, define_proposition, law_reference,
    propose_revision, AcceptReferenceRequest, AttackRequest, CrystallizeRequest, DefineRequest,
    Domain, Falsifier, Measurement, ProposeRevisionRequest, Provenance, ReferenceRequest, Transfer,
    AUTHORITY_USER_RATIFIED, SCHEMA_TRANSFER, STATUS_REFUTED,
};
use serde_json::Map;
use std::collections::BTreeMap;

fn proposed_proposition(id: &str) -> Proposition {
    define_proposition(DefineRequest {
        id: id.into(),
        statement: "测试命题".into(),
        formula: "gap = f(x)".into(),
        domain: Domain {
            family: "toy".into(),
            axes: BTreeMap::new(),
        },
        falsifier: Falsifier {
            measurement: "gap".into(),
            threshold: 0.1,
            direction: "abs_gt".into(),
        },
    })
    .unwrap()
}

fn refuted_proposition(id: &str) -> Proposition {
    let mut p = proposed_proposition(id);
    p.status = STATUS_REFUTED.into();
    p
}

fn attack_on(p: &Proposition, value: f64) -> atlas_proposition::Counterexample {
    attack_proposition(AttackRequest {
        proposition: p.clone(),
        artifact: "a1".into(),
        artifact_digest: "sha256:abc".into(),
        measurement: Measurement {
            quantity: "gap".into(),
            value,
            uncertainty: Some(0.02),
        },
        expected: 1.0,
        object_axes: Default::default(),
        provenance: Provenance {
            session: "s1".into(),
            operation: "proposition.attack".into(),
        },
    })
    .unwrap()
}

fn proposal_law(id: &str) -> Law {
    let p = proposed_proposition(id);
    crystallize_law(CrystallizeRequest {
        proposition: p,
        counterexamples: vec![attack_on(&proposed_proposition(id), 1.05)],
        transfer: None,
    })
    .unwrap()
}

fn referenceable_law(id: &str) -> Law {
    let mut law = proposal_law(id);
    law.authority = AUTHORITY_USER_RATIFIED.into();
    law.transfer = Some(Transfer {
        schema: SCHEMA_TRANSFER.into(),
        anchor: "anchor".into(),
        deviation: 0.2,
        uncertainty: Some(0.05),
    });
    law
}

fn request_at(
    round: u64,
    layers: &[&str],
    propositions: Vec<Proposition>,
    laws: Vec<Law>,
    prior_report: Option<String>,
) -> RecursionRequest2 {
    RecursionRequest2 {
        schema: SCHEMA_RECURSION_REQUEST_2.into(),
        id: "cross.layer".into(),
        round,
        prior_report,
        axes: vec![crate::AxisState {
            name: "depth".into(),
            declared: vec!["1".into()],
            observed: vec!["1".into()],
            weight: 1.0,
        }],
        targets: vec![crate::TargetState {
            quantity: "metric".into(),
            required_status: "recovered".into(),
            observed_status: "recovered".into(),
            models: 1,
        }],
        population: vec![crate::SpecState {
            spec_id: "s0".into(),
            spec_digest: format!("sha256:{}", "0".repeat(64)),
            axes: BTreeMap::from([("depth".to_string(), "1".to_string())]),
            status: "validated".into(),
        }],
        candidates: vec![],
        closure: None,
        catalog_attestation: None,
        measurement_targets: vec![],
        measurement_basis_request: None,
        scope: crate::RecursionScope {
            kind: crate::SCOPE_AXIS_COVERAGE.into(),
        },
        propositions,
        laws,
        instrument: None,
        layers: layers.iter().map(|s| s.to_string()).collect(),
        budget: crate::RecursionBudget {
            max_actions: 16,
            max_new_specs: 8,
            max_measurements: 4,
        },
        meta: Map::new(),
    }
}

fn digest(seed: &str) -> String {
    format!("sha256:{}", format!("{seed:0<64}"))
}

fn done(kind: &str, subject: &str, payload: ActionPayload) -> ActionReceipt2 {
    ActionReceipt2 {
        kind: kind.into(),
        subject: subject.into(),
        status: RECEIPT_DONE.into(),
        result_ref: "session:s1".into(),
        payload: Some(payload),
        reason: None,
    }
}

fn skipped(kind: &str, subject: &str, reason: &str) -> ActionReceipt2 {
    ActionReceipt2 {
        kind: kind.into(),
        subject: subject.into(),
        status: crate::RECEIPT_SKIPPED.into(),
        result_ref: String::new(),
        payload: None,
        reason: Some(reason.into()),
    }
}

/// 组装一份可校验的转移：动作与 prior_report_digest 取自核重算的本轮报告。
fn build_transition(
    prior: &RecursionRequest2,
    report_prior: Option<&RecursionRequest2>,
    receipts: Vec<ActionReceipt2>,
) -> StateTransition2 {
    let report = crate::next_round_2(report_prior, prior);
    StateTransition2 {
        schema: SCHEMA_STATE_TRANSITION_2.into(),
        id: prior.id.clone(),
        round: prior.round + 1,
        prior: prior.clone(),
        actions: report.actions.clone(),
        receipts,
        next: RecursionRequest2 {
            schema: SCHEMA_RECURSION_REQUEST_2.into(),
            id: prior.id.clone(),
            round: prior.round + 1,
            prior_report: Some(report.report_digest.clone()),
            axes: vec![],
            targets: vec![],
            population: vec![],
            candidates: vec![],
            closure: None,
            catalog_attestation: None,
            measurement_targets: vec![],
            measurement_basis_request: None,
            scope: crate::RecursionScope {
                kind: crate::SCOPE_AXIS_COVERAGE.into(),
            },
            propositions: vec![],
            laws: vec![],
            instrument: None,
            layers: prior.layers.clone(),
            budget: prior.budget.clone(),
            meta: Map::new(),
        },
        prior_report_digest: report.report_digest.clone(),
        report: Some(report),
    }
}

fn finalize(transition: &mut StateTransition2) {
    transition.next = apply_transition_2(
        &transition.prior,
        &transition.actions,
        &transition.receipts,
        &transition.prior_report_digest,
    );
}

#[test]
fn a_done_attack_updates_the_proposition_status() {
    let p = proposed_proposition("p1");
    let prior = request_at(1, &["R1"], vec![p.clone()], vec![], None);
    let counterexample = attack_on(&p, 2.0); // |Δ|=1.0 > 0.1 ⇒ refuted
    assert_eq!(counterexample.verdict.as_str(), "refuted");
    let mut transition = build_transition(
        &prior,
        None,
        vec![done(
            "attack_proposition",
            "proposition:p1",
            ActionPayload::Counterexample { counterexample },
        )],
    );
    finalize(&mut transition);
    assert!(
        transition_violations_2(&transition).is_empty(),
        "{:?}",
        transition_violations_2(&transition)
    );
    assert_eq!(transition.next.propositions[0].status, "refuted");
    assert_eq!(transition.next.round, 2);
    // 复算逐字节一致。
    let recomputed = apply_transition_2(
        &transition.prior,
        &transition.actions,
        &transition.receipts,
        &transition.prior_report_digest,
    );
    assert_eq!(canonical(&recomputed), canonical(&transition.next));
}

#[test]
fn survived_attack_marks_supported_and_undetermined_keeps_proposed() {
    let p = proposed_proposition("p1");
    let prior = request_at(1, &["R1"], vec![p.clone()], vec![], None);
    let survived = attack_on(&p, 1.05);
    assert_eq!(survived.verdict.as_str(), "survived");
    let mut transition = build_transition(
        &prior,
        None,
        vec![done(
            "attack_proposition",
            "proposition:p1",
            ActionPayload::Counterexample {
                counterexample: survived,
            },
        )],
    );
    finalize(&mut transition);
    assert!(transition_violations_2(&transition).is_empty());
    assert_eq!(transition.next.propositions[0].status, "supported");

    // undetermined：缺界的测量不产生判定。
    let undecided = attack_proposition(AttackRequest {
        proposition: p.clone(),
        artifact: "a2".into(),
        artifact_digest: "sha256:abc".into(),
        measurement: Measurement {
            quantity: "gap".into(),
            value: 2.0,
            uncertainty: None,
        },
        expected: 1.0,
        object_axes: Default::default(),
        provenance: Provenance {
            session: "s1".into(),
            operation: "proposition.attack".into(),
        },
    })
    .unwrap();
    assert_eq!(undecided.verdict.as_str(), "undetermined");
    let prior2 = request_at(1, &["R1"], vec![p.clone()], vec![], None);
    let mut t2 = build_transition(
        &prior2,
        None,
        vec![done(
            "attack_proposition",
            "proposition:p1",
            ActionPayload::Counterexample {
                counterexample: undecided,
            },
        )],
    );
    finalize(&mut t2);
    assert!(transition_violations_2(&t2).is_empty());
    assert_eq!(t2.next.propositions[0].status, "proposed");
}

#[test]
fn crystallize_receipt_updates_the_law_ledger() {
    let law = proposal_law("p1");
    let prior = request_at(1, &["R2"], vec![], vec![law.clone()], None);
    // 核对 law_unreferenced 缺口排 crystallize_law。
    let mut updated = law.clone();
    updated.authority = AUTHORITY_USER_RATIFIED.into();
    let mut transition = build_transition(
        &prior,
        None,
        vec![done(
            "crystallize_law",
            "law:law.p1",
            ActionPayload::Law { law: updated },
        )],
    );
    finalize(&mut transition);
    assert!(
        transition_violations_2(&transition).is_empty(),
        "{:?}",
        transition_violations_2(&transition)
    );
    assert_eq!(transition.next.laws.len(), 1);
    assert_eq!(transition.next.laws[0].authority, "user_ratified");
}

#[test]
fn crystallize_rejects_same_id_with_a_different_formula() {
    let law = proposal_law("p1");
    let prior = request_at(1, &["R2"], vec![], vec![law.clone()], None);
    let mut drifted = law.clone();
    drifted.formula = "gap = g(x)".into();
    let mut transition = build_transition(
        &prior,
        None,
        vec![done(
            "crystallize_law",
            "law:law.p1",
            ActionPayload::Law { law: drifted },
        )],
    );
    finalize(&mut transition);
    assert!(transition_violations_2(&transition)
        .iter()
        .any(|message| message.contains("同 ID 不同公式")));
}

#[test]
fn the_generative_loop_emits_new_propositions_across_rounds() {
    // 第 1 轮：命题待攻击 + 规律未可参照。
    let p1 = proposed_proposition("p1");
    let s1 = request_at(
        1,
        &["R1", "R2"],
        vec![p1.clone()],
        vec![proposal_law("p1")],
        None,
    );
    let report1 = crate::next_round_2(None, &s1);
    let mut updated = proposal_law("p1");
    updated.authority = AUTHORITY_USER_RATIFIED.into();
    updated.transfer = Some(Transfer {
        schema: SCHEMA_TRANSFER.into(),
        anchor: "anchor".into(),
        deviation: 0.2,
        uncertainty: Some(0.05),
    });
    // 第 1→2 轮：attack(survived) + crystallize(补迁移批准 ⇒ 同 id 更新为可参照)。
    let mut t1 = build_transition(
        &s1,
        None,
        vec![
            done(
                "attack_proposition",
                "proposition:p1",
                ActionPayload::Counterexample {
                    counterexample: attack_on(&p1, 1.05),
                },
            ),
            done(
                "crystallize_law",
                "law:law.p1",
                ActionPayload::Law { law: updated },
            ),
        ],
    );
    finalize(&mut t1);
    assert!(
        transition_violations_2(&t1).is_empty(),
        "{:?}",
        transition_violations_2(&t1)
    );
    let s2 = t1.next.clone();
    // 第 2 轮报告：规律新变为可参照 ⇒ 生成环排出 propose_proposition。
    let report2 = crate::next_round_2(Some(&report1.request), &s2);
    assert!(report2
        .actions
        .iter()
        .any(|action| action.kind == "propose_proposition"));
    // 第 2→3 轮：新命题进池。
    let new_p = proposed_proposition("p2");
    let mut t2 = build_transition(
        &s2,
        Some(&report1.request),
        vec![done(
            "propose_proposition",
            "law:law.p1",
            ActionPayload::Proposition { proposition: new_p },
        )],
    );
    finalize(&mut t2);
    assert!(
        transition_violations_2(&t2).is_empty(),
        "{:?}",
        transition_violations_2(&t2)
    );
    let ids: Vec<&str> = t2.next.propositions.iter().map(|p| p.id.as_str()).collect();
    assert_eq!(ids, vec!["p1", "p2"]);
}

#[test]
fn revise_law_retracts_implicated_laws_from_the_ledger() {
    let p = refuted_proposition("p1");
    let law = proposal_law("p1");
    let prior = request_at(1, &["R1", "R2"], vec![p.clone()], vec![law.clone()], None);
    let revision = propose_revision(ProposeRevisionRequest {
        counterexample: attack_on(&p, 2.0),
        proposition: p,
        laws: prior.laws.clone(),
        budget: atlas_proposition::BudgetDecl {
            max_worlds: 8,
            max_subsets: 256,
        },
        provenance: Provenance {
            session: "s1".into(),
            operation: "proposition.propose_revision".into(),
        },
    })
    .unwrap();
    assert_eq!(revision.retracted, vec!["law.p1"]);
    let mut transition = build_transition(
        &prior,
        None,
        vec![
            done(
                "revise_law",
                "proposition:p1",
                ActionPayload::Revision { revision },
            ),
            skipped(
                "crystallize_law",
                "law:law.p1",
                "用户冻结台账，本轮不重结晶",
            ),
        ],
    );
    finalize(&mut transition);
    assert!(
        transition_violations_2(&transition).is_empty(),
        "{:?}",
        transition_violations_2(&transition)
    );
    assert!(transition.next.laws.is_empty(), "被撤回规律必须离开台账");
}

#[test]
fn revise_law_rejects_a_revision_computed_against_another_ledger() {
    let p = refuted_proposition("p1");
    let law = proposal_law("p1");
    let prior = request_at(1, &["R1", "R2"], vec![p.clone()], vec![law.clone()], None);
    let other_ledger = vec![proposal_law("pX")];
    let revision = propose_revision(ProposeRevisionRequest {
        counterexample: attack_on(&p, 2.0),
        proposition: p,
        laws: other_ledger,
        budget: atlas_proposition::BudgetDecl {
            max_worlds: 8,
            max_subsets: 256,
        },
        provenance: Provenance {
            session: "s1".into(),
            operation: "proposition.propose_revision".into(),
        },
    })
    .unwrap();
    let mut transition = build_transition(
        &prior,
        None,
        vec![
            done(
                "revise_law",
                "proposition:p1",
                ActionPayload::Revision { revision },
            ),
            skipped("crystallize_law", "law:law.p1", "本轮不重结晶"),
        ],
    );
    finalize(&mut transition);
    assert!(transition_violations_2(&transition)
        .iter()
        .any(|message| message.contains("与 prior 台账不一致")));
}

#[test]
fn register_reference_is_state_neutral_but_must_be_accepted() {
    let p = proposed_proposition("p1");
    let law = referenceable_law("p1");
    let prior = request_at(1, &["R1", "R2"], vec![p.clone()], vec![law.clone()], None);
    let ratification = atlas_proposition::ratify_law(atlas_proposition::RatifyRequest {
        schema: atlas_proposition::SCHEMA_RATIFY_REQUEST.into(),
        law: law.clone(),
        adjudicator: "用户 A".into(),
        reference: "decision/2026-11-14#12".into(),
        code_version: "test-1".into(),
        provenance: Provenance {
            session: "s1".into(),
            operation: "proposition.ratify".into(),
        },
    })
    .unwrap();
    let reference = law_reference(ReferenceRequest {
        ratification: Some(ratification),
        law: law.clone(),
        provenance: Provenance {
            session: "s1".into(),
            operation: "proposition.reference".into(),
        },
    })
    .unwrap();
    let acceptance = accept_reference(AcceptReferenceRequest {
        reference,
        proposition: p.clone(),
        provenance: Provenance {
            session: "s1".into(),
            operation: "proposition.accept_reference".into(),
        },
    })
    .unwrap();
    assert!(acceptance.accepted);
    let mut transition = build_transition(
        &prior,
        None,
        vec![
            done(
                "attack_proposition",
                "proposition:p1",
                ActionPayload::Counterexample {
                    counterexample: attack_on(&p, 1.05),
                },
            ),
            done(
                "register_reference",
                "proposition:p1",
                ActionPayload::Acceptance { acceptance },
            ),
        ],
    );
    finalize(&mut transition);
    assert!(
        transition_violations_2(&transition).is_empty(),
        "{:?}",
        transition_violations_2(&transition)
    );
    // 接纳是证据不是状态变更：命题状态只由 attack 改变。
    assert_eq!(transition.next.propositions[0].status, "supported");
    assert_eq!(transition.next.laws.len(), 1);
}

#[test]
fn hand_injected_actions_are_rejected() {
    let p = proposed_proposition("p1");
    let prior = request_at(1, &["R1"], vec![p], vec![], None);
    let mut transition = build_transition(&prior, None, vec![]);
    transition.actions.push(crate::RecursionAction {
        kind: "cast_spec".into(),
        subject: "spec:smuggled".into(),
        reason: "手注入".into(),
        remedy: "remedy".into(),
        expected_gain: 0.0,
    });
    finalize(&mut transition);
    assert!(transition_violations_2(&transition)
        .iter()
        .any(|message| message.contains("不能手注入或篡改")));
}

#[test]
fn generative_actions_require_the_embedded_report() {
    let p = proposed_proposition("p1");
    let prior = request_at(1, &["R1"], vec![p], vec![], None);
    let mut transition = build_transition(&prior, None, vec![]);
    transition.report = None;
    // 手动塞一条生成环动作但不内嵌报告：没有证据就不许出现。
    transition.actions.push(crate::RecursionAction {
        kind: "propose_proposition".into(),
        subject: "law:ghost".into(),
        reason: "无报告凭空生成".into(),
        remedy: "remedy".into(),
        expected_gain: 0.0,
    });
    finalize(&mut transition);
    assert!(transition_violations_2(&transition)
        .iter()
        .any(|message| message.contains("必须内嵌该轮 report/2")));
}

#[test]
fn receipts_must_bijectively_match_actions() {
    let p = proposed_proposition("p1");
    let prior = request_at(1, &["R1"], vec![p], vec![], None);

    // 动作缺回执。
    let mut missing = build_transition(&prior, None, vec![]);
    finalize(&mut missing);
    assert!(transition_violations_2(&missing)
        .iter()
        .any(|message| message.contains("没有回执")));

    // 孤儿回执。
    let mut orphan = build_transition(
        &prior,
        None,
        vec![
            done(
                "attack_proposition",
                "proposition:p1",
                ActionPayload::Counterexample {
                    counterexample: attack_on(&proposed_proposition("p1"), 1.05),
                },
            ),
            done(
                "crystallize_law",
                "law:ghost",
                ActionPayload::Law {
                    law: proposal_law("ghost"),
                },
            ),
        ],
    );
    finalize(&mut orphan);
    assert!(transition_violations_2(&orphan)
        .iter()
        .any(|message| message.contains("孤儿回执")));
}

#[test]
fn done_receipts_need_payload_and_matching_kind() {
    let p = proposed_proposition("p1");
    let prior = request_at(1, &["R1"], vec![p], vec![], None);
    let kernel_action = crate::next_round_2(None, &prior).actions[0].clone();
    let subject = kernel_action.subject.clone();

    // done 缺产物。
    let mut no_payload = build_transition(
        &prior,
        None,
        vec![ActionReceipt2 {
            kind: kernel_action.kind.clone(),
            subject: subject.clone(),
            status: RECEIPT_DONE.into(),
            result_ref: "session:s1".into(),
            payload: None,
            reason: None,
        }],
    );
    finalize(&mut no_payload);
    assert!(transition_violations_2(&no_payload)
        .iter()
        .any(|message| message.contains("必须携带类型化产物")));

    // done 产物与种类错配。
    let mut wrong_kind = build_transition(
        &prior,
        None,
        vec![done(
            &kernel_action.kind,
            &subject,
            ActionPayload::Law {
                law: proposal_law("p1"),
            },
        )],
    );
    finalize(&mut wrong_kind);
    assert!(transition_violations_2(&wrong_kind)
        .iter()
        .any(|message| message.contains("产物类型与动作种类")));
}

#[test]
fn failed_and_skipped_receipts_carry_reason_and_no_payload() {
    let p = proposed_proposition("p1");
    let prior = request_at(1, &["R1"], vec![p], vec![], None);
    let kernel_action = crate::next_round_2(None, &prior).actions[0].clone();
    let subject = kernel_action.subject.clone();

    // failed 缺原因。
    let mut no_reason = build_transition(
        &prior,
        None,
        vec![ActionReceipt2 {
            kind: kernel_action.kind.clone(),
            subject: subject.clone(),
            status: crate::RECEIPT_FAILED.into(),
            result_ref: String::new(),
            payload: None,
            reason: None,
        }],
    );
    finalize(&mut no_reason);
    assert!(transition_violations_2(&no_reason)
        .iter()
        .any(|message| message.contains("必须带 reason")));

    // failed 带产物（未执行就没有结果）。
    let mut with_payload = build_transition(
        &prior,
        None,
        vec![ActionReceipt2 {
            kind: kernel_action.kind.clone(),
            subject: subject.clone(),
            status: crate::RECEIPT_FAILED.into(),
            result_ref: String::new(),
            payload: Some(ActionPayload::Counterexample {
                counterexample: attack_on(&proposed_proposition("p1"), 1.05),
            }),
            reason: Some("后端不可用".into()),
        }],
    );
    finalize(&mut with_payload);
    assert!(transition_violations_2(&with_payload)
        .iter()
        .any(|message| message.contains("不得携带产物")));

    // 合法 skipped：带原因、不带产物，状态不变。
    let mut skipped_ok = build_transition(
        &prior,
        None,
        vec![skipped(
            &kernel_action.kind,
            &subject,
            "预算内没有可用测量后端",
        )],
    );
    finalize(&mut skipped_ok);
    assert!(
        transition_violations_2(&skipped_ok).is_empty(),
        "{:?}",
        transition_violations_2(&skipped_ok)
    );
    assert_eq!(skipped_ok.next.propositions[0].status, "proposed");
}

#[test]
fn tampered_next_state_is_rejected_by_recompute() {
    let p = proposed_proposition("p1");
    let prior = request_at(1, &["R1"], vec![p], vec![], None);
    let mut transition = build_transition(
        &prior,
        None,
        vec![done(
            "attack_proposition",
            "proposition:p1",
            ActionPayload::Counterexample {
                counterexample: attack_on(&proposed_proposition("p1"), 1.05),
            },
        )],
    );
    finalize(&mut transition);
    // 夹带一条未声明的命题进 next。
    transition
        .next
        .propositions
        .push(proposed_proposition("smuggled"));
    assert!(transition_violations_2(&transition)
        .iter()
        .any(|message| message.contains("不能夹带篡改")));
}

#[test]
fn attack_targeting_a_missing_proposition_is_refused() {
    let p = proposed_proposition("p1");
    let prior = request_at(1, &["R1"], vec![p], vec![], None);
    // 主体说攻 p2（不在命题池），产物也是 p2：主体自洽但对象不存在。
    let mut transition = build_transition(
        &prior,
        None,
        vec![done(
            "attack_proposition",
            "proposition:p2",
            ActionPayload::Counterexample {
                counterexample: attack_on(&proposed_proposition("p2"), 1.05),
            },
        )],
    );
    finalize(&mut transition);
    let violations = transition_violations_2(&transition);
    assert!(violations
        .iter()
        .any(|message| message.contains("不在 prior 命题池里")));
    // 孤儿回执（核没有为 p2 排动作）也同时被点名。
    assert!(violations
        .iter()
        .any(|message| message.contains("孤儿回执")));
}

#[test]
fn two_round_chain_recomputes_and_binds() {
    let p = proposed_proposition("p1");
    let s1 = request_at(1, &["R1"], vec![p], vec![], None);
    let report1 = crate::next_round_2(None, &s1);
    let mut transition = build_transition(
        &s1,
        None,
        vec![done(
            "attack_proposition",
            "proposition:p1",
            ActionPayload::Counterexample {
                counterexample: attack_on(&proposed_proposition("p1"), 1.05),
            },
        )],
    );
    finalize(&mut transition);
    assert!(transition_violations_2(&transition).is_empty());
    // 第二轮请求 = apply 输出。
    let s2 = transition.next.clone();
    let report2 = crate::next_round_2(Some(&report1.request), &s2);
    let chain = crate::RecursionChain2 {
        schema: crate::SCHEMA_FOUNDRY_CHAIN_2.into(),
        generator: "atlas-recursion tests".into(),
        generator_version: "1".into(),
        counts: crate::ChainCounts {
            rounds: 2,
            converged: (report1.convergence.converged as u64)
                + (report2.convergence.converged as u64),
        },
        chain_linked: true,
        rounds: vec![
            crate::ChainRound2 {
                round: 1,
                request: "r1.json".into(),
                report_ref: "report1.json".into(),
                request_digest: report1.request_digest.clone(),
                report_digest: report1.report_digest.clone(),
                next_state_digest: report1.next_state_digest.clone(),
                gaps: report1.gaps.iter().map(|gap| gap.kind.clone()).collect(),
                actions: report1.actions.len() as u64,
                converged: report1.convergence.converged,
                report: Some(report1.clone()),
            },
            crate::ChainRound2 {
                round: 2,
                request: "r2.json".into(),
                report_ref: "report2.json".into(),
                request_digest: report2.request_digest.clone(),
                report_digest: report2.report_digest.clone(),
                next_state_digest: report2.next_state_digest.clone(),
                gaps: report2.gaps.iter().map(|gap| gap.kind.clone()).collect(),
                actions: report2.actions.len() as u64,
                converged: report2.convergence.converged,
                report: Some(report2),
            },
        ],
    };
    assert!(
        crate::chain_violations_2(&chain).is_empty(),
        "{:?}",
        crate::chain_violations_2(&chain)
    );

    // 篡改链摘要必红。
    let mut broken = chain.clone();
    broken.rounds[1].report_digest = digest("f");
    assert!(crate::chain_violations_2(&broken)
        .iter()
        .any(|message| message.contains("不一致")));
}
