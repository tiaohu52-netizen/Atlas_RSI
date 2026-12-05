//! 回执与动作绑定的测试：手注入动作被拒，生成环动作需内嵌报告，回执须双射。

use super::*;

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
