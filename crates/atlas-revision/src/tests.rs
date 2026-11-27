//! M13 接入测试：闭式参照全部手算（原子名册上的世界枚举、自然扩张秩、词典序修正、
//! Darwiche–Pearl 递归、最大一致子集），独立于被测实现。

use crate::revision::*;
use crate::SCHEMA_REVISION_REQUEST;

fn atom(name: &str) -> Formula {
    Formula::Atom(name.into())
}

fn not(formula: Formula) -> Formula {
    Formula::Not(Box::new(formula))
}

fn and(left: Formula, right: Formula) -> Formula {
    Formula::And(Box::new(left), Box::new(right))
}

fn commitment(id: &str, formula: Formula, tier: Option<u32>) -> CommitmentDecl {
    CommitmentDecl {
        id: id.into(),
        formula,
        tier,
        retractable: Some(true),
        premises: Vec::new(),
    }
}

fn request(
    atoms: &[&str],
    commitments: Vec<CommitmentDecl>,
    evidence: Formula,
    mode: &str,
    max_worlds: u32,
    max_subsets: u32,
) -> RevisionRequest {
    RevisionRequest {
        schema: Some(SCHEMA_REVISION_REQUEST.into()),
        id: Some("revision-test".into()),
        atoms: atoms.iter().map(|a| a.to_string()).collect(),
        commitments,
        evidence: EvidenceDecl {
            id: "ev".into(),
            formula: evidence,
            tier: Some(0),
        },
        mode: mode.into(),
        budget: BudgetDecl {
            max_worlds,
            max_subsets,
        },
    }
}

#[test]
fn agm_vacuous_expansion_is_hand_computed() {
    // 原子 [a, b]；世界 1 = a¬b，3 = ab。c1 = a（tier 1）。证据 = b。
    // 信念前 = {1,3}；证据 = {2,3}；词典序修正 = {3}。
    let req = request(
        &["a", "b"],
        vec![commitment("c1", atom("a"), Some(1))],
        atom("b"),
        "lexicographic",
        8,
        8,
    );
    let reading = evaluate_agm(&req).unwrap();
    assert_eq!(reading.status, "ready");
    assert_eq!(reading.belief_before_size, 2);
    assert_eq!(reading.revised_belief_worlds, vec![3]);
    assert_eq!(reading.revised_belief_size, 1);
    assert_eq!(reading.kept, vec!["c1".to_string()]);
    assert!(reading.retracted.is_empty());
    assert!(reading.postulates.success);
    assert!(reading.postulates.consistency);
    assert!(reading.postulates.vacuity);
    assert!(reading.postulates.inclusion);
}

#[test]
fn agm_revision_retracts_contradicting_commitment() {
    // 原子 [a]；世界 0 = ¬a，1 = a。c1 = a（tier 5）。证据 = ¬a。
    // 信念前 = {1}；证据 = {0}；不相容 ⇒ 接受证据 ⇒ 修正 = {0}，c1 被撤回。
    let req = request(
        &["a"],
        vec![commitment("c1", atom("a"), Some(5))],
        not(atom("a")),
        "lexicographic",
        8,
        8,
    );
    let reading = evaluate_agm(&req).unwrap();
    assert_eq!(reading.status, "ready");
    assert_eq!(reading.revised_belief_worlds, vec![0]);
    assert!(reading.kept.is_empty());
    assert_eq!(reading.retracted, vec!["c1".to_string()]);
    assert!(reading.postulates.success);
    assert!(reading.postulates.consistency);
}

#[test]
fn darwiche_pearl_recursion_holds_for_conjunctive_evidence() {
    // 证据 = a ∧ b；K*(a∧b) = (K*a)*b。
    let req = request(
        &["a", "b"],
        vec![commitment("c1", atom("a"), Some(1))],
        and(atom("a"), atom("b")),
        "lexicographic",
        8,
        8,
    );
    let reading = evaluate_agm(&req).unwrap();
    assert_eq!(reading.revised_belief_worlds, vec![3]);
    assert_eq!(reading.darwiche_pearl, Some(true));
}

#[test]
fn maxconsistent_picks_the_largest_consistent_subset() {
    // c1 = a，c2 = ¬a：二者矛盾；最大一致子集大小 1，确定性取 c1。
    let req = request(
        &["a"],
        vec![
            commitment("c1", atom("a"), None),
            commitment("c2", not(atom("a")), None),
        ],
        atom("a"),
        "full_meet",
        8,
        8,
    );
    let reading = evaluate_consistent(&req, "max_cardinality").unwrap();
    assert_eq!(reading.status, "ready");
    assert_eq!(reading.kept_size, 1);
    assert_eq!(reading.kept, vec!["c1".to_string()]);
    assert_eq!(reading.retracted, vec!["c2".to_string()]);
    assert_eq!(reading.belief_worlds, vec![1]);
    assert!(reading.exhaustive);
}

#[test]
fn tier_leximax_prefers_the_most_reliable_commitment() {
    // c1 = a（tier 2），c2 = ¬a（tier 1）：二者矛盾；tier-leximax 保留 c1。
    let req = request(
        &["a"],
        vec![
            commitment("c1", atom("a"), Some(2)),
            commitment("c2", not(atom("a")), Some(1)),
        ],
        atom("a"),
        "lexicographic",
        8,
        8,
    );
    let reading = evaluate_consistent(&req, "tier_leximax").unwrap();
    assert_eq!(reading.kept, vec!["c1".to_string()]);
    assert_eq!(reading.kept_tier_counts, vec![1, 0]);
}

#[test]
fn tier_leximax_maximizes_kept_counts_lexicographically() {
    // c1 = a（tier 2），c2 = b（tier 1），c3 = ¬(a∧b)（tier 0）。
    // 最大一致子集大小 2；tier-leximax 先最大化 tier2 计数，再 tier1 ⇒ {c1,c2}。
    let req = request(
        &["a", "b"],
        vec![
            commitment("c1", atom("a"), Some(2)),
            commitment("c2", atom("b"), Some(1)),
            commitment("c3", not(and(atom("a"), atom("b"))), Some(0)),
        ],
        atom("a"),
        "lexicographic",
        8,
        8,
    );
    let reading = evaluate_consistent(&req, "tier_leximax").unwrap();
    assert_eq!(reading.kept, vec!["c1".to_string(), "c2".to_string()]);
    assert_eq!(reading.kept_tier_counts, vec![1, 1, 0]);
}

#[test]
fn undeclared_tier_is_never_invented() {
    // lexicographic 修正需要至少一个声明层级的承诺。
    let req = request(
        &["a"],
        vec![commitment("c1", atom("a"), None)],
        atom("a"),
        "lexicographic",
        8,
        8,
    );
    match evaluate_agm(&req) {
        Err(RevisionError::Undetermined(reason)) => {
            assert!(reason.contains("tier_undeclared"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // tier-leximax 需要全部承诺声明层级。
    let req = request(
        &["a"],
        vec![
            commitment("c1", atom("a"), Some(1)),
            commitment("c2", atom("a"), None),
        ],
        atom("a"),
        "lexicographic",
        8,
        8,
    );
    match evaluate_consistent(&req, "tier_leximax") {
        Err(RevisionError::Undetermined(reason)) => {
            assert!(reason.contains("tier_undeclared"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn budget_overflow_is_reported_as_needs_backend() {
    // 3 个原子 ⇒ 8 个世界，超出 max_worlds = 4。
    let req = request(
        &["a", "b", "c"],
        vec![commitment("c1", atom("a"), Some(1))],
        atom("a"),
        "lexicographic",
        4,
        8,
    );
    match evaluate_agm(&req) {
        Err(RevisionError::NeedsBackend(reason)) => {
            assert!(reason.contains("world_budget"), "{reason}")
        }
        other => panic!("必须产出 NeedsBackend，得到 {other:?}"),
    }
}

#[test]
fn unsatisfiable_evidence_is_undetermined() {
    let req = request(
        &["a"],
        vec![commitment("c1", atom("a"), Some(1))],
        Formula::False,
        "lexicographic",
        8,
        8,
    );
    match evaluate_agm(&req) {
        Err(RevisionError::Undetermined(reason)) => {
            assert!(reason.contains("evidence_unsatisfiable"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn full_meet_revision_intersects_maximal_consistent_subsets() {
    // c1 = a，c2 = b；证据 = a∧b。全交会修正 = {a,b} 的模型 {3}。
    let req = request(
        &["a", "b"],
        vec![
            commitment("c1", atom("a"), None),
            commitment("c2", atom("b"), None),
        ],
        and(atom("a"), atom("b")),
        "full_meet",
        8,
        8,
    );
    let reading = evaluate_agm(&req).unwrap();
    assert_eq!(reading.status, "ready");
    assert_eq!(reading.revised_belief_worlds, vec![3]);
    assert!(reading.postulates.success);
    assert!(reading.postulates.consistency);
}
