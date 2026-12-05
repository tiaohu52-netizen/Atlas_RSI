//! 红→绿测试：手算 loop 通道的语义边界。
//!
//! 这些测试锁住的是**通道**语义，不是零件调用：
//! 下一条缺失边能被持续命名、loop 能被推进 / 重开 / 独立复算，
//! 缺失不被折叠成 ok，预算与环不会被悄悄放过。

use super::*;
use crate::edges::edge_id;
use crate::store::{digest_bytes, HandcalcStore};
use atlas_process::{
    ExplanationObligation, ObligationLedger, RequiredEvidence, SCHEMA_OBLIGATION_LEDGER,
};
use atlas_session::ModelBinding;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// A temporary work root outside the release tree.
struct TempRoot {
    path: PathBuf,
}

impl TempRoot {
    fn new(tag: &str) -> TempRoot {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("系统时钟必须晚于 Unix 纪元")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "atlas-handcalc-{tag}-{}-{}",
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&path).expect("create temp root");
        TempRoot { path }
    }

    fn store(&self) -> HandcalcStore {
        HandcalcStore::at(self.path.clone())
    }

    fn loop_dir(&self, loop_id: &str) -> PathBuf {
        self.path.join("handcalc").join(loop_id)
    }
}

impl Drop for TempRoot {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn claim() -> HandcalcClaim {
    HandcalcClaim {
        subject_id: "subject-latency".into(),
        proposition_kind: "performance_claim".into(),
        statement: "批大小翻倍时推理延迟线性增长".into(),
        candidate_digest: None,
    }
}

fn open_request(id: &str) -> HandcalcOpenRequest {
    HandcalcOpenRequest {
        schema: SCHEMA_HANDCALC_OPEN_REQUEST.into(),
        id: id.into(),
        created_at: "2026-01-01T00:00:00Z".into(),
        title: Some("延迟手算".into()),
        claim: claim(),
        budget: HandcalcBudget {
            max_steps: 20,
            max_revisions: 5,
            used_steps: 0,
            used_revisions: 0,
        },
        required_evidence: None,
        ledger: None,
        atlas_routes: BTreeMap::new(),
        meta: Map::new(),
    }
}

fn request(loop_id: &str) -> HandcalcRequest {
    HandcalcRequest {
        schema: SCHEMA_HANDCALC_REQUEST.into(),
        loop_id: loop_id.into(),
        evidence: None,
        binding: None,
        to: None,
        reason: None,
    }
}

fn with_evidence(loop_id: &str, evidence: HandcalcEvidence) -> HandcalcRequest {
    HandcalcRequest {
        evidence: Some(evidence),
        ..request(loop_id)
    }
}

fn evidence_for(edge: &HandcalcEdge, value: Value) -> HandcalcEvidence {
    HandcalcEvidence {
        schema: SCHEMA_HANDCALC_EVIDENCE.into(),
        loop_id: edge.loop_id.clone(),
        obligation_id: edge.obligation_id.clone(),
        edge_kind: edge.kind.clone(),
        key: edge.key.clone(),
        producer: HandcalcProducer {
            kind: "external".into(),
            name: "lab-a".into(),
            method: "手工计时".into(),
            at: "2026-01-02T00:00:00Z".into(),
        },
        atlas_computed: false,
        subject: HandcalcSubject {
            subject_id: edge.subject_id.clone(),
            candidate_digest: None,
        },
        condition: HandcalcCondition {
            scope: "batch=1".into(),
            unit: "ms".into(),
            condition: "室温，单机".into(),
            estimator: "墙上时钟 100 次取中位数".into(),
            reference: None,
        },
        value: Some(value),
        status: "ok".into(),
        unresolved: Vec::new(),
        notes: None,
    }
}

fn declaration_evidence(
    edge: &HandcalcEdge,
    requirement: HandcalcRequiredEvidence,
) -> HandcalcEvidence {
    let mut evidence = evidence_for(edge, json!({ "required_evidence": requirement }));
    evidence.edge_kind = "declaration".into();
    evidence.key = "declaration".into();
    evidence
}

fn only_observation() -> HandcalcRequiredEvidence {
    HandcalcRequiredEvidence {
        observation_kinds: vec!["latency".into()],
        comparison_relations: Vec::new(),
        counterfactual_required: false,
        negative_cases_required: false,
        independent_verifier_required: false,
    }
}

/// Byte-level snapshot of a directory tree: relative path -> digest.
fn snapshot(dir: &Path) -> Vec<(String, String)> {
    fn walk(base: &Path, dir: &Path, out: &mut Vec<(String, String)>) {
        if let Ok(entries) = fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    walk(base, &path, out);
                } else {
                    let relative = path
                        .strip_prefix(base)
                        .unwrap_or(&path)
                        .to_string_lossy()
                        .to_string();
                    let bytes = fs::read(&path).unwrap_or_default();
                    out.push((relative, digest_bytes(&bytes)));
                }
            }
        }
    }
    let mut out = Vec::new();
    walk(dir, dir, &mut out);
    out.sort();
    out
}

fn obligation(id: &str, kinds: Vec<&str>) -> ExplanationObligation {
    ExplanationObligation {
        schema: atlas_process::SCHEMA_EXPLANATION_OBLIGATION.into(),
        id: id.into(),
        subject_id: "subject-latency".into(),
        proposition_kind: atlas_core::OpenName::new("performance_claim"),
        owner: "handcalc".into(),
        candidate_digest: "sha256:deadbeef".into(),
        required_evidence: RequiredEvidence {
            observation_kinds: kinds
                .iter()
                .map(|kind| atlas_core::OpenName::new(*kind))
                .collect(),
            comparison_relations: Vec::new(),
            counterfactual_required: false,
            negative_cases_required: false,
            independent_verifier_required: false,
        },
        evidence_bindings: BTreeMap::new(),
        verifier_refs: Vec::new(),
        dependency_obligation_refs: Vec::new(),
        counterexample_refs: Vec::new(),
        unavailable_authority: Vec::new(),
        unresolved: Vec::new(),
        status: "open".into(),
        unlock_condition: None,
        provenance: Map::new(),
    }
}

/// 1 · next 持续命名下一条缺失边；补齐后命名另一条边；全齐后返回 closable。
#[test]
fn next_names_one_missing_edge_at_a_time_until_the_loop_is_closable() {
    let root = TempRoot::new("next");
    let store = root.store();
    open(&store, open_request("loop-next")).expect("open");

    // 没有声明任何闭合条件时，第一条边必须是「先声明什么算闭合」。
    let first = next(&store, "loop-next").expect("next");
    let declaration = first.edge.clone().expect("first edge");
    assert_eq!(declaration.kind, "declaration");
    assert_eq!(declaration.key, "declaration");
    assert!(!first.closable);

    // 声明闭合条件。
    let declaration_evidence = declaration_evidence(&declaration, only_observation());
    step(
        &store,
        with_evidence("loop-next", declaration_evidence),
    )
    .expect("declaration step");

    // 第二条边是另一条边：观测。
    let second = next(&store, "loop-next").expect("next");
    let observation = second.edge.clone().expect("second edge");
    assert_eq!(observation.kind, "observation");
    assert_eq!(observation.key, "latency");
    assert_ne!(edge_id(&declaration), edge_id(&observation));

    // 补齐观测。
    let observation_evidence = evidence_for(&observation, json!(12.5));
    step(
        &store,
        with_evidence("loop-next", observation_evidence),
    )
    .expect("observation step");

    // 全部补齐：没有下一条边了，而且可闭合。
    let third = next(&store, "loop-next").expect("next");
    assert!(third.edge.is_none());
    assert!(third.closable);
    assert!(third.remaining.is_empty());
}

/// 2 · independent_verifier 没满足时 close 拒绝，并在拒绝结果里点名那条边。
#[test]
fn close_is_refused_and_names_the_missing_independent_verifier() {
    let root = TempRoot::new("verifier");
    let store = root.store();
    let mut open_input = open_request("loop-verifier");
    open_input.required_evidence = Some(HandcalcRequiredEvidence {
        observation_kinds: vec!["latency".into()],
        comparison_relations: Vec::new(),
        counterfactual_required: false,
        negative_cases_required: false,
        independent_verifier_required: true,
    });
    open(&store, open_input).expect("open");

    let observation = next(&store, "loop-verifier")
        .expect("next")
        .edge
        .expect("observation edge");
    step(
        &store,
        with_evidence("loop-verifier", evidence_for(&observation, json!(12.5))),
    )
    .expect("observation step");

    let verifier = next(&store, "loop-verifier")
        .expect("next")
        .edge
        .expect("verifier edge");
    assert_eq!(verifier.kind, "independent_verifier");

    match close(&store, request("loop-verifier")) {
        Err(HandcalcError::CloseRejected { remaining, .. }) => {
            assert!(
                remaining.iter().any(|edge| edge.kind == "independent_verifier"),
                "拒绝结果必须点名 independent_verifier 这条边"
            );
        }
        other => panic!("close 必须被拒绝，实际是 {other:?}"),
    }
    // 被拒的 close 不改变状态。
    let manifest = show(&store, "loop-verifier").expect("show");
    assert_eq!(manifest.status, "open");
}

/// 3 · status=ok 必须带 value；status≠ok 不得带 value（缺失不折叠）。
#[test]
fn missing_evidence_is_never_collapsed_into_ok() {
    let root = TempRoot::new("collapse");
    let store = root.store();
    open(&store, open_request("loop-collapse")).expect("open");
    let edge = next(&store, "loop-collapse")
        .expect("next")
        .edge
        .expect("edge");

    let mut ok_without_value = evidence_for(&edge, json!(1.0));
    ok_without_value.value = None;
    assert!(step(
        &store,
        with_evidence("loop-collapse", ok_without_value)
    )
    .is_err());

    let mut not_ok_with_value = evidence_for(&edge, json!(1.0));
    not_ok_with_value.status = "missing".into();
    assert!(step(
        &store,
        with_evidence("loop-collapse", not_ok_with_value)
    )
    .is_err());

    let mut not_ok_without_unresolved = evidence_for(&edge, json!(1.0));
    not_ok_without_unresolved.status = "undetermined".into();
    not_ok_without_unresolved.value = None;
    assert!(step(
        &store,
        with_evidence("loop-collapse", not_ok_without_unresolved)
    )
    .is_err());
}

/// 4 · atlas_computed=true 直接拒绝。
#[test]
fn atlas_computed_evidence_is_refused() {
    let root = TempRoot::new("atlas-computed");
    let store = root.store();
    open(&store, open_request("loop-computed")).expect("open");
    let edge = next(&store, "loop-computed")
        .expect("next")
        .edge
        .expect("edge");
    let mut evidence = evidence_for(&edge, json!(1.0));
    evidence.atlas_computed = true;
    assert!(step(&store, with_evidence("loop-computed", evidence)).is_err());
}

/// 5 · 证据与当前边不匹配 → 拒绝，且目录一个字节都不许变。
#[test]
fn mismatched_evidence_is_refused_and_leaves_the_directory_untouched() {
    let root = TempRoot::new("mismatch");
    let store = root.store();
    open(&store, open_request("loop-mismatch")).expect("open");
    let edge = next(&store, "loop-mismatch")
        .expect("next")
        .edge
        .expect("edge");
    let dir = root.loop_dir("loop-mismatch");
    let before = snapshot(&dir);

    let mut wrong_obligation = evidence_for(&edge, json!(1.0));
    wrong_obligation.obligation_id = "not-an-obligation".into();
    assert!(step(&store, with_evidence("loop-mismatch", wrong_obligation)).is_err());

    let mut wrong_key = evidence_for(&edge, json!(1.0));
    wrong_key.key = "not-the-key".into();
    assert!(step(&store, with_evidence("loop-mismatch", wrong_key)).is_err());

    let mut wrong_schema = evidence_for(&edge, json!(1.0));
    wrong_schema.schema = "atlas.handcalc_evidence/2".into();
    assert!(step(&store, with_evidence("loop-mismatch", wrong_schema)).is_err());

    assert_eq!(before, snapshot(&dir), "被拒的 step 不许写任何字节");
}

/// 6 · 篡改证据一个字节 → check 失败并点名该文件；篡改回执 prev_digest → check 失败。
#[test]
fn tampering_with_evidence_or_receipts_fails_the_independent_check() {
    let root = TempRoot::new("tamper");
    let store = root.store();
    open(&store, open_request("loop-tamper")).expect("open");
    let declaration = next(&store, "loop-tamper")
        .expect("next")
        .edge
        .expect("declaration edge");
    step(
        &store,
        with_evidence(
            "loop-tamper",
            declaration_evidence(&declaration, only_observation()),
        ),
    )
    .expect("declaration step");
    let observation = next(&store, "loop-tamper")
        .expect("next")
        .edge
        .expect("observation edge");
    step(
        &store,
        with_evidence("loop-tamper", evidence_for(&observation, json!(12.5))),
    )
    .expect("step");
    close(&store, request("loop-tamper")).expect("close");

    let report = check(&store, "loop-tamper").expect("check");
    assert_eq!(report.status, "pass");
    assert!(report.violations.is_empty());

    // 篡改证据文件的一个字节。
    let dir = root.loop_dir("loop-tamper");
    let evidence_dir = dir.join("evidence");
    let name = fs::read_dir(&evidence_dir)
        .expect("evidence dir")
        .flatten()
        .next()
        .expect("one evidence file")
        .file_name()
        .to_string_lossy()
        .to_string();
    let path = evidence_dir.join(&name);
    let bytes = fs::read(&path).expect("read evidence");
    let tampered = String::from_utf8(bytes.clone())
        .expect("utf8")
        .replace("latency", "latenxy");
    assert_ne!(tampered, String::from_utf8(bytes).expect("utf8"));
    fs::write(&path, tampered).expect("write tampered evidence");

    let report = check(&store, "loop-tamper").expect("check");
    assert_eq!(report.status, "fail");
    assert!(!report.recomputed.evidence_digests_ok);
    assert!(
        report
            .violations
            .iter()
            .any(|violation| violation.path == name || violation.message.contains(&name)),
        "check 必须点名被篡改的证据文件 {name}"
    );

    // 篡改回执的 prev_digest。
    let receipt_path = dir.join("receipts").join("1.json");
    let mut receipt: HandcalcReceipt =
        serde_json::from_slice(&fs::read(&receipt_path).expect("read receipt")).expect("parse");
    receipt.prev_digest = Some("sha256:0000000000000000".into());
    fs::write(&receipt_path, crate::store::canonical_json(&receipt)).expect("write receipt");
    let report = check(&store, "loop-tamper").expect("check");
    assert_eq!(report.status, "fail");
    assert!(!report.recomputed.receipt_chain_ok);
}

/// 7 · binding 变更 → revalidate 重开边：loop 回到 open、条目降级为 missing、绑定被移除。
#[test]
fn a_binding_change_reopens_the_edge_it_invalidated() {
    let root = TempRoot::new("revalidate");
    let store = root.store();
    open(&store, open_request("loop-revalidate")).expect("open");
    let declaration = next(&store, "loop-revalidate")
        .expect("next")
        .edge
        .expect("declaration edge");
    step(
        &store,
        with_evidence(
            "loop-revalidate",
            declaration_evidence(&declaration, only_observation()),
        ),
    )
    .expect("declaration step");
    let observation = next(&store, "loop-revalidate")
        .expect("next")
        .edge
        .expect("observation edge");
    step(
        &store,
        with_evidence("loop-revalidate", evidence_for(&observation, json!(12.5))),
    )
    .expect("observation step");
    assert!(next(&store, "loop-revalidate").expect("next").closable);

    // 外部生产者换了身份 → 受影响的证据必须重测。
    let mut revalidate_request = request("loop-revalidate");
    revalidate_request.binding = Some(EXTERNAL_BINDING.to_string());
    revalidate_request.to = Some(ModelBinding {
        model: "external-v2".into(),
        revision: Some("r2".into()),
        fingerprint: None,
        adapter: None,
    });
    let result = revalidate(&store, revalidate_request).expect("revalidate");
    assert_eq!(result.status, "open");
    let verdict = result.revalidation.expect("verdict");
    assert_eq!(verdict.status, "must_remeasure");

    // 会话条目被降级为 missing，ok 没有被静默保留。
    let session = result.session.expect("session");
    let entry = session.entries.last().expect("entry");
    assert_eq!(entry.status, "missing");
    assert!(entry.result_ref.is_none());
    assert!(!entry.unresolved.is_empty());

    // 台账里的证据绑定被移除。
    let ledger = result.ledger.expect("ledger");
    let obligation = ledger.obligations.first().expect("obligation");
    assert!(
        obligation
            .evidence_bindings
            .get("latency")
            .map(|values| values.is_empty())
            .unwrap_or(true),
        "重验后旧的证据绑定必须被移除"
    );
    assert_ne!(obligation.status, "locally_closed");

    // 边重新打开：next 又点名那条观测边。
    let reopened = next(&store, "loop-revalidate")
        .expect("next")
        .edge
        .expect("reopened edge");
    assert_eq!(reopened.kind, "observation");
    assert_eq!(reopened.key, "latency");
}

/// 8 · max_steps 耗尽 → budget_exhausted，next 仍命名边且 blocked_by=budget，close 拒绝。
#[test]
fn an_exhausted_budget_blocks_the_loop_instead_of_pretending_it_is_done() {
    let root = TempRoot::new("budget");
    let store = root.store();
    let mut open_input = open_request("loop-budget");
    open_input.budget.max_steps = 1;
    open_input.required_evidence = Some(HandcalcRequiredEvidence {
        observation_kinds: vec!["latency".into(), "throughput".into()],
        comparison_relations: Vec::new(),
        counterfactual_required: false,
        negative_cases_required: false,
        independent_verifier_required: false,
    });
    open(&store, open_input).expect("open");

    let edge = next(&store, "loop-budget")
        .expect("next")
        .edge
        .expect("edge");
    step(&store, with_evidence("loop-budget", evidence_for(&edge, json!(12.5))))
        .expect("step");

    let manifest = show(&store, "loop-budget").expect("show");
    assert_eq!(manifest.status, "budget_exhausted");

    let blocked = next(&store, "loop-budget")
        .expect("next")
        .edge
        .expect("still an edge");
    assert_eq!(blocked.blocked_by.as_deref(), Some("budget"));

    assert!(matches!(
        close(&store, request("loop-budget")),
        Err(HandcalcError::CloseRejected { .. })
    ));
}

/// 9 · 依赖图有环 → next 报 blocked_by=cycle，close 拒绝，绝不报 ok。
#[test]
fn a_dependency_cycle_is_never_reported_as_ok() {
    let root = TempRoot::new("cycle");
    let store = root.store();
    let mut first = obligation("a", vec!["latency"]);
    first.dependency_obligation_refs = vec!["b".into()];
    let mut second = obligation("b", vec!["throughput"]);
    second.dependency_obligation_refs = vec!["a".into()];
    let mut open_input = open_request("loop-cycle");
    open_input.ledger = Some(ObligationLedger {
        schema: SCHEMA_OBLIGATION_LEDGER.into(),
        obligations: vec![first, second],
    });
    open(&store, open_input).expect("open");

    let edge = next(&store, "loop-cycle")
        .expect("next")
        .edge
        .expect("edge");
    assert_eq!(edge.blocked_by.as_deref(), Some("cycle"));

    assert!(matches!(
        close(&store, request("loop-cycle")),
        Err(HandcalcError::CloseRejected { .. })
    ));

    let report = check(&store, "loop-cycle").expect("check");
    assert_eq!(report.status, "fail");
    assert!(!report.recomputed.ledger_rules_ok);
}

/// 10 · unavailable_authority → 出现 kind=unavailable_authority 的边，close 拒绝。
#[test]
fn an_unavailable_authority_gets_its_own_edge() {
    let root = TempRoot::new("authority");
    let store = root.store();
    let mut target = obligation("primary", vec!["latency"]);
    target.unavailable_authority = vec!["llm-judge".into()];
    let mut open_input = open_request("loop-authority");
    open_input.ledger = Some(ObligationLedger {
        schema: SCHEMA_OBLIGATION_LEDGER.into(),
        obligations: vec![target],
    });
    open(&store, open_input).expect("open");

    let edges = pending_edges(&store, "loop-authority").expect("pending edges");
    let authority = edges
        .iter()
        .find(|edge| edge.kind == "unavailable_authority")
        .expect("unavailable_authority edge");
    assert_eq!(authority.key, "llm-judge");
    assert_eq!(authority.blocked_by.as_deref(), Some("unavailable_authority"));
    // 没有登记路由时必须是 null + 理由。
    assert!(authority.atlas_route.is_none());
    let reason = authority.unlock_condition.clone().expect("reason");
    assert!(reason.contains("llm-judge"));

    assert!(matches!(
        close(&store, request("loop-authority")),
        Err(HandcalcError::CloseRejected { .. })
    ));

    // 登记了真实路由时，边上必须给出那条路由。
    let mut routed_obligation = obligation("primary", vec!["latency"]);
    routed_obligation.unavailable_authority = vec!["llm-judge".into()];
    let mut routed = open_request("loop-routed");
    routed.ledger = Some(ObligationLedger {
        schema: SCHEMA_OBLIGATION_LEDGER.into(),
        obligations: vec![routed_obligation],
    });
    routed
        .atlas_routes
        .insert("llm-judge".into(), "component:proposition".into());
    open(&store, routed).expect("open");
    let routed_edges = pending_edges(&store, "loop-routed").expect("pending edges");
    let routed_authority = routed_edges
        .iter()
        .find(|edge| edge.kind == "unavailable_authority")
        .expect("unavailable_authority edge");
    assert_eq!(
        routed_authority.atlas_route.as_deref(),
        Some("component:proposition")
    );
}

/// 11 · 可恢复：另起一个全新结构体从磁盘目录继续 next / step。
#[test]
fn the_loop_survives_a_fresh_process() {
    let root = TempRoot::new("resume");
    let store = root.store();
    open(&store, open_request("loop-resume")).expect("open");
    let declaration = next(&store, "loop-resume")
        .expect("next")
        .edge
        .expect("declaration edge");
    step(
        &store,
        with_evidence(
            "loop-resume",
            declaration_evidence(&declaration, only_observation()),
        ),
    )
    .expect("declaration step");

    // 全新结构体：只拿得到目录路径。
    let fresh = HandcalcStore::at(root.path.clone());
    let resumed = next(&fresh, "loop-resume").expect("next after resume");
    let observation = resumed.edge.expect("observation edge");
    assert_eq!(observation.kind, "observation");
    step(
        &fresh,
        with_evidence("loop-resume", evidence_for(&observation, json!(12.5))),
    )
    .expect("step after resume");
    assert!(next(&fresh, "loop-resume").expect("next").closable);
}

/// 12 · next 连续两次返回同一条边（确定性）。
#[test]
fn next_is_deterministic() {
    let root = TempRoot::new("determinism");
    let store = root.store();
    open(&store, open_request("loop-deterministic")).expect("open");
    let first = next(&store, "loop-deterministic")
        .expect("next")
        .edge
        .expect("edge");
    let second = next(&store, "loop-deterministic")
        .expect("next")
        .edge
        .expect("edge");
    assert_eq!(edge_id(&first), edge_id(&second));
    assert_eq!(first.instruction, second.instruction);
}

/// 13 · ATLAS_WORK 未设置 → open 报错，且不在树内 / 当前目录写任何文件。
#[test]
fn open_without_a_work_root_fails_and_writes_nothing() {
    assert!(store::resolve_work_root(None).is_err());
    assert!(store::resolve_work_root(Some("")).is_err());
    assert!(store::resolve_work_root(Some("   ")).is_err());

    let saved = std::env::var("ATLAS_WORK").ok();
    std::env::remove_var("ATLAS_WORK");
    let outcome = HandcalcStore::from_env();
    if let Some(value) = saved {
        std::env::set_var("ATLAS_WORK", value);
    }
    assert!(
        outcome.is_err(),
        "ATLAS_WORK 未设置时必须报错，不能回落到当前目录"
    );
    assert!(
        !Path::new("handcalc").exists(),
        "不能在当前目录建 handcalc 目录"
    );
}

/// 14 · 比较类证据缺 condition.reference → 拒绝。
#[test]
fn comparison_evidence_needs_a_reference() {
    let root = TempRoot::new("comparison");
    let store = root.store();
    let mut open_input = open_request("loop-comparison");
    open_input.required_evidence = Some(HandcalcRequiredEvidence {
        observation_kinds: Vec::new(),
        comparison_relations: vec!["baseline".into()],
        counterfactual_required: false,
        negative_cases_required: false,
        independent_verifier_required: false,
    });
    open(&store, open_input).expect("open");
    let edge = next(&store, "loop-comparison")
        .expect("next")
        .edge
        .expect("comparison edge");
    assert_eq!(edge.kind, "comparison");

    let mut without_reference = evidence_for(&edge, json!("更慢"));
    without_reference.condition.reference = None;
    assert!(step(&store, with_evidence("loop-comparison", without_reference)).is_err());

    let mut with_reference = evidence_for(&edge, json!("更慢"));
    with_reference.condition.reference = Some("artifact:sha256:abc".into());
    assert!(step(&store, with_evidence("loop-comparison", with_reference)).is_ok());
}

/// 15 · 目录名与 loop.json 的 id 不一致 → list 报错，不静默列出重复的 loop。
#[test]
fn a_loop_directory_that_disagrees_with_its_manifest_is_reported() {
    let root = TempRoot::new("list-conflict");
    let store = root.store();
    open(&store, open_request("loop-listed")).expect("open");

    // 复制一份 loop.json 到另一个目录名：目录名与 loop id 不再一致。
    let copied = root.loop_dir("loop-copied");
    fs::create_dir_all(&copied).expect("create copied dir");
    fs::copy(
        root.loop_dir("loop-listed").join("loop.json"),
        copied.join("loop.json"),
    )
    .expect("copy loop.json");

    let outcome = list(&store);
    assert!(
        outcome.is_err(),
        "id 冲突必须报错，不能静默列出两个同名 loop"
    );
}
