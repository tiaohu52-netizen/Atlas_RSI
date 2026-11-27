//! Capture-contract invariants (declaration before execution, results after).
//!
//! 断言按 `DESIGN_CAPTURE_TAPS_20261025.md` §6 的六条不变量逐条写。

use super::*;
// 显式导入而不是依赖 `use super::*` 带出父模块的私有 `use`：两者语义有歧义。
use serde_json::Map;

fn selector(axis: &str, index: TapIndex) -> TapSelector {
    TapSelector { axis: axis.into(), index }
}

fn tap(id: &str) -> TapSpec {
    TapSpec {
        id: id.into(),
        tensor: format!("activation:{id}"),
        frame: Some("model.layers.3.native".into()),
        selectors: vec![selector("position", TapIndex::At(-1))],
        when: TapWhen { event: "t2".into(), phase: TapPhase::Before },
        payload: TapPayload { mode: PayloadMode::Summary, max_bytes: 0 },
        summary: vec!["rms".into(), "l2_norm".into()],
        meta: Map::new(),
    }
}

fn declaration(taps: Vec<TapSpec>) -> CaptureDeclaration {
    CaptureDeclaration {
        schema: SCHEMA_CAPTURE_TAPS.into(),
        run_ref: Some(CaptureRunRef { realization: "sha256:model".into(), context_digest: "sha256:ctx".into() }),
        taps,
        interventions: Vec::new(),
        hardware: Vec::new(),
    }
}

fn result(tap: &str) -> TapResult {
    TapResult {
        schema: SCHEMA_CAPTURE_RESULT.into(),
        tap: tap.into(),
        status: OBSERVED.into(),
        dtype: "bf16".into(),
        shape: vec![1, 64],
        digest: None,
        payload: ResultPayload { mode: PayloadMode::Summary, reason: Some("max_bytes".into()) },
        summary: [("rms".to_string(), 0.913), ("l2_norm".to_string(), 7.30)].into_iter().collect(),
        frame: Some("model.layers.3.native".into()),
        sequence: 2,
        meta: BTreeMap::new(),
    }
}

#[test]
fn a_minimal_declaration_is_valid() {
    assert!(declaration_violations(&declaration(vec![tap("blk3.attn.out@t2")])).is_empty());
}

#[test]
fn whole_tensor_taps_are_not_expressible() {
    let mut spec = tap("t");
    spec.selectors.clear();
    let violations = declaration_violations(&declaration(vec![spec]));
    assert!(violations.iter().any(|message| message.contains("selectors are required")), "{violations:?}");
}

#[test]
fn ranges_must_be_ordered() {
    let mut spec = tap("t");
    spec.selectors = vec![selector("feature", TapIndex::Range { start: 64, end: 0 })];
    let violations = declaration_violations(&declaration(vec![spec]));
    assert!(violations.iter().any(|message| message.contains("range end is before")), "{violations:?}");
}

#[test]
fn payload_budget_matches_the_retention_mode() {
    let mut summary_with_bytes = tap("t");
    summary_with_bytes.payload = TapPayload { mode: PayloadMode::Summary, max_bytes: 64 };
    assert!(declaration_violations(&declaration(vec![summary_with_bytes]))
        .iter()
        .any(|message| message.contains("summary mode must declare max_bytes=0")));

    let mut slice_without_bytes = tap("t");
    slice_without_bytes.payload = TapPayload { mode: PayloadMode::Slice, max_bytes: 0 };
    assert!(declaration_violations(&declaration(vec![slice_without_bytes]))
        .iter()
        .any(|message| message.contains("needs a positive byte budget")));
}

#[test]
fn duplicate_tap_ids_are_rejected() {
    let violations = declaration_violations(&declaration(vec![tap("same"), tap("same")]));
    assert!(violations.iter().any(|message| message.contains("declared twice")), "{violations:?}");
}

#[test]
fn hardware_counters_need_device_scope_and_aggregation() {
    let mut plan = declaration(vec![tap("t")]);
    plan.hardware = vec![HardwareTap {
        counter: "device.kernel_time_us".into(),
        scope: "run".into(),
        device: String::new(),
        aggregation: "sum".into(),
    }];
    let violations = declaration_violations(&plan);
    assert!(violations.iter().any(|message| message.contains("device")), "{violations:?}");
}

#[test]
fn interventions_target_declared_taps_and_have_unique_order() {
    let mut plan = declaration(vec![tap("t")]);
    plan.interventions = vec![
        InterventionSpec { id: "a".into(), kind: "zero".into(), target: "t".into(), order: 0, parallel_group: None, meta: Map::new() },
        InterventionSpec { id: "b".into(), kind: "scale".into(), target: "t".into(), order: 0, parallel_group: None, meta: Map::new() },
        InterventionSpec { id: "c".into(), kind: "zero".into(), target: "missing".into(), order: 2, parallel_group: None, meta: Map::new() },
    ];
    let violations = declaration_violations(&plan);
    assert!(violations.iter().any(|message| message.contains("order 0 is declared twice")), "{violations:?}");
    assert!(violations.iter().any(|message| message.contains("not a declared tap")), "{violations:?}");
}

#[test]
fn non_observed_results_carry_no_summary_or_digest() {
    let mut missing = result("t");
    missing.status = "missing".into();
    missing.digest = Some("sha256:x".into());
    assert!(result_violations(&missing).iter().any(|message| message.contains("must not carry")), "{:?}", result_violations(&missing));

    let mut needs = result("t");
    needs.status = "needs_backend".into();
    needs.summary.clear();
    assert!(result_violations(&needs).is_empty(), "needs_backend 无摘要即合法：{:?}", result_violations(&needs));

    let mut unknown = result("t");
    unknown.status = "guessed".into();
    assert!(result_violations(&unknown).iter().any(|message| message.contains("not one of")));
}

#[test]
fn observed_results_must_retain_something() {
    let mut empty = result("t");
    empty.summary.clear();
    assert!(result_violations(&empty).iter().any(|message| message.contains("summary or a retained payload")));

    let mut summary_with_digest = result("t");
    summary_with_digest.digest = Some("sha256:x".into());
    assert!(result_violations(&summary_with_digest).iter().any(|message| message.contains("unverifiable")));

    let mut summary_without_reason = result("t");
    summary_without_reason.payload.reason = None;
    assert!(result_violations(&summary_without_reason).iter().any(|message| message.contains("why the payload was not retained")));

    let mut retained = result("t");
    retained.payload = ResultPayload { mode: PayloadMode::Slice, reason: None };
    assert!(result_violations(&retained).iter().any(|message| message.contains("content digest")));
    retained.digest = Some("sha256:x".into());
    assert!(result_violations(&retained).is_empty(), "{:?}", result_violations(&retained));
}

#[test]
fn nonfinite_count_and_min_max_must_agree() {
    let mut contradictory = result("t");
    contradictory.summary.insert("nonfinite_count".into(), 3.0);
    contradictory.summary.insert("min".into(), -1.0);
    assert!(result_violations(&contradictory)
        .iter()
        .any(|message| message.contains("contradicts a finite min/max range")));
}

#[test]
fn results_must_match_the_declaration_one_to_one() {
    let plan = declaration(vec![tap("a"), tap("b")]);

    let extra = alignment_violations(&plan, &[result("a"), result("b"), result("c")]);
    assert!(extra.iter().any(|message| message.contains("was never declared")), "{extra:?}");

    let missing = alignment_violations(&plan, &[result("a")]);
    assert!(missing.iter().any(|message| message.contains("has 0 results")), "{missing:?}");

    let mut mismatched = result("a");
    mismatched.payload.mode = PayloadMode::Slice;
    mismatched.digest = Some("sha256:x".into());
    mismatched.payload.reason = None;
    let violations = alignment_violations(&plan, &[mismatched, result("b")]);
    assert!(violations.iter().any(|message| message.contains("was declared Summary")), "{violations:?}");

    let mut moved = result("a");
    moved.frame = Some("other.frame".into());
    let violations = alignment_violations(&plan, &[moved, result("b")]);
    assert!(violations.iter().any(|message| message.contains("different frame")), "{violations:?}");
}
