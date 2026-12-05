//! 输入违例的测试：未知 kind、未知需求、空指针、缺 axis 与空产物一律具名拒绝。

use super::*;

// ---- 输入违例（具名拒绝，不是静默 missing）----
#[test]
fn unknown_kind_is_refused() {
    let mut source = twins_source(
        "axis.norm_kind",
        "norm_kind",
        "artifact:twins.1",
        &realized_report(),
    );
    source.kind = "foundry.guess".into();
    let error = collect_gate_evidence(request(&["axis.norm_kind"], vec![source]))
        .expect_err("未知 kind 必须被拒");
    assert!(error.reason().contains("未知 kind"), "{}", error.reason());
}

#[test]
fn unknown_requirement_is_refused() {
    let source = twins_source(
        "axis.not_declared",
        "norm_kind",
        "artifact:twins.1",
        &realized_report(),
    );
    let error = collect_gate_evidence(request(&["axis.norm_kind"], vec![source]))
        .expect_err("未声明的需求必须被拒");
    assert!(
        error.reason().contains("evidence_requirements"),
        "{}",
        error.reason()
    );
}

#[test]
fn empty_reference_is_refused() {
    let source = twins_source("axis.norm_kind", "norm_kind", "  ", &realized_report());
    let error = collect_gate_evidence(request(&["axis.norm_kind"], vec![source]))
        .expect_err("空证据指针必须被拒");
    assert!(error.reason().contains("reference"), "{}", error.reason());
}

#[test]
fn twins_source_without_axis_is_refused() {
    let mut source = twins_source(
        "axis.norm_kind",
        "norm_kind",
        "artifact:twins.1",
        &realized_report(),
    );
    source.axis = None;
    let error = collect_gate_evidence(request(&["axis.norm_kind"], vec![source]))
        .expect_err("孪生报告必须声明为哪个轴作证");
    assert!(error.reason().contains("axis"), "{}", error.reason());
}

#[test]
fn null_artifact_is_refused() {
    let mut source = twins_source(
        "axis.norm_kind",
        "norm_kind",
        "artifact:twins.1",
        &realized_report(),
    );
    source.artifact = Value::Null;
    let error = collect_gate_evidence(request(&["axis.norm_kind"], vec![source]))
        .expect_err("产物本体不能缺席");
    assert!(error.reason().contains("artifact"), "{}", error.reason());
}

#[test]
fn wrong_request_schema_is_refused() {
    let mut req = request(&["axis.norm_kind"], vec![]);
    req.schema = "atlas.gate_evidence_request/9".into();
    let error = collect_gate_evidence(req).expect_err("schema 必须即种类");
    assert!(error.reason().contains("schema"), "{}", error.reason());
}
