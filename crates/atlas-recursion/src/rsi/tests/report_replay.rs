//! 报告复算的测试：C1/C4/C5 重算、篡改检测、确定性与单次捕获封闭性。

use super::*;

#[test]
fn end_to_end_c1_c4_c5_and_recompute() {
    let mut request = RsiRequest::capture(7, 3, split()).expect("捕获失败");
    request.candidates_per_round = 3;
    let report = run_rsi(&request).expect("RSI 运行失败");
    assert!(report.c1.established, "C1 未成立：{:?}", report.c1);
    assert!(report.c1.rounds_with_gain >= 1);
    assert!(report.c4.established, "C4 未成立：{:?}", report.c4);
    assert!(report.c4.main_sealed > report.c4.baseline_sealed);
    assert!(report.c5.compounded, "C5 未复合：{:?}", report.c5);
    assert!(report.c5.non_decaying);
    assert!(
        rsi_report_violations(&report).is_empty(),
        "{:?}",
        rsi_report_violations(&report)
    );
}

#[test]
fn report_tampering_is_detected() {
    let report = run_rsi(&default_request()).expect("RSI 运行失败");
    let mut tampered = report.clone();
    tampered.main.sealed_best = 0.999;
    assert!(!rsi_report_violations(&tampered).is_empty());
    let mut digest_only = report.clone();
    digest_only.report_digest = "sha256:deadbeef".into();
    assert!(!rsi_report_violations(&digest_only).is_empty());
}

#[test]
fn runs_are_deterministic() {
    let request = default_request();
    let left = run_rsi(&request).expect("RSI 运行失败");
    let right = run_rsi(&request).expect("RSI 运行失败");
    assert_eq!(
        left.report_digest, right.report_digest,
        "同一请求必须复算出同一报告"
    );
    assert_eq!(left.main, right.main);
    assert_eq!(left.baseline, right.baseline);
}

#[test]
fn report_is_closed_over_one_capture_without_user_or_backend_states() {
    let request = default_request();
    let captured = request.capture.digest();
    let report = run_rsi(&request).expect("RSI 运行失败");
    assert_eq!(
        report.request.capture.digest(),
        captured,
        "回路不得改写捕获数据（一次取数，后续只读）"
    );
    let json = serde_json::to_string(&report).expect("报告必须可序列化");
    for forbidden in ["needs_backend", "ratification", "adjudicator", "approved"] {
        assert!(!json.contains(forbidden), "报告不应出现 `{forbidden}`");
    }
    assert!(rsi_report_violations(&report).is_empty());
}

#[test]
fn capture_rejects_overlapping_splits() {
    let mut capture = RsiCapture::capture(9, 3, split()).expect("捕获失败");
    capture.sealed.tasks[0].tensor.name = capture.dev.tasks[0].tensor.name.clone();
    assert!(
        capture.validate().is_err(),
        "sealed 与 dev 张量名重叠必须被拒绝"
    );
}
