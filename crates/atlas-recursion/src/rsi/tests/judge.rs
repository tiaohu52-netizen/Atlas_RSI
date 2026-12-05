//! 判定面校准的测试：封存绑定、篡改检测与判定面增益。

use super::*;

#[test]
fn judge_calibration_is_sound_and_bound_to_the_sealed_split() {
    let request = default_request();
    let calibration = calibrate_judge(&request.capture).expect("裁判校准失败");
    assert!(
        calibration.sound(),
        "裁判必须无空校准、无误收、无漏收：{calibration:?}"
    );
    assert!(calibration.known_good >= 1, "必须有已知好样本");
    assert!(calibration.known_bad >= 1, "必须有已知坏样本");
    assert_eq!(calibration.judge_version, JUDGE_VERSION);
    assert_eq!(
        calibration.sealed_digest,
        request.capture.sealed.digest(),
        "校准必须绑定本次捕获的封存集"
    );
    assert!(
        judge_calibration_violations(&calibration).is_empty(),
        "{:?}",
        judge_calibration_violations(&calibration)
    );
    assert_eq!(
        calibration,
        calibrate_judge(&request.capture).expect("第二次校准失败"),
        "同一份捕获必须复算出同一份校准"
    );
}

#[test]
fn judge_calibration_tampering_is_detected() {
    let request = default_request();
    let calibration = calibrate_judge(&request.capture).expect("裁判校准失败");

    let mut wrong_count = calibration.clone();
    wrong_count.false_accept = 1;
    assert!(
        !judge_calibration_violations(&wrong_count).is_empty(),
        "手改误收计数必须被抓住"
    );

    let mut flipped = calibration.clone();
    flipped.cases[0].accepted = !flipped.cases[0].accepted;
    assert!(
        !judge_calibration_violations(&flipped).is_empty(),
        "翻转样本判定必须被抓住"
    );

    let mut broken_digest = calibration.clone();
    broken_digest.digest = "sha256:deadbeef".into();
    assert!(
        !judge_calibration_violations(&broken_digest).is_empty(),
        "手改校准摘要必须被抓住"
    );

    let mut report = run_rsi(&request).expect("RSI 运行失败");
    report.judge.sealed_digest = "sha256:deadbeef".into();
    assert!(
        !rsi_report_violations(&report).is_empty(),
        "报告里的裁判校准必须绑定封存集"
    );
}

#[test]
fn judge_gain_reads_a_discriminative_judge() {
    let report = run_rsi(&default_request()).expect("RSI 运行失败");
    let gain = &report.judge_gain;
    assert!(report.judge.sound());
    assert_eq!(gain.judge_version, JUDGE_VERSION);
    assert_eq!(gain.sealed_digest, report.sealed_digest);
    assert!(
        gain.discriminative,
        "已知好 / 已知坏的判定差必须为正：{gain:?}"
    );
    assert!(
        judge_gain_violations(gain, &report.judge).is_empty(),
        "{:?}",
        judge_gain_violations(gain, &report.judge)
    );

    let mut broken = gain.clone();
    broken.youden_j = -1.0;
    assert!(
        !judge_gain_violations(&broken, &report.judge).is_empty(),
        "手改判定差必须被抓住"
    );
}
