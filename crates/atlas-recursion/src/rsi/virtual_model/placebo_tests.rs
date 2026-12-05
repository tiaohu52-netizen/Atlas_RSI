//! W35 · RSI 侧 F3 安慰剂契约的证据测试与负对照。
//!
//! 这组测试描述「应当成立」的契约：安慰剂轴必须真的进入被测对象；读数必须来自测量链，
//! 不是声明推出的常量；下游信号不得把缺失折成零；闸门必须给坏仪器定罪。
//!
//! 文件分三段：
//!
//! 1. **证据**（改前实跑过红态）：声明的轴必须进对象、换轴必须换对象、
//!    下游信号不得伪称 measured。
//! 2. **闸门**（负对照常设）：固定非零读数、忽略死通路、轴泄漏、恒零仪器，
//!    四种坏仪器都必须被定罪。
//! 3. **传播**：没有测量就没有读数（None 一律 absent，不补零）。

use std::collections::BTreeMap;

use atlas_capability::{CapabilityClosureRequest, SCHEMA_CLOSURE_REQUEST};

use super::*;
use crate::rsi::env::RsiSplitSizes;
use crate::rsi::factor::{gather_factor_probes, SignalReading, STATUS_MEASURED};
use crate::rsi::proposals::{run_proposals, RsiProposalsRequest};
use crate::rsi::specimen_round::Policy;
use crate::rsi::substrate::{measure_placebo, PlaceboPlant};

/// 与被测对象毫无关系的 V1 声明轴：名字不指向任何被测维度。
fn arbitrary_v1_axis() -> PlaceboAxis {
    PlaceboAxis {
        name: "axis-that-names-nothing".into(),
        kind: "structural_zero".into(),
        tolerance: None,
    }
}

fn empty_closure() -> CapabilityClosureRequest {
    CapabilityClosureRequest {
        schema: SCHEMA_CLOSURE_REQUEST.into(),
        available: vec!["atlas.seed/1".into()],
        operations: vec![],
        max_depth: 4,
        max_nodes: 16,
    }
}

fn probe_policy() -> Policy {
    Policy {
        layout_weights: BTreeMap::from([("default".to_string(), 1.0)]),
        instrument_utility: BTreeMap::from([("probe".to_string(), 1.0)]),
    }
}

/// 探针池用的轻量模型（与 factor 测试夹具同口径：把 substrate 压到最小）。
fn small_model() -> VirtualModelSpec {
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

fn placebo_signal<'a>(signals: &'a BTreeMap<String, SignalReading>, axis: &str) -> &'a SignalReading {
    signals
        .get(&format!("virtual_model.placebo.{axis}.effect"))
        .unwrap_or_else(|| panic!("信号表里没有安慰剂轴 {axis} 的读数"))
}

/// 诚实仪器跑出来的 F3 标准物质证书（负对照的基线）。
fn honest_certificate() -> VirtualModelCertificate {
    let spec = VirtualModelSpec::calibration_standard(7);
    observe_virtual_model(&spec, 7).expect("物化 F3 标准物质").certificate
}
/// 证据 ①：声明的 V1/V2 安慰剂轴必须真的进入被测对象，读数才是实测的。
///
/// 缺陷态（红）：轴只在声明里出现，被测对象逐字不变，读数却是 status=measured、
/// observed_effect=Some(0.0) 的常量。
#[test]
fn declared_v1_axis_must_be_measured_on_a_planted_axis() {
    let bare = small_model();
    let mut planted = small_model();
    planted.placebo_axes = vec![arbitrary_v1_axis()];

    let bare_observation = observe_virtual_model(&bare, 7).expect("物化未种植的模型");
    let planted_observation = observe_virtual_model(&planted, 7).expect("物化种植后的模型");
    let reading = planted_observation
        .certificate
        .placebo_readings
        .first()
        .expect("安慰剂读数");
    let axis_in_object = bare_observation.certificate.substrate_digest
        != planted_observation.certificate.substrate_digest;
    let signature = format!(
        "status={} observed_effect={:?} provenance={}",
        reading.status, reading.observed_effect, reading.provenance
    );
    assert!(
        axis_in_object,
        "安慰剂轴必须真的进入被测对象；\
         实测签名：{signature}；轴是否进入被测对象（substrate_digest 是否随轴改变）：{axis_in_object}"
    );
}

/// 证据 ②：换掉 placebo_axes 的内容必须改变被测对象。
///
/// 缺陷态（红）：substrate_digest 逐字不变 ⇒ 安慰剂轴根本没进对象。
#[test]
fn substrate_digest_must_change_when_placebo_axes_change() {
    let mut first = small_model();
    first.placebo_axes = vec![PlaceboAxis {
        name: "axis-a".into(),
        kind: "structural_zero".into(),
        tolerance: None,
    }];
    let mut second = first.clone();
    second.placebo_axes = vec![PlaceboAxis {
        name: "axis-b".into(),
        kind: "weight_zero".into(),
        tolerance: None,
    }];

    let first_observation = observe_virtual_model(&first, 7).expect("物化第一组轴");
    let second_observation = observe_virtual_model(&second, 7).expect("物化第二组轴");
    assert_ne!(
        first_observation.certificate.substrate_digest,
        second_observation.certificate.substrate_digest,
        "换掉 placebo_axes 必须改变被测对象；逐字不变说明安慰剂轴没进对象，\
         证书上的安慰剂读数不可能是实测的"
    );
}

/// 证据 ②b：捕获面**真的携带**声明的安慰剂轴——因此证书必须如实声明这一点。
///
/// 捕获的每个 split 里每条声明的轴都有一对见证任务（接线 / 消融，同一张量两种
/// 测量语言）；两组不同的 placebo_axes 必须物化出**不同**的捕获。
#[test]
fn the_capture_carries_the_declared_placebo_axes_and_the_certificate_says_so() {
    let split = RsiSplitSizes {
        train: 2,
        dev: 1,
        sealed: 1,
    };
    let mut first = small_model();
    first.placebo_axes = vec![arbitrary_v1_axis()];
    let mut second = first.clone();
    second.placebo_axes = vec![PlaceboAxis {
        name: "axis-b".into(),
        kind: "weight_zero".into(),
        tolerance: None,
    }];
    let first_capture = capture_virtual_model(&first, 7, split).expect("捕获第一组轴");
    let second_capture = capture_virtual_model(&second, 7, split).expect("捕获第二组轴");
    assert_ne!(
        first_capture, second_capture,
        "两组不同的 placebo_axes 必须物化出不同的捕获：捕获面不携带安慰剂结构时，闭环研究的对象与证书上的安慰剂证据对不上"
    );
    assert_ne!(
        first_capture.digest(),
        second_capture.digest(),
        "捕获 digest 必须随声明的安慰剂轴改变"
    );

    let observation = observe_virtual_model(&first, 7).expect("物化带轴模型");
    let declaration = &observation.certificate.capture_placebo;
    assert!(declaration.carried, "捕获面真的携带了声明的安慰剂轴");
    assert_eq!(
        declaration.axes,
        vec!["axis-that-names-nothing".to_string()],
        "声明必须逐条列出捕获面携带的轴"
    );
    assert!(
        declaration.note.contains("携带"),
        "证书必须如实声明捕获面携带了安慰剂轴：{:?}",
        declaration
    );
}
/// 证据 ③：下游因子信号不得在轴没有进入被测对象时声称 measured。
///
/// 缺陷态（红）：substrate_digest 逐字不变（轴不在对象里），信号却是 measured。
#[test]
fn downstream_placebo_signal_must_track_the_certificate_reading() {
    let mut with_axis = small_model();
    with_axis.placebo_axes = vec![arbitrary_v1_axis()];
    let bare = small_model();

    let with_observation = observe_virtual_model(&with_axis, 7).expect("物化带轴模型");
    let bare_observation = observe_virtual_model(&bare, 7).expect("物化裸模型");
    let axis_in_object = with_observation.certificate.substrate_digest
        != bare_observation.certificate.substrate_digest;

    let proposals = run_proposals(&RsiProposalsRequest {
        closure: empty_closure(),
    });
    let ledger = proposals.ledger.clone();
    let history: Vec<crate::rsi::factor::FactorAuditRecord> = Vec::new();
    let (_probes, signals) = gather_factor_probes(
        11,
        &with_axis,
        &ledger,
        &proposals,
        &probe_policy(),
        &history,
    )
    .expect("汇聚探针");

    let signal = placebo_signal(&signals, "axis-that-names-nothing");
    let reading = with_observation
        .certificate
        .placebo_readings
        .first()
        .expect("安慰剂读数");
    assert!(
        axis_in_object,
        "轴没有进入被测对象时，下游信号 status={} value={:?} 就是伪造的测量",
        signal.status, signal.value
    );
    assert_eq!(
        signal.status, STATUS_MEASURED,
        "实测过的轴在下游必须是 measured：{:?}",
        signal
    );
    assert_eq!(
        signal.value, reading.observed_effect,
        "下游信号必须逐字等于证书读数：{:?} vs {:?}",
        signal.value, reading.observed_effect
    );
}
/// 诚实的仪器与标准的 F3 标准物质：闸门必须零违例，且读数必须是实测的。
#[test]
fn the_honest_instrument_passes_the_gate_with_measured_readings() {
    let certificate = honest_certificate();
    assert_eq!(
        certificate.placebo_violations,
        Vec::<String>::new(),
        "诚实的仪器不该被定罪：{:?}",
        certificate.placebo_violations
    );
    for reading in &certificate.placebo_readings {
        assert_eq!(reading.status, "measured", "{reading:?}");
        assert_eq!(
            reading.expected_effect,
            Some(0.0),
            "真值必须与读数分开：{reading:?}"
        );
        assert!(reading.injection.is_some(), "实测读数必须带种植位点：{reading:?}");
    }
    let v2 = certificate
        .placebo_readings
        .iter()
        .find(|reading| reading.kind == "weight_zero")
        .expect("V2 读数");
    let probe = v2.probe_effect.expect("V2 有权重探针读数");
    assert!(probe != 0.0, "换权重必须换得动这条轴：{probe}");
    assert!(
        certificate.capture_placebo.carried
            && certificate.capture_placebo.axes
                == vec!["dead-path-v1".to_string(), "dead-path-v2".to_string()],
        "捕获面现在真的携带声明的安慰剂轴，证书必须如实声明：{:?}",
        certificate.capture_placebo
    );
    assert!(
        certificate.capture_placebo.note.contains("携带"),
        "证书必须说清捕获面携带了安慰剂轴：{:?}",
        certificate.capture_placebo
    );
}
/// 负对照 ①：故意弄坏的仪器——把读数固定成非零常量——必须被闸门定罪。
///
/// 这条测试是常设的：没有负对照的闸门等于没有闸门。参照 Python 侧的做法
/// （`atlas_runtime/tests/test_specimen_instrument_gate.py:302` 把读数改成 `1e-15` 并断言
/// 被定罪），但判据是 Rust 侧自己的。
#[test]
fn broken_instrument_with_a_fixed_nonzero_reading_is_convicted() {
    let mut broken = honest_certificate();
    let reading = broken.placebo_readings.first_mut().expect("安慰剂读数");
    reading.observed_effect = Some(1e-15);
    let violations = placebo_gate_violations(&broken);
    assert!(
        !violations.is_empty(),
        "闸门必须给固定非零读数定罪：{violations:?}"
    );
    assert!(
        violations.iter().any(|violation| violation.contains("恰好")),
        "定罪理由必须指出读数不恰好为零：{violations:?}"
    );
}

/// 负对照 ②：忽略死通路的仪器（权重探针没真跑，读数恒为零）——必须被定罪。
#[test]
fn broken_instrument_that_ignores_the_dead_path_is_convicted() {
    let mut broken = honest_certificate();
    let reading = broken
        .placebo_readings
        .iter_mut()
        .find(|reading| reading.kind == "weight_zero")
        .expect("V2 安慰剂读数");
    reading.probe_effect = Some(0.0);
    let violations = placebo_gate_violations(&broken);
    assert!(
        !violations.is_empty(),
        "闸门必须给忽略死通路的仪器定罪：{violations:?}"
    );
    assert!(
        violations.iter().any(|violation| violation.contains("权重探针")),
        "定罪理由必须指出权重探针没动：{violations:?}"
    );
}

/// 负对照 ③：让安慰剂轴泄漏的仪器（读数非零）——必须被定罪。
#[test]
fn broken_instrument_that_leaks_the_axis_is_convicted() {
    let mut broken = honest_certificate();
    for reading in broken.placebo_readings.iter_mut() {
        if reading.kind == "structural_zero" {
            reading.observed_effect = Some(1e-9);
        }
    }
    let violations = placebo_gate_violations(&broken);
    assert!(
        !violations.is_empty(),
        "闸门必须给泄漏安慰剂轴的仪器定罪：{violations:?}"
    );
}
/// 负对照 ④：恒零仪器（读不出活轴）——必须被定罪。
#[test]
fn broken_instrument_that_always_reads_zero_is_convicted() {
    let mut broken = honest_certificate();
    broken.placebo_control_effect = Some(0.0);
    let violations = placebo_gate_violations(&broken);
    assert!(
        !violations.is_empty(),
        "闸门必须给恒零仪器定罪：{violations:?}"
    );
    assert!(
        violations.iter().any(|violation| violation.contains("自检")),
        "定罪理由必须指出仪器自检失败：{violations:?}"
    );
}

/// 负对照 ⑤（仪器级）：被漏接的轴（声明 V2、实际注入权重非零）必须被仪器量出来。
///
/// 这一条证明仪器本身有牙：它不是在读声明，而是在读被测对象。
#[test]
fn the_instrument_sees_a_leaking_axis() {
    let mut request = small_model().substrate;
    request.train_n = 4;
    request.sealed_n = 2;
    let mut leaking = PlaceboPlant::from_kind("leaky-axis", "weight_zero").expect("种植声明合法");
    leaking.weight = Some(0.5);
    let report = measure_placebo(&request, &[leaking]).expect("仪器可跑");
    let reading = report.readings.first().expect("逐轴读数");
    let effect = reading.paired_effect.expect("仪器给出了配对效应");
    assert!(effect > 0.0, "漏接的轴必须被仪器量出来：{effect}");
}

/// 负对照 ⑥：仪器没回答的轴——闸门必须定罪（没回答不等于通过）。
#[test]
fn an_unanswered_axis_is_convicted() {
    let mut broken = honest_certificate();
    broken.placebo_readings.clear();
    let violations = placebo_gate_violations(&broken);
    assert!(
        !violations.is_empty(),
        "闸门必须给没回答的轴定罪：{violations:?}"
    );
    assert!(
        violations.iter().any(|violation| violation.contains("没有仪器回答")),
        "定罪理由必须指出仪器没回答：{violations:?}"
    );
}
/// 传播：没有测量就没有读数——空读数必须走 absent 分支，绝不补零。
#[test]
fn a_missing_reading_propagates_as_absent_and_never_as_zero() {
    let certificate = honest_certificate();
    let reading = certificate.placebo_readings.first().expect("安慰剂读数");

    let absent = placebo_signal_state(reading, &[]);
    assert!(
        matches!(absent, PlaceboSignalState::Measured { .. }),
        "有实测读数时必须走 measured 分支：{absent:?}"
    );

    let mut without_measurement = reading.clone();
    without_measurement.observed_effect = None;
    without_measurement.status = PLACEBO_STATUS_NEEDS_BACKEND.into();
    let absent = placebo_signal_state(&without_measurement, &[]);
    match absent {
        PlaceboSignalState::Absent { status, note } => {
            assert_eq!(status, PLACEBO_STATUS_NEEDS_BACKEND);
            assert!(!note.is_empty(), "缺失必须写清原因");
        }
        other => panic!("没有测量就不许有读数分支：{other:?}"),
    }

    // 闸门没通过时读数作废。
    let invalid = placebo_signal_state(reading, &["坏仪器".to_string()]);
    assert!(
        matches!(invalid, PlaceboSignalState::Invalid { .. }),
        "闸门没通过时读数必须作废：{invalid:?}"
    );
}
