use super::*;
use crate::MonitorUpdate;
use atlas_core::dynamics::{DynamicsBatch, DynamicsFrame, LayerSample};

#[test]
fn missing_readings_remain_missing_and_published_modules_are_selectable() {
    let mut state = ViewState::default();
    let mut frame = DynamicsFrame {
        seq: 1,
        position: 1,
        session: "s".into(),
        action: "step".into(),
        layer_note: Some("module output was absent".into()),
        ..Default::default()
    };
    let batch = |frame: DynamicsFrame| {
        MonitorUpdate::Batch(DynamicsBatch {
            stream: "stream".into(),
            events: vec![frame],
            ..Default::default()
        })
    };
    state.update(batch(frame.clone()));
    let missing = render(1100, 710, &state);
    assert!(!missing
        .hits
        .iter()
        .any(|(_, hit)| matches!(hit, Action::Focus(_, Some(_)))));
    assert!(missing
        .draws
        .iter()
        .any(|item| matches!(item,Draw::Text(_,t,..) if t=="module output was absent")));
    frame.seq = 2;
    frame.position = 2;
    frame.layer_note = None;
    frame.layers.push(LayerSample {
        name: "actual.name".into(),
        rms: 0.0,
    });
    state.update(batch(frame));
    let observed = render(1100, 710, &state);
    assert!(observed
        .hits
        .iter()
        .any(|(_, hit)| matches!(hit,Action::Focus(2,Some(name)) if name=="actual.name")));
}

#[test]
fn measured_candidates_have_selectable_rows_and_an_audit_veto_is_visible() {
    use atlas_core::dynamics::{CandidateReading, CooperativeReading};
    let measured = CandidateReading {
        id: "A+B".into(),
        eligible: true,
        gain: 0.05,
        global_regression: 0.012,
        worst_group_regression: 0.015,
        worst_retention: 0.032,
        reason: None,
    };
    let frame = DynamicsFrame {
        session: "s".into(),
        seq: 9,
        revision: 1,
        position: 4,
        action: "cooperate".into(),
        cooperation: Some(CooperativeReading {
            study_id: "development".into(),
            eligible: false,
            proposal: None,
            validation_selected: Some(measured.id.clone()),
            candidate_count: 1,
            candidates: vec![measured.clone()],
            origin_revision: None,
            original: vec![],
            audit: Some(CandidateReading {
                eligible: false,
                ..measured
            }),
            interactions: vec![],
            forwards: 15,
            backwards: 4,
        }),
        ..Default::default()
    };
    let mut state = ViewState::default();
    state.update(MonitorUpdate::Batch(DynamicsBatch {
        stream: "t".into(),
        events: vec![frame],
        ..Default::default()
    }));
    let scene = render(1150, 750, &state);
    assert!(scene
        .hits
        .iter()
        .any(|(_, hit)| matches!(hit,Action::Candidate(9,id) if id=="A+B")));
    for text in ["候选验证", "留出审计未通过", "0.032"] {
        assert!(
            scene
                .draws
                .iter()
                .any(|v| matches!(v,Draw::Text(_,t,..) if t==text)),
            "{text}"
        );
    }
    state.select_candidate(9, "A+B".into());
    assert_eq!(state.selected_candidate.as_deref(), Some("A+B"));
    let compact = render(740, 680, &state);
    assert!(compact
        .draws
        .iter()
        .any(|v| matches!(v,Draw::Text(_,t,..) if t=="留出增益")));
}

#[test]
fn patch_restoration_displays_the_actual_rectangle_and_stored_byte_change() {
    use atlas_core::dynamics::{EditMark, WrittenBlock};
    let frame = DynamicsFrame {
        session: "s".into(),
        seq: 7,
        action: "restore".into(),
        revision: 1,
        edits: vec![EditMark {
            parameter: "second.layer".into(),
            op: "low_rank".into(),
            block: Some(WrittenBlock {
                id: "A".into(),
                rows: [3, 5],
                cols: [0, 2],
                numel: 4,
                dtype: "torch.float32".into(),
                before_digest: "sha256:abc".into(),
                after_digest: "sha256:def".into(),
            }),
        }],
        restored_patch: Some("sha256:patch".into()),
        ..Default::default()
    };
    let mut state = ViewState::default();
    state.update(MonitorUpdate::Batch(DynamicsBatch {
        stream: "record".into(),
        events: vec![frame],
        ..Default::default()
    }));
    let scene = render(1150, 750, &state);
    for expected in [
        "已写入的权重区域",
        "second.layer",
        "A  ·  float32  ·  4 个参数",
        "行 [3, 5)     列 [0, 2)",
        "写前 abc     →     写后 def",
        "恢复补丁",
    ] {
        assert!(
            scene
                .draws
                .iter()
                .any(|d| matches!(d,Draw::Text(_,t,..) if t==expected)),
            "{expected}"
        );
    }
}

#[test]
fn narration_card_renders_title_body_and_evidence_binding_in_inspector() {
    use atlas_core::dynamics::{
        EvidenceDigest, NarrationPrecision, NarrationReading, NarrationStatus,
    };
    let frame = DynamicsFrame {
        session: "s-narr".into(),
        seq: 5,
        revision: 1,
        position: 3,
        action: "probe".into(),
        narration: Some(NarrationReading {
            subject: "receipt".into(),
            evidence_digest: EvidenceDigest::parse(
                "sha256:24d0154a95eea52976fc5653cf390cea2a0011b76071006e1d13d7973c91e52c",
            )
            .expect("valid digest"),
            precision: NarrationPrecision::P1,
            status: NarrationStatus::Undetermined,
            title: "缺参照，结论未定".into(),
            body: "两次读数口径不同，不可比；补一次同口径配对即可裁定。".into(),
            conditions: Default::default(),
            next: Some("atlas check <回执.json>".into()),
            verified: true,
            verification: Some("sha256 matched evidence.json".into()),
        }),
        ..Default::default()
    };
    let mut state = ViewState::default();
    state.update(MonitorUpdate::Batch(DynamicsBatch {
        stream: "narr".into(),
        events: vec![frame],
        ..Default::default()
    }));
    let scene = render(1150, 750, &state);
    for expected in [
        "转述 · P1 · undetermined · 已验证",
        "缺参照，结论未定",
        "下一步: atlas check <回执.json>",
        "证据 sha256:24d0154a95eea52976fc5653cf390cea2a0011b76071006e1d13d7973c91e52c",
    ] {
        assert!(
            scene
                .draws
                .iter()
                .any(|d| matches!(d, Draw::Text(_, t, ..) if t == expected)),
            "missing text: {expected}"
        );
    }
    let texts: Vec<&str> = scene
        .draws
        .iter()
        .filter_map(|d| match d {
            Draw::Text(_, text, ..) => Some(text.as_str()),
            _ => None,
        })
        .collect();
    for fragment in ["两次读数口径不同", "补一次同口径配对"] {
        assert!(
            texts.iter().any(|text| text.contains(fragment)),
            "missing body fragment: {fragment}"
        );
    }
}

#[test]
fn mechanism_card_renders_margin_interval_and_counterexample_in_inspector() {
    use atlas_core::dynamics::MechanismReading;
    let frame = DynamicsFrame {
        session: "s-mech".into(),
        seq: 4,
        revision: 1,
        position: 2,
        action: "probe".into(),
        mechanism: Some(MechanismReading {
            probe_kind: "diff_certify".into(),
            precision: "P0".into(),
            status: "refuted".into(),
            margin_to_flip: Some(0.125),
            interval_lower: Some(-0.2),
            interval_upper: Some(0.2),
            dominant_axes: vec!["layer_0:d_spec=0.1".into()],
            counterexample: Some("step=0 tok=2->5".into()),
        }),
        ..Default::default()
    };
    let mut state = ViewState::default();
    state.update(MonitorUpdate::Batch(DynamicsBatch {
        stream: "mech".into(),
        events: vec![frame],
        ..Default::default()
    }));
    let scene = render(1150, 750, &state);
    for expected in [
        "机理探针",
        "diff_certify · P0 · refuted",
        "翻转余量",
        "包络区间",
        "反例: step=0 tok=2->5",
    ] {
        assert!(
            scene
                .draws
                .iter()
                .any(|d| matches!(d, Draw::Text(_, t, ..) if t == expected)),
            "missing text: {expected}"
        );
    }
}
