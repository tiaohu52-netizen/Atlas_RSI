use super::*;
use atlas_core::dynamics::DynamicsBatch;

fn frame(seq: u64, session: &str) -> DynamicsFrame {
    DynamicsFrame {
        seq,
        time_ms: seq,
        session: session.into(),
        model: "test model".into(),
        action: "step".into(),
        revision: 0,
        position: seq,
        token: Some(seq),
        device: None,
        forward: None,
        elapsed_ms: None,
        layers: vec![],
        layer_note: None,
        top_logits: vec![],
        edits: vec![],
        ..Default::default()
    }
}

fn batch(stream: &str, lost: bool, values: &[u64], session: &str) -> MonitorUpdate {
    MonitorUpdate::Batch(DynamicsBatch {
        stream: stream.into(),
        cursor: values.last().copied().unwrap_or(0),
        first_available: values.first().copied().unwrap_or(0),
        lost,
        recording_error: None,
        events: values.iter().map(|seq| frame(*seq, session)).collect(),
    })
}

#[test]
fn holding_a_frame_keeps_session_and_position_while_updates_arrive() {
    let mut state = ViewState::default();
    state.update(batch("first", false, &[1, 2], "ab"));
    state.move_cursor(-1);
    state.update(batch("first", false, &[3, 4], "cd"));
    assert_eq!(state.view().selected().unwrap().seq, 1);
    state.move_cursor(1);
    assert_eq!(state.view().selected().unwrap().seq, 2);
    state.toggle_follow();
    assert_eq!(state.view().selected().unwrap().session, "cd");
    state.select_session(Some("ab".into()));
    assert_eq!(state.view().selected().unwrap().seq, 2);
}

#[test]
fn reconnect_discards_duplicates_and_a_new_stream_replaces_old_clock() {
    let mut state = ViewState::default();
    state.update(batch("first", false, &[1, 2], "old"));
    state.update(MonitorUpdate::Disconnected("dropped".into()));
    state.update(batch("first", false, &[2, 3], "old"));
    assert_eq!(state.view().frames.len(), 3);
    state.toggle_follow();
    state.update(batch("second", false, &[1], "new"));
    assert!(state.following());
    assert!(state.connected);
    assert_eq!(state.view().selected().unwrap().session, "new");
    state.update(batch("second", true, &[6], "new"));
    assert!(state.has_gap);
    assert_eq!(state.view().frames.len(), 2);
}

#[test]
fn selection_uses_the_rendered_sequence_if_another_session_emits_before_click() {
    let mut state = ViewState::default();
    state.update(batch("one", false, &[1, 2], "a"));
    state.update(batch("one", false, &[3], "b"));
    state.select_frame(2, Some("module".into()));
    assert_eq!(state.view().selected().unwrap().session, "a");
    assert!(!state.following());
    assert!(!state.update(batch("one", false, &[4], "b")));
}
