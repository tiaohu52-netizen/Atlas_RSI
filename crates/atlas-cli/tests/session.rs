mod common;

use common::{atlas, combined, temp_dir};
use serde_json::Value;

#[test]
fn session_open_append_show_round_trip_and_checks() {
    let dir = temp_dir("session");
    let session_path = dir.join("session.json");
    let appended_path = dir.join("session2.json");
    let session_arg = session_path.to_string_lossy().into_owned();
    let appended_arg = appended_path.to_string_lossy().into_owned();

    let open = atlas(&[
        "session",
        "open",
        "--id",
        "s1",
        "--created-at",
        "2026-10-30T09:00:00Z",
        "--bindings",
        "main=synth:dense@r0#sha256:abc",
        "--out",
        &session_arg,
    ]);
    assert!(open.status.success(), "{}", combined(&open));

    let append = atlas(&[
        "session",
        "append",
        &session_arg,
        "--question",
        "NLL on window A?",
        "--operation",
        "readout.nll",
        "--result-ref",
        "sha256:deadbeef",
        "--evidence",
        "e1,e2",
        "--status",
        "ok",
        "--out",
        &appended_arg,
    ]);
    assert!(append.status.success(), "{}", combined(&append));

    let append_missing = atlas(&[
        "session",
        "append",
        &appended_arg,
        "--question",
        "unknown?",
        "--operation",
        "readout.nll",
        "--status",
        "needs_backend",
        "--out",
        &appended_arg,
    ]);
    assert!(!append_missing.status.success());
    assert!(combined(&append_missing).contains("unresolved"));

    let show = atlas(&["session", "show", &appended_arg, "--json"]);
    assert!(show.status.success(), "{}", combined(&show));
    let report: Value = serde_json::from_slice(&show.stdout).unwrap();
    assert_eq!(report["schema"], "atlas.session_report/1");
    assert_eq!(report["status"], "ok");
    assert_eq!(report["n_entries"], 1);
    assert_eq!(report["evidence"][1], "e2");

    let check = atlas(&["check", &appended_arg, "--json"]);
    assert!(check.status.success(), "{}", combined(&check));
}

#[test]
fn model_view_is_a_checked_artifact() {
    let dir = temp_dir("session-view");
    let path = dir.join("view.json");
    let path_arg = path.to_string_lossy().into_owned();
    let view = atlas(&[
        "session",
        "view",
        "--id",
        "v1",
        "--model",
        "synth:dense",
        "--revision",
        "r0",
        "--producer",
        "readout.nll",
        "--out",
        &path_arg,
    ]);
    assert!(view.status.success(), "{}", combined(&view));
    let check = atlas(&["check", &path_arg, "--json"]);
    assert!(check.status.success(), "{}", combined(&check));
    let report: Value = serde_json::from_slice(&check.stdout).unwrap();
    assert!(report["checks"]
        .as_array()
        .unwrap()
        .iter()
        .any(|item| item["name"] == "lint:session.model_view_consistent"));
}
