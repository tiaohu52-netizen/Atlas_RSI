use super::*;
use serde_json::json;
use std::io::Write;
use std::sync::Arc;
use std::thread;

fn step(position: u64) -> Value {
    json!({"model":"m","session":"s","revision":1,"position":position,"token":5,
           "activation_moments":[{"name":"m.block","elements":2,"sum_sq":18.0}],
           "top_logits":[{"token":5,"logit":-2.5}],"elapsed_ms":0.25})
}

#[test]
fn a_forward_observation_uses_its_declared_width_and_does_not_impute_missing_data() {
    let measured = project("step", &step(1));
    assert_eq!(measured.layers[0].rms, 3.0);
    assert_eq!(measured.elapsed_ms, Some(0.25));
    assert_eq!(measured.top_logits[0].logit, -2.5);
    let mut missing = step(2);
    missing["activation_moments"][0]["elements"] = json!(0);
    let partial = project("step", &missing);
    assert!(partial.layers.is_empty());
    assert!(partial.layer_note.is_some());
    assert_eq!(partial.token, Some(5));
}

#[test]
fn trials_include_measured_comparisons_but_only_adoption_publishes_writes() {
    let candidate = json!({"id":"both","eligible":true,"gain":0.2,"global_regression":0.03,
        "worst_group_regression":0.08,"worst_retention":0.01,"reasons":[]});
    let receipt = json!({"model":"m","session":"s","revision":0,"position":3,
        "cooperation":{"study_id":"r","status":"rejected","proposal":null,"selected":null,
          "validation":{"selected":"both","candidates":[candidate],
            "interactions":[{"joint":"both","reading":{"mean_abs_interaction":0.21}}]},
          "audit":{"candidates":[{"id":"both","eligible":false,"gain":-0.01,"global_regression":0.2,
              "worst_group_regression":0.2,"worst_retention":0.19,"reasons":["retain"]}]},
          "counters":{"forwards":6,"backwards":2}}});
    let trial = project("cooperate", &receipt);
    assert!(trial.edits.is_empty() && trial.adopted_proposal.is_none());
    let summary = trial.cooperation.unwrap();
    assert!(!summary.eligible);
    assert_eq!(summary.candidates[0].gain, 0.2);
    assert_eq!(summary.audit.unwrap().worst_retention, 0.19);
    assert_eq!(summary.interactions[0].mean_abs_nats, 0.21);
    let applied = project(
        "adopt",
        &json!({"model":"m","session":"s","revision":1,"position":3,
        "adopted_proposal":"sha256:example", "edits":[{"op":"low_rank","parameter":"w.weight",
        "id":"A","rows":[0,2],"cols":[1,3],"numel":4,"dtype":"torch.bfloat16",
        "before_digest":"before","after_digest":"after"}]}),
    );
    assert_eq!(applied.adopted_proposal.as_deref(), Some("sha256:example"));
    assert_eq!(applied.edits.len(), 1);
    let written = applied.edits[0].block.as_ref().unwrap();
    assert_eq!((written.cols, &*written.after_digest), ([1, 3], "after"));
    assert!(applied.cooperation.is_none());
    let historic: DynamicsFrame = serde_json::from_value(json!({"seq":3,"action":"step"})).unwrap();
    assert!(historic.cooperation.is_none() && historic.adopted_proposal.is_none());
    let historic_write: DynamicsFrame = serde_json::from_value(json!({"seq":3,"action":"adopt",
       "edits":[{"op":"low_rank","parameter":"w.weight"}]}))
    .unwrap();
    assert!(historic_write.edits[0].block.is_none());
}

#[test]
fn observer_wakes_on_receipt_and_overrun_is_explicit() {
    let feed = Arc::new(DynamicsFeed::memory("epoch".into()));
    let clone = Arc::clone(&feed);
    let waiter = thread::spawn(move || {
        clone.read(&Cursor {
            stream: Some("epoch".into()),
            after: 0,
            wait_ms: 2000,
        })
    });
    feed.record("step", &step(1));
    let observed = waiter.join().unwrap();
    assert_eq!(observed.events.len(), 1);
    assert!(!observed.lost);
    for pos in 2..=(WINDOW as u64 + 2) {
        feed.push(DynamicsFrame {
            session: "s".into(),
            model: "m".into(),
            position: pos,
            ..Default::default()
        });
    }
    let lost = feed.read(&Cursor {
        after: 1,
        stream: Some("epoch".into()),
        wait_ms: 0,
    });
    assert!(lost.lost);
    assert_eq!(lost.first_available, 3);
    assert_eq!(lost.events.len(), BATCH);
}

#[test]
fn recording_reopens_and_discards_only_uncommitted_tail_bytes() {
    let root = std::env::temp_dir().join(format!("atlas-dynamics-{}", std::process::id()));
    let feed = DynamicsFeed::open(&root, "first".into());
    feed.record("step", &step(1));
    let first = feed.read(&Cursor::default());
    drop(feed);
    let path = root.join("dynamics/current.ndjson");
    std::fs::OpenOptions::new()
        .append(true)
        .open(path)
        .unwrap()
        .write_all(b"{")
        .unwrap();
    let restored = DynamicsFeed::open(&root, "second".into());
    restored.record("step", &step(2));
    let batch = restored.read(&Cursor {
        stream: Some(first.stream),
        after: first.cursor,
        wait_ms: 0,
    });
    assert!(batch.lost);
    assert!(batch.recording_error.is_none());
    assert_eq!(
        batch.events.iter().map(|f| f.position).collect::<Vec<_>>(),
        [1, 2]
    );
    drop(restored);
    std::fs::remove_dir_all(root).unwrap();
}
