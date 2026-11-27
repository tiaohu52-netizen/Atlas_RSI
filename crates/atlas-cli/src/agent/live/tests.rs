use std::io::Cursor;

use super::receipt;
use super::worker::{exchange, WorkerFailure};
use super::{LiveCall, LiveRuntime};
use atlas_core::worker_protocol_version;
use serde_json::{json, Value};

fn call(value: Value) -> LiveCall {
    serde_json::from_value(value).unwrap()
}

fn step() -> LiveCall {
    call(json!({
        "action": "step", "session": "s", "expected_revision": 2, "expected_position": 1
    }))
}

#[test]
fn a_separate_readout_revision_can_guard_a_token_without_moving_the_weight_revision() {
    let mut state = done()["done"]["live"].clone();
    state["readout_revision"] = json!(0);
    let before = receipt::Boundary::from_receipt(&state);
    let step = |expected| call(json!({
        "action":"step", "session":"s", "expected_position":2, "expected_revision":2,
        "expected_readout_revision":expected
    }));
    assert!(before.accepts(&step(0)));
    let set = call(json!({"action":"research","session":"s","expected_position":2,
        "expected_revision":2,"study":{"method":"readout_rows","operation":"set"}}));
    state["research"] = json!({"method":"readout_rows","committed":false,"readout_changed":true});
    state["readout_revision"] = json!(1);
    let after = receipt::Boundary::from_receipt(&state);
    assert!(before.can_advance(&set, &after));
    assert!(!after.accepts(&step(0)));
    assert!(after.accepts(&step(1)));
}

#[test]
fn peeking_preserves_the_boundary_and_research_must_acknowledge_an_actual_commit() {
    let mut frame = done();
    let old = format!("sha256:{}", "11".repeat(32));
    let new = format!("sha256:{}", "22".repeat(32));
    let state = &mut frame["done"]["live"];
    state["weight_chain"] = json!(old);
    state["token_advanced"] = json!(false);
    state["distribution"] =
        json!({"selected_token":5,"vocabulary_size":12,"selected_nll_nats":0.5,"entropy_nats":1.0});
    let peek =
        call(json!({"action":"peek","expected_revision":2,"expected_position":2,"session":"s"}));
    let research = call(
        json!({"action":"research","expected_revision":2,"expected_position":2,"session":"s","study":{}}),
    );
    let original = receipt::Boundary::from_receipt(state);
    let accepted = |call: &LiveCall, f: &Value| {
        exchange(
            &mut Vec::new(),
            &mut Cursor::new(format!("{f}\n")),
            call,
            "s",
        )
        .is_ok()
    };
    assert!(accepted(&peek, &frame));
    frame["done"]["live"]["token_advanced"] = json!(true);
    assert!(!accepted(&peek, &frame));
    frame["done"]["live"]["research"] = json!({"committed":false,"prediction_invalidated":false});
    assert!(accepted(&research, &frame));
    frame["done"]["live"]["research"] = json!({"committed":true,"prediction_invalidated":true});
    frame["done"]["live"]["revision"] = json!(3);
    let next = receipt::Boundary::from_receipt(&frame["done"]["live"]);
    assert!(!original.can_advance(&research, &next));
    frame["done"]["live"]["weight_chain"] = json!(new);
    assert!(accepted(&research, &frame));
    let committed = receipt::Boundary::from_receipt(&frame["done"]["live"]);
    assert!(original.can_advance(&research, &committed));
    let row = json!({"parameter":"w", "before_digest":old, "after_digest":new});
    frame["done"]["live"]["research"]["edits"] = json!([row]);
    assert!(!original.confirms_research_writes(&frame["done"]["live"]));
    let chain = atlas_check::cooperative_patch::weight_chain(Some(&old), &[row]).unwrap();
    frame["done"]["live"]["weight_chain"] = json!(chain);
    assert!(original.confirms_research_writes(&frame["done"]["live"]));
    frame["done"]["live"]["research"]["prediction_invalidated"] = json!(false);
    assert!(!accepted(&research, &frame));
}

fn done() -> Value {
    json!({
        "done": {
            "version": worker_protocol_version(), "n_rows": 1, "n_skipped": 0, "n_errors": 0,
            "live": {
                "session": "s", "model": "test", "revision": 2, "position": 2, "tokens": [1, 3, 5],
                "prompt_length": 1, "finished": false, "token": 5
            }
        }
    })
}

#[test]
fn a_rejected_call_leaves_the_next_terminal_record_for_its_own_call() {
    let error = json!({"error": {
        "version": worker_protocol_version(), "type": "ValueError", "message": "stale position"
    }});
    let mut replies = Cursor::new(format!("{error}\n{}\n", done()));
    let mut sent = Vec::new();
    assert!(matches!(
        exchange(&mut sent, &mut replies, &step(), "s"),
        Err(WorkerFailure::Rejected(_))
    ));
    assert_eq!(
        exchange(&mut sent, &mut replies, &step(), "s").unwrap()["token"],
        5
    );
    let text = String::from_utf8(sent).unwrap();
    let requests: Vec<Value> = text
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0]["op"], "live");
    assert_eq!(requests[0]["version"], worker_protocol_version());
    assert!(requests[0].get("include_logits").is_none());
}

#[test]
fn lost_worker_or_incompatible_reply_cannot_be_reused() {
    let mut wrong_session = done();
    wrong_session["done"]["live"]["session"] = json!("another");
    let mut wrong_token = done();
    wrong_token["done"]["live"]["token"] = json!(7);
    let mut wrong_version = done();
    wrong_version["done"]["version"] = json!("other");
    for record in [
        "".into(),
        "garbage\n".into(),
        wrong_session.to_string(),
        wrong_token.to_string(),
        wrong_version.to_string(),
    ] {
        let mut input = Cursor::new(record);
        assert!(matches!(
            exchange(&mut Vec::new(), &mut input, &step(), "s"),
            Err(WorkerFailure::Lost(_))
        ));
    }
}

#[test]
fn edits_and_close_require_the_token_and_weight_revision_observed_by_the_caller() {
    for action in ["edit", "close", "step", "adopt"] {
        let mut request =
            json!({"action":action, "session":"s", "expected_revision":0, "expected_position":1});
        if action == "edit" {
            request["edits"] = json!([{"parameter":"w", "op":"zero"}]);
            request["metric_inline_limit"] = json!(8);
        }
        if action == "adopt" {
            request["proposal"] = json!(format!("sha256:{}", "ab".repeat(32)));
        }
        assert!(serde_json::from_value::<LiveCall>(request.clone()).is_ok());
        for key in ["expected_position", "expected_revision"] {
            let mut incomplete = request.clone();
            incomplete.as_object_mut().unwrap().remove(key);
            assert!(serde_json::from_value::<LiveCall>(incomplete).is_err());
        }
    }
    let runtime = LiveRuntime::new();
    assert_eq!(
        runtime.call(call(json!({"action":"list"}))).unwrap(),
        json!({"sessions":[]})
    );
    assert!(runtime.call(step()).is_err());
}

fn study_request() -> Value {
    json!({"schema":"atlas.cooperative_edit_study/1", "id":"g", "source":"measurements",
        "regions":[{"id":"A","parameter":"layer.weight","rows":[0,1],"cols":[0,2]}],
        "cases":[], "search":{"scales":[0.1],"max_order":1,"rank":1,"relative_cutoff":0.0001},
        "policy":{"min_gain":0.001,"max_global_regression":0.1,"max_group_regression":0.1,
            "max_case_regression":0.1,"numeric_tolerance":0.0001},
        "budget":{"max_forwards":20,"max_backwards":2,"max_elements":4,"max_candidates":3}})
}

#[test]
fn trial_receipts_preserve_the_boundary_and_rejected_trials_cannot_attest_a_write() {
    let request = call(
        json!({"action":"cooperate","session":"s","expected_revision":2,
        "expected_position":2,"study":study_request()}),
    );
    let mut row = done();
    let payload = &mut row["done"]["live"];
    let digest = format!("sha256:{}", "af".repeat(32));
    payload["cooperation"] = json!({"schema":"atlas.cooperative_edit_report/1","study_id":"g",
        "status":"eligible","proposal":digest,"selected":"A","validation":{"selected":"A",
        "candidates":[{"id":"A","eligible":true,"gain":0.1,"global_regression":0.0,
        "worst_group_regression":0.0,"worst_retention":0.0}]},"audit":null,
        "study":study_request(),"provenance":{"session":"s","model":"test","revision":2,"position":2,"source":"measurements",
            "generation_prefix":"sha256:cfc87d00440d503b95b27223bdd7c42be2f142aba4da12e534f051c68b843b13"},
        "candidates":{"A":{"regions":["A"],"scale":0.1,"edits":[{
            "id":"A","parameter":"layer.weight","rows":[0,1],"cols":[0,2],"op":"low_rank",
            "before_digest":digest,"after_digest":digest,"dtype":"torch.float32","numel":2}]}},
        "counters":{"forwards":3,"backwards":1,"candidates":1,"editable_elements":2}});
    let accepts = |doc: &Value| {
        exchange(&mut Vec::new(), Cursor::new(doc.to_string()), &request, "s").is_ok()
    };
    assert!(accepts(&row));
    for (pointer, bad) in [
        ("/revision", json!(3)),
        ("/tokens/0", json!(2)),
        ("/cooperation/proposal", json!("")),
        ("/cooperation/study_id", json!("other")),
        ("/cooperation/counters/forwards", json!(21)),
        (
            "/cooperation/validation/candidates/0/eligible",
            json!(false),
        ),
        ("/cooperation/candidates/A/edits/0/rows", json!([0, 2])),
        ("/cooperation/provenance/model", json!("other checkpoint")),
    ] {
        let mut forged = row.clone();
        *forged["done"]["live"].pointer_mut(pointer).unwrap() = bad;
        assert!(!accepts(&forged), "{pointer}");
    }
    let pending = receipt::Pending::from_trial(&row["done"]["live"]).unwrap();
    let mut adoption = json!({"adopted_proposal":digest,"edits":row["done"]["live"]["cooperation"]["candidates"]["A"]["edits"]});
    assert!(pending.confirms(&adoption));
    adoption["edits"][0]["after_digest"] = json!(format!("sha256:{}", "01".repeat(32)));
    assert!(!pending.confirms(&adoption));
    let report = &mut row["done"]["live"]["cooperation"];
    report["status"] = json!("rejected");
    assert!(!accepts(&row));
    row["done"]["live"]["cooperation"]["proposal"] = Value::Null;
    row["done"]["live"]["cooperation"]["selected"] = Value::Null;
    assert!(accepts(&row));
}

#[test]
fn adoption_requires_the_requested_digest_one_revision_and_a_real_write() {
    let proposal = format!("sha256:{}", "ab".repeat(32));
    let request = call(json!({"action":"adopt","session":"s","expected_revision":1,
        "expected_position":2,"proposal":proposal}));
    let mut row = done();
    row["done"]["live"]["adopted_proposal"] = json!(proposal);
    row["done"]["live"]["effective_position"] = json!(2);
    row["done"]["live"]["edits"] = json!([{"parameter":"w.weight","op":"low_rank"}]);
    let accepts =
        |r: &Value| exchange(&mut Vec::new(), Cursor::new(r.to_string()), &request, "s").is_ok();
    assert!(accepts(&row));
    for (field, val) in [
        ("adopted_proposal", json!("other")),
        ("edits", json!([])),
        ("effective_position", json!(1)),
        ("revision", json!(3)),
    ] {
        let mut forged = row.clone();
        forged["done"]["live"][field] = val;
        assert!(!accepts(&forged), "{field}");
    }
    let base = receipt::Boundary::from_receipt(&done()["done"]["live"]);
    assert!(!base.accepts(&request));
    let equal_length_changed_prefix = {
        let mut forged = done();
        forged["done"]["live"]["tokens"][0] = json!(42);
        receipt::Boundary::from_receipt(&forged["done"]["live"])
    };
    assert!(!base.can_advance(
        &call(json!({"action":"status","session":"s"})),
        &equal_length_changed_prefix
    ));
}

#[test]
fn a_saved_trial_and_a_restore_must_acknowledge_the_exact_patch_at_the_requested_boundary() {
    // Golden byte/chain identities from Python's sorted compact UTF-8 JSON.
    let base = "sha256:cae662172fd450bb0cd710a769079c05bfc5d8e35efa6576edc7d0377afdd4a2";
    let patch = json!({"schema":"atlas.cooperative_patch/1",
        "proposal":"sha256:070c160a6299c5438070b1aa737b14fc2992ed49579c14264884886a5876f971",
        "base_model_digest":base,"parent_chain":base,
        "child_chain":"sha256:40d2e16f2fb39d67968117b763aa9ed6010cad489639d38c0c50711e1fa95b61",
        "id":"sha256:dae5de8e59e2609334b6da5a329d0237b95a971180bb5e6d00d729752e34dd58",
        "blocks":[{"id":"a","parameter":"层.weight","rows":[1,2],"cols":[0,1],"dtype":"torch.float32",
            "data":"AACAPw==","before_digest":"sha256:df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119",
            "after_digest":"sha256:e00e5eb9444182f352323374ef4e08ebcb784725fdd4fd612d7730540b3e0c8c"}]});
    let restore = call(
        json!({"action":"restore","session":"s","expected_revision":1,"expected_position":2,
        "max_bytes":4,"patch":patch}),
    );
    let adopt = call(
        json!({"action":"adopt","session":"s","expected_revision":1,"expected_position":2,
        "save_patch":true,"proposal":patch["proposal"]}),
    );
    let mut edit = patch["blocks"][0].clone();
    edit.as_object_mut().unwrap().remove("data");
    edit["op"] = json!("low_rank");
    edit["numel"] = json!(1);
    let mut row = done();
    let state = &mut row["done"]["live"];
    state["weight_digest_kind"] = json!("torch_state_sha256");
    state["base_model_digest"] = json!(base);
    state["weight_chain"] = patch["child_chain"].clone();
    state["edits"] = json!([edit]);
    state["effective_position"] = json!(2);
    state["restored_patch"] = patch["id"].clone();
    state["restored_proposal"] = patch["proposal"].clone();
    let accepts = |request: &LiveCall, result: &Value| {
        exchange(
            &mut Vec::new(),
            Cursor::new(result.to_string()),
            request,
            "s",
        )
        .is_ok()
    };
    assert!(accepts(&restore, &row));
    let mut before = row["done"]["live"].clone();
    before["revision"] = json!(1);
    before["weight_chain"] = json!(base);
    let prior = receipt::Boundary::from_receipt(&before);
    assert!(
        prior.accepts(&restore) && prior.permits_durable(&restore) && prior.confirms_parent(&patch)
    );
    let after = receipt::Boundary::from_receipt(&row["done"]["live"]);
    assert!(prior.can_advance(&restore, &after));
    assert!(!after.accepts(&restore) && !after.permits_durable(&restore));
    for (pointer, value) in [
        ("/restored_patch", json!("other")),
        ("/weight_chain", json!(base)),
        ("/edits/0/rows", json!([0, 1])),
        ("/effective_position", json!(1)),
        ("/revision", json!(1)),
    ] {
        let mut forged = row.clone();
        *forged["done"]["live"].pointer_mut(pointer).unwrap() = value;
        assert!(!accepts(&restore, &forged), "{pointer}");
    }
    let state = &mut row["done"]["live"];
    state.as_object_mut().unwrap().remove("restored_patch");
    state.as_object_mut().unwrap().remove("restored_proposal");
    state["patch"] = patch.clone();
    state["adopted_proposal"] = patch["proposal"].clone();
    assert!(accepts(&adopt, &row));
    row["done"]["live"]["patch"]["blocks"][0]["data"] = json!("AAAAAA==");
    assert!(!accepts(&adopt, &row));
}

#[test]
fn listing_busy_sessions_does_not_wait_for_an_inference_to_finish() {
    use std::sync::{mpsc, Arc, Mutex};
    use std::time::Duration;

    let runtime = Arc::new(LiveRuntime::new());
    let busy = Arc::new(Mutex::new(None));
    let guard = busy.lock().unwrap();
    let mut registry = runtime.sessions.lock().unwrap();
    registry.insert("s".into(), busy.clone());
    registry.insert("closed".into(), Arc::new(Mutex::new(None)));
    drop(registry);
    let (tx, rx) = mpsc::channel();
    let client = runtime.clone();
    let listing = std::thread::spawn(move || tx.send(client.call(LiveCall::List)).unwrap());
    let while_busy = rx.recv_timeout(Duration::from_secs(2));
    drop(guard);
    listing.join().unwrap();
    assert_eq!(while_busy.unwrap().unwrap(), json!({"sessions":["s"]}));
    assert_eq!(
        runtime.call(LiveCall::List).unwrap(),
        json!({"sessions":[]})
    );
}
