use super::*;
use serde_json::json;

#[test]
fn adoption_is_bound_to_the_selected_proposal_and_its_own_boundary() {
    let proposal = format!("sha256:{}", "ab".repeat(32));
    let state = json!({"session":"s", "revision":2, "position":3, "cooperation":{
        "status":"eligible","proposal":proposal,"selected":"A+B"
    }});
    let adopt = json!({"action":"adopt"});
    let bound = serde_json::to_value(bind(&adopt, Some(&state)).unwrap()).unwrap();
    assert_eq!(
        bound,
        json!({"action":"adopt","session":"s","expected_revision":2,
        "expected_position":3,"proposal":proposal})
    );
    for bad in [
        json!({"status":"rejected","proposal":null}),
        json!({"status":"eligible","proposal":null}),
    ] {
        let mut state = state.clone();
        state["cooperation"] = bad;
        assert!(bind(&adopt, Some(&state)).is_err());
    }
    assert!(bind(&json!({"action":"adopt","proposal":"other"}), Some(&state)).is_err());
}

#[test]
fn a_one_shot_worker_step_cannot_advertise_a_resident_handle() {
    assert!(require_ephemeral_request(&json!({"op":"live","action":"open"})).is_err());
    assert!(require_ephemeral_request(&json!({"op":"generate"})).is_ok());
}

#[test]
fn a_deferred_step_uses_only_the_boundary_observed_by_its_source() {
    let observed = json!({"session":"s", "revision":2, "position":3, "tokens":[5,4,3,2,1]});
    let request = json!({"action":"step", "include_logits":true});
    assert!(
        validate(&request, Some("parent"), false, |id| (id == "parent")
            .then_some(Receipt::Boundary))
        .is_ok()
    );
    assert!(validate(&request, None, false, |_| Some(Receipt::Boundary)).is_err());
    assert_eq!(
        serde_json::to_value(bind(&request, Some(&observed)).unwrap()).unwrap(),
        json!({
            "action":"step", "session":"s", "expected_revision":2, "expected_position":3, "include_logits":true
        })
    );
    for (key, conflict) in [
        ("session", json!("other")),
        ("expected_revision", json!(1)),
        ("expected_position", json!(4)),
    ] {
        let mut conflicting = request.clone();
        conflicting[key] = conflict;
        assert!(bind(&conflicting, Some(&observed)).is_err());
    }
    assert!(bind(&request, Some(&json!({"session":"s", "position":3}))).is_err());
}

#[test]
fn binding_requires_a_preceding_session_and_an_action_that_consumes_it() {
    let observed = json!({"session":"s", "revision":2, "position":3});
    let request = json!({"action":"parameters"});
    assert!(validate(&request, Some("future"), false, |_| None).is_err());
    let parameters = bind(&request, Some(&observed)).unwrap();
    assert_eq!(
        serde_json::to_value(parameters).unwrap(),
        json!({"action":"parameters","session":"s"})
    );
    for request in [
        json!({"action":"list"}),
        json!({"action":"open","model":"toy","input_ids":[1]}),
    ] {
        assert!(bind(&request, Some(&observed)).is_err());
    }
    for request in [json!({"action":"list"}), json!({"action":"close"})] {
        assert!(receipt(&Action::Live {
            request,
            after: None,
            if_eligible: false,
        })
        .is_none());
    }
    assert!(validate(
        &json!({"action":"status","session":null}),
        Some("prior"),
        false,
        |_| Some(Receipt::Boundary)
    )
    .is_err());
}

#[test]
fn skip_on_rejection_checks_the_actual_session_before_returning_a_new_receipt() {
    let base = json!({"model":"m","session":"s","position":3,"revision":1,"tokens":[1,2,3,4]});
    let mut prior = base.clone();
    prior["cooperation"] = json!({"status":"rejected","study_id":"fit","proposal":null});
    let req = json!({"action":"adopt"});
    assert!(validate(&req, Some("fit"), true, |_| Some(Receipt::Study)).is_ok());
    assert!(validate(&req, Some("status"), true, |_| Some(Receipt::Boundary)).is_err());
    let skipped = skipped_adoption(&req, &prior, base.clone()).unwrap();
    assert_eq!(skipped["adoption"]["status"], "skipped");
    assert_eq!(skipped["revision"], 1);
    let mut raced = base;
    raced["tokens"][3] = json!(9);
    assert!(skipped_adoption(&req, &prior, raced).is_err());
    let mut another_model = prior.clone();
    another_model["weight_chain"] = json!("other history");
    assert!(skipped_adoption(&req, &prior, another_model).is_err());
}

#[test]
fn restore_recognizes_saved_adoptions_and_requires_an_explicit_byte_limit() {
    let action = Action::Live {
        request: json!({"action":"adopt", "save_patch":true}),
        after: Some("trial".into()),
        if_eligible: true,
    };
    let mut measured = json!({"patch":{"schema":SCHEMA_COOPERATIVE_PATCH,"id":"p"}});
    let output = take_output(&action, &mut measured).unwrap().unwrap();
    assert_eq!(output.schema, SCHEMA_COOPERATIVE_PATCH);
    assert_eq!(output.value["id"], "p");
    assert!(
        take_output(&action, &mut json!({"adoption":{"status":"skipped"}}))
            .unwrap()
            .is_none()
    );
    let mut restore = json!({"action":"restore", "max_bytes":4, "patch":{
        "kind":"step", "step":"saved", "pointer":"", "schema":SCHEMA_COOPERATIVE_PATCH
    }});
    assert!(validate(&restore, Some("reopened"), false, |_| Some(
        Receipt::Boundary
    ))
    .is_ok());
    assert!(
        matches!(input_binding(&restore).unwrap(), Some(("patch", InputValue::Step{step,..})) if step=="saved")
    );
    restore["patch"]["schema"] = json!(SCHEMA_COOPERATIVE_EDIT_STUDY);
    assert!(input_binding(&restore).is_err());
    restore["max_bytes"] = json!(0);
    assert!(validate(&restore, Some("reopened"), false, |_| Some(
        Receipt::Boundary
    ))
    .is_err());
    restore.as_object_mut().unwrap().remove("max_bytes");
    assert!(validate(&restore, Some("reopened"), false, |_| Some(
        Receipt::Boundary
    ))
    .is_err());
}

#[test]
fn live_studies_accept_typed_prior_calculations_and_check_their_declared_type() {
    let study = json!({"kind":"step","step":"expected","schema":SCHEMA_COOPERATIVE_EDIT_STUDY,"pointer":""});
    let mut request = json!({"action":"cooperate","study":study});
    assert!(validate(&request, Some("open"), false, |_| Some(Receipt::Boundary)).is_ok());
    assert!(
        matches!(input_binding(&request).unwrap(), Some(("study",InputValue::Step { step, .. })) if step == "expected")
    );
    request["study"]["schema"] = json!("atlas.value.number/1");
    assert!(input_binding(&request).is_err());
}
