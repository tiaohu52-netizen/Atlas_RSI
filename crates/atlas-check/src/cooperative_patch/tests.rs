use super::*;

fn patch() -> CooperativePatch {
    let zero = sha(&0.0f32.to_le_bytes());
    let one = sha(&1.0f32.to_le_bytes());
    let base = sha(b"base");
    let writes = json!([{"parameter":"layer.weight","rows":[1,2],"cols":[0,1],"dtype":"torch.float32",
        "before_digest":zero,"after_digest":one}]);
    let child = sha(&serde_json::to_vec(
        &json!({"schema":atlas_core::worker_protocol_format("weight_chain"),"parent":base,"writes":writes}),
    )
    .unwrap());
    let mut envelope = json!({"schema":SCHEMA_COOPERATIVE_PATCH,"proposal":sha(b"accepted"),"base_model_digest":base,
        "parent_chain":base,"child_chain":child,"blocks":[{"id":"a","parameter":"layer.weight",
        "rows":[1,2],"cols":[0,1],"dtype":"torch.float32","before_digest":zero,"after_digest":one,"data":"AACAPw=="}]});
    envelope["id"] = json!(sha(&serde_json::to_vec(&envelope).unwrap()));
    serde_json::from_value(envelope).unwrap()
}

#[test]
fn portable_bytes_match_the_exact_child_chain_and_the_callers_budget() {
    let ok = patch();
    verify(&ok, 4).unwrap();
    assert!(verify(&ok, 3).is_err());
    let mut wrong = ok.clone();
    wrong.blocks[0].data = "AAAAAA==".into();
    assert!(verify(&wrong, 4).is_err());
    let mut wrong = ok.clone();
    wrong.blocks[0].rows = [0, 1];
    assert!(verify(&wrong, 4).is_err());
    let mut wrong = ok.clone();
    wrong.proposal = sha(b"other");
    assert!(verify(&wrong, 4).is_err());
    let mut wrong = ok.clone();
    wrong.blocks.push(wrong.blocks[0].clone());
    assert!(verify(&wrong, 8).is_err());
    let mut nan = ok;
    nan.blocks[0].data = "AADAfw==".into();
    nan.blocks[0].after_digest = sha(&f32::NAN.to_le_bytes());
    assert!(verify(&nan, 4).is_err());
}
