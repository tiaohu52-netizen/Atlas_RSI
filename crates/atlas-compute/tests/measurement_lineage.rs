//! Context propagation is checked independently of the arithmetic result.
use atlas_backend::BackendStatus;
use atlas_compute::{build, evaluate_with_values, merge, Computation, ComputeStatus};
use serde_json::{json, Value};

fn calculation(left: Value, right: Value, op: &str, output_meta: Value) -> Computation {
    serde_json::from_value(json!({
      "schema":"atlas.computation/2", "id":"lineage",
      "inputs":[
        {"id":"x","role":"artifact","unit":"scalar","value":2,"meta":left},
        {"id":"y","role":"artifact","unit":"scalar","value":3,"meta":right}
      ],
      "nodes":[
        {"id":"a","op":"atlas.affine","level":"l2","args":[{"port":"x","input":"x"}],"params":{"a":1,"b":0},"outputs":[{"name":"v","identity":{"unit":"scalar","estimator":"e"}}]},
        {"id":"b","op":"atlas.affine","level":"l2","args":[{"port":"x","input":"y"}],"params":{"a":1,"b":0},"outputs":[{"name":"v","identity":{"unit":"scalar","estimator":"e"}}]},
        {"id":"c","op":op,"level":if op == "atlas.add" {"l2"} else {"l1"},"args":[{"port":"x","node":"a","output":"v"},{"port":"y","node":"b","output":"v"}],"outputs":[{"name":"v","identity":{"unit":"scalar","estimator":"e"}}]}
      ],
      "outputs":[{"id":"out","node":"c","port":"v","quantity":"derived","meta":output_meta}]
    })).unwrap()
            }

#[test]
fn matching_source_context_survives_multistep_and_dispatch() {
    let context = json!({"measurement_context":{"eval_pos":[0],"samples":["row-a"]}});
    let comp = calculation(context.clone(), context, "atlas.add", json!({}));
    let eval = evaluate_with_values(&comp).unwrap();
    assert_eq!(eval.result.status, ComputeStatus::Ok);
    let out = &eval.result.outputs[0];
    assert_eq!(out.value, Some(json!(5.0)));
    assert_eq!(out.meta["measurement_context"]["eval_pos"], json!([0]));
    assert_eq!(out.meta["measurement_context_lineage"]["sources"]["input:x"]["samples"], json!(["row-a"]));
    let packet = build(&comp, &eval);
    assert_eq!(packet.resolved["a"]["v"].meta["measurement_context"]["samples"], json!(["row-a"]));
}

#[test]
fn conflicting_or_unknown_sources_cannot_be_replaced_by_an_output_claim() {
    let x = json!({"measurement_context":{"eval_pos":[0],"samples":["a"]}});
    for y in [json!({"measurement_context":{"eval_pos":[1],"samples":["a"]}}), json!({})] {
        let comp = calculation(x.clone(), y, "atlas.add", json!({"measurement_context":{"eval_pos":[0]}}));
        let eval = evaluate_with_values(&comp).unwrap();
        assert_eq!(eval.result.outputs[0].value, Some(json!(5.0)));
        assert!(eval.result.outputs[0].meta["measurement_context"]["eval_pos"].is_null());
        assert_eq!(eval.result.outputs[0].meta["measurement_context_claim"]["eval_pos"], json!([0]));
    }
}

#[test]
fn external_adoption_does_not_claim_verified_execution_context() {
    let context = json!({"measurement_context":{"eval_pos":[0],"samples":["a"]}});
    let comp = calculation(context.clone(), context, "backend.example", json!({}));
    let internal = evaluate_with_values(&comp).unwrap();
    let packet = build(&comp, &internal);
    assert_eq!(packet.resolved["a"]["v"].meta["measurement_context"]["eval_pos"], json!([0]));
    let mut external = internal.result.clone();
    external.status = ComputeStatus::Ok;
    external.outputs[0].status = BackendStatus::Ok;
    external.outputs[0].value = Some(json!(5.0));
    external.outputs[0].reason = None;
    external.outputs[0]
        .derivation
        .as_mut()
        .expect("internal derivation")
        .value = Some(json!(5.0));
    external.outputs[0].meta.insert("measurement_context".into(), json!({"eval_pos":[99]}));
    let merged = merge(&comp, &internal, &external, "test", &build(&comp, &internal), None).unwrap();
    let meta = &merged.outputs[0].meta;
    assert!(meta["measurement_context"]["external_execution"].is_null());
    assert_eq!(meta["external_measurement_context_claim"]["eval_pos"], json!([99]));
}

#[test]
fn derivation_method_retains_parameters_and_nested_inputs() {
    let context = json!({"measurement_context":{"eval_pos":[0]}});
    let mut comp = calculation(context.clone(), context, "atlas.add", json!({}));
    let before = evaluate_with_values(&comp).unwrap();
    comp.nodes[0].params.insert("a".into(), json!(2));
    let after = evaluate_with_values(&comp).unwrap();
    assert_eq!(before.result.outputs[0].value, Some(json!(5.0)));
    assert_eq!(after.result.outputs[0].value, Some(json!(7.0)));
    let before_context = &before.result.outputs[0].meta["measurement_context"];
    let after_context = &after.result.outputs[0].meta["measurement_context"];
    assert_ne!(before_context["derivation_method"], after_context["derivation_method"]);
}

#[test]
fn same_number_does_not_corroborate_a_different_external_context() {
    let context = json!({"measurement_context":{"eval_pos":[0]}});
    let comp = calculation(context.clone(), context, "atlas.add", json!({}));
    let internal = evaluate_with_values(&comp).unwrap();
    let mut external = internal.result.clone();
    external.outputs[0].meta.get_mut("measurement_context").unwrap()["eval_pos"] = json!([1]);
    let merged = merge(&comp, &internal, &external, "test", &build(&comp, &internal), None).unwrap();
    assert_eq!(merged.outputs[0].value, Some(json!(5.0)));
    assert_eq!(merged.outputs[0].meta["source"], json!("internal"));
    assert_eq!(merged.outputs[0].meta["external_context_status"], json!("different"));
    assert_eq!(merged.outputs[0].meta["external_metadata"]["measurement_context"]["eval_pos"], json!([1]));
}

#[test]
fn sharded_backend_preserves_input_context_and_keeps_execution_unknown() {
    let context = json!({"measurement_context":{"eval_pos":[0],"samples":["a"]}});
    let comp = calculation(context.clone(), context, "backend.example", json!({}));
    let internal = evaluate_with_values(&comp).unwrap();
    let packet = build(&comp, &internal);
    let plan = atlas_compute::shard::shard(&packet).unwrap();
    let shard = &plan.shards[0];
    assert_eq!(shard.resolved_inputs["a"]["v"].meta["measurement_context"]["eval_pos"], json!([0]));
    let mut external = internal.result.clone();
    external.status = ComputeStatus::Ok;
    external.outputs[0].status = BackendStatus::Ok;
    external.outputs[0].value = Some(json!(5.0));
    external.outputs[0].reason = None;
    external.outputs[0]
        .derivation
        .as_mut()
        .expect("internal derivation")
        .value = Some(json!(5.0));
    external.outputs[0].meta.insert("measurement_context".into(), json!({"eval_pos":[99]}));
    let outcome = atlas_compute::shard::ShardOutcome { backend:"test".into(), shard_id:shard.id.clone(), result:external, elapsed_ms:None };
    let merged = atlas_compute::shard::merge_shards(&packet, &internal, &[outcome]).unwrap();
    let meta = &merged.outputs[0].meta;
    assert!(meta["measurement_context"]["external_execution"].is_null());
    assert_eq!(meta["external_measurement_context_claim"]["eval_pos"], json!([99]));
}
