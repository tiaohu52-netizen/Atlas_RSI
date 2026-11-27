use super::*;
use serde_json::json;

#[test]
fn component_index_round_trips_open_extensions() {
    let mut index = ComponentIndex::from_components("snapshot-1", Vec::<Component>::new());
    index.extensions.insert("vendor.example".into(), json!({"mode": "native"}));
    let value = serde_json::to_value(&index).expect("serialize");
    let restored: ComponentIndex = serde_json::from_value(value).expect("deserialize");
    assert_eq!(restored, index);
}

#[test]
fn component_index_schema_contains_shared_records_and_extensions() {
    let schema = schema::schema_of("component_index").expect("schema");
    let text = schema.to_string();
    assert!(text.contains("ComponentRecord"));
    assert!(text.contains("OperationRecord"));
    assert!(text.contains("extensions"));
    assert_eq!(schema["title"], "ComponentIndex");
}

#[test]
fn component_index_aggregates_in_stable_order() {
    let component = Component {
        id: "zeta".into(), version: "1".into(), operations: vec![], non_authorities: vec![]
    };
    let index = ComponentIndex::from_components("id", vec![component]);
    assert_eq!(index.schema, SCHEMA_COMPONENT_INDEX);
    assert_eq!(index.components[0].id, "zeta");
}

#[test]
fn compute_artifacts_convert_without_dropping_audit_fields() {
    let output: atlas_compute::OutputResult = serde_json::from_value(json!({
        "id": "out", "quantity": "loss", "pathway": "eval", "scope": "not_applicable",
        "unit": "count", "estimator": "exact", "level": "l2", "status": "ok",
        "value": 3.0, "kind": "point", "derivation": {
            "value": 3.0, "method": "add", "inputs": [],
            "provenance": {"computation":"c1", "node":"n1", "port":"y", "evaluator":"atlas.internal"},
            "claim_boundary": {"level":"l2", "statement":"exact", "assumptions":[], "exclusions":[]}
        }, "meta": {"identity_tag":"stable"}
    })).expect("fixture output");
    let envelope = output.to_component_envelope();
    let value = envelope.message.outputs.get("out").expect("output port");
    assert_eq!(value.state, ValueState::Ready);
    assert_eq!(value.derivation.as_ref().expect("derivation").provenance.computation, "c1");
    assert_eq!(envelope.message.extensions["compute"]["meta"]["identity_tag"], "stable");

    let result: atlas_compute::ComputationResult = serde_json::from_value(json!({
        "schema":"atlas.computation_result/2", "computation":"c1", "status":"ok",
        "outputs":[serde_json::to_value(&output).expect("output json")],
        "provenance":{"evaluator":"atlas.internal","receipt":{"backend":"exec/1","request_digest":"r","computation":"c1","inputs_digest":"i","outputs_digest":"o","attempt":"a","independent":true}}, "meta":{}
    })).expect("fixture result");
    let result_envelope = result.to_component_envelope();
    assert_eq!(result_envelope.message.outputs["out"].receipt.as_ref().expect("receipt").attempt, "a");
    assert_eq!(result_envelope.message.extensions["status"], "ok");
    assert_eq!(result_envelope.message.extensions["provenance"]["evaluator"], "atlas.internal");
}

#[test]
fn compute_envelope_legacy_json_is_recoverable() {
    let dispatch: atlas_compute::ComputationDispatch = serde_json::from_value(json!({
        "schema":"atlas.computation_dispatch/2", "computation": {"schema":"atlas.computation/2", "id":"c1", "nodes":[], "outputs":[], "provenance":{}, "meta":{}},
        "resolved":{}, "needs_backend":[], "shards":[], "proposals":[], "provenance":{"dispatcher":"atlas.compute"}, "meta":{}
    })).expect("fixture dispatch");
    let envelope = dispatch.to_component_envelope();
    assert_eq!(envelope.message.extensions["artifact_schema"], "atlas.computation_dispatch/2");
    let restored: atlas_compute::ComputationDispatch = serde_json::from_value(envelope.message.extensions["compute"].clone()).expect("legacy payload");
    assert_eq!(restored, dispatch);
}

#[test]
fn unified_protocol_round_trips_reused_provenance_types() {
    let value = ValueEnvelope {
        schema: SCHEMA_VALUE_ENVELOPE.into(), state: ValueState::Ready,
        value: Some(TypedValue { schema: SCHEMA_VALUE_STRING.into(), value: json!("ok") }),
        derivation: None, receipt: None, reason: None,
    };
    let message = ChannelMessage {
        schema: SCHEMA_CHANNEL_MESSAGE.into(), channel: "component.invoke".into(),
        id: "m1".into(), operation: "demo.read".into(), inputs: BTreeMap::new(),
        outputs: [("result".into(), value)].into_iter().collect(), extensions: BTreeMap::new(),
    };
    let envelope = ComponentEnvelope {
        schema: SCHEMA_COMPONENT_ENVELOPE.into(), component: "demo".into(), version: "1".into(),
        message, capabilities: Vec::new(), evidence: Vec::new(), error: None, extensions: BTreeMap::new(),
    };
    let restored: ComponentEnvelope = serde_json::from_value(serde_json::to_value(&envelope).expect("serialize")).expect("deserialize");
    assert_eq!(restored, envelope);
}

#[test]
fn unified_protocol_schemas_are_generated_and_registered() {
    for kind in ["component_envelope", "channel_message", "value_envelope", "capability_claim", "evidence_receipt", "component_error", "channel_contract"] {
        let schema = schema::schema_of(kind).expect("schema");
        assert!(schema.to_string().contains("properties"), "{kind} schema is empty");
    }
    assert_eq!(schema::SCHEMA_KINDS.len(), schema::SCHEMA_IDS.len());
}
