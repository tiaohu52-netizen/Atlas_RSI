//! worker 桥面：JSON-only operation 的 request 端口、桥执行与固定请求优先。

use super::*;
use atlas_assembly::Catalog;

#[test]
fn worker_operation_adapter_exposes_request_port_for_json_only_operations() {
    use atlas_assembly::{SharedWorkerExecutor, WorkerCall, WorkerOperationSpec};
    use std::sync::Arc;

    let bridge: SharedWorkerExecutor = Arc::new(|call: &WorkerCall| {
        assert_eq!(call.op, "paper_gauntlet");
        assert_eq!(call.output_schema, "atlas.specimen_operator_report/1");
        let request = &call.inputs["request"].value;
        assert_eq!(request["action"], "run_triplet");
        assert_eq!(request["spec"]["samples"], 12);
        Ok(TypedValue {
            schema: call.output_schema.clone(),
            value: json!({"action": "run_triplet"}),
        })
    });
    let mut catalog = Catalog::new();
    catalog.register_worker_operations(
        vec![WorkerOperationSpec {
            id: "worker.paper_gauntlet".into(),
            worker_op: "paper_gauntlet".into(),
            fixed_request: BTreeMap::new(),
            inputs: Vec::new(),
            output_schema: "atlas.specimen_operator_report/1".into(),
            description: "paper reproduction triplet".into(),
            read_only: true,
            deterministic: true,
            missing: None,
        }],
        bridge,
    ).expect("register paper worker");

    let operation = catalog.operation("worker.paper_gauntlet").expect("registered operation");
    assert_eq!(operation.inputs.len(), 1);
    assert_eq!(operation.inputs[0].name, "request");
    let result = catalog.invoke(
        "worker.paper_gauntlet",
        &BTreeMap::from([("request".into(), TypedValue {
            schema: "application/json".into(),
            value: json!({"action": "run_triplet", "spec": {"samples": 12}}),
        })]),
    );
    assert_eq!(result.status, atlas_assembly::ResultStatus::Ready, "{:?}", result.issues);
}

#[test]
fn worker_operation_adapter_executes_via_shared_plan_bridge() {
    use atlas_assembly::{
        run_shared_plan_with_options_and_bridge, SharedWorkerExecutor, WorkerCall,
        WorkerOperationSpec,
    };
    use std::sync::Arc;

    let bridge: SharedWorkerExecutor = Arc::new(|call: &WorkerCall| {
        assert!(call.op == "ping" || call.op == "worker.ping", "unexpected op: {}", call.op);
        assert_eq!(call.output_schema, "atlas.continuous_equivalence_report/1");
        Ok(TypedValue {
            schema: call.output_schema.clone(),
            value: json!({"ok": true, "echo": call.inputs.get("value").map(|v| v.value.clone())}),
        })
    });

    let mut catalog = Catalog::new();
    catalog.register_worker_operations(
        vec![WorkerOperationSpec {
            id: "worker.ping".into(),
            worker_op: "ping".into(),
            fixed_request: BTreeMap::new(),
            inputs: vec![atlas_assembly::Port {
                name: "value".into(),
                schema: "atlas.value.scalar/1".into(),
                description: "input scalar".into(),
                required: false,
            }],
            output_schema: "atlas.continuous_equivalence_report/1".into(),
            description: "ping probe".into(),
            read_only: true,
            deterministic: true,
            missing: None,
        }],
        bridge.clone(),
    ).expect("register ping worker");

    let mut direct_inputs = BTreeMap::new();
    direct_inputs.insert("value".into(), scalar(7.0));
    let direct = catalog.invoke("worker.ping", &direct_inputs);
    assert_eq!(direct.status, atlas_assembly::ResultStatus::Ready, "{:?}", direct.issues);
    assert_eq!(direct.output.as_ref().unwrap().value["echo"], json!(7.0));

    let mut inputs = BTreeMap::new();
    inputs.insert("value".into(), "global:ping".into());
    let mut globals = BTreeMap::new();
    globals.insert("ping".into(), scalar(7.0));

    let plan = SharedPlan {
        schema: atlas_assembly::SCHEMA_SHARED_PLAN.into(),
        id: "worker-bridge-test".into(),
        globals,
        nodes: vec![SharedNode {
            id: "w0".into(),
            operation: "worker.ping".into(),
            kind: atlas_assembly::shared_plan::NODE_KIND_WORKER.into(),
            effect: "read".into(),
            inputs,
            semantic_key: "worker.ping:v1".into(),
            semantic: None,
            output_schema: "atlas.continuous_equivalence_report/1".into(),
        }],
        derivations: Vec::new(),
        roots: vec!["w0".into()],
    };

    let run = run_shared_plan_with_options_and_bridge(
        &catalog,
        None,
        &plan,
        &plan.roots,
        None,
        None,
        Some(bridge.as_ref()),
    )
    .expect("worker node should execute via bridge");
    assert!(run.complete, "{:?}", run.steps);
    let out = run.steps["w0"].output.as_ref().expect("w0 output");
    assert_eq!(out.value["ok"], json!(true));
    assert_eq!(out.value["echo"], json!(7.0));
}


#[test]
fn worker_operation_adapter_fixed_request_precedes_user_inputs() {
    use atlas_assembly::{SharedWorkerExecutor, WorkerCall, WorkerOperationSpec};
    use std::sync::Arc;

    let bridge: SharedWorkerExecutor = Arc::new(|call: &WorkerCall| {
        assert_eq!(call.op, "paper_gauntlet");
        assert_eq!(call.inputs["action"].value, json!("compose"));
        Ok(TypedValue {
            schema: call.output_schema.clone(),
            value: json!({"action": call.inputs["action"].value}),
        })
    });
    let mut catalog = Catalog::new();
    catalog
        .register_worker_operations(
            vec![WorkerOperationSpec {
                id: "worker.paper_gauntlet.compose".into(),
                worker_op: "paper_gauntlet".into(),
                fixed_request: BTreeMap::from([("action".into(), json!("compose"))]),
                inputs: vec![
                    atlas_assembly::Port {
                        name: "action".into(),
                        schema: "application/json".into(),
                        description: "optional caller override attempt".into(),
                        required: false,
                    },
                    atlas_assembly::Port {
                        name: "request".into(),
                        schema: "application/json".into(),
                        description: "request payload".into(),
                        required: false,
                    },
                ],
                output_schema: "atlas.specimen_operator_report/1".into(),
                description: "compose mode".into(),
                read_only: true,
                deterministic: true,
                missing: None,
            }],
            bridge,
        )
        .expect("register worker mode");

    let res = catalog.invoke(
        "worker.paper_gauntlet.compose",
        &BTreeMap::from([
            (
                "action".into(),
                TypedValue {
                    schema: "application/json".into(),
                    value: json!("registry"),
                },
            ),
            (
                "request".into(),
                TypedValue {
                    schema: "application/json".into(),
                    value: json!({"pipeline": "dpo_to_rmsnorm_stability"}),
                },
            ),
        ]),
    );
    assert_eq!(res.status, atlas_assembly::ResultStatus::Ready, "{:?}", res.issues);
    assert_eq!(res.output.unwrap().value["action"], json!("compose"));
}
