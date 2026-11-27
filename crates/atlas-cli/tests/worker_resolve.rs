mod common;

use common::{atlas, combined, temp_dir, write_json};
use serde_json::{json, Value};

fn geometry() -> Value {
    json!({
        "schema": "atlas.intervention_geometry/1",
        "model": "synth:dense",
        "layers": [{
            "index": 0,
            "path": "model.layers.0",
            "width": 32,
            "attention": {
                "module": "model.layers.0.self_attn",
                "o_proj": "model.layers.0.self_attn.o_proj",
                "n_heads": 4,
                "n_kv_heads": 2,
                "head_dim": 8,
                "output_width": 32,
                "input_width": 32
            }
        }],
        "modules": [{
            "id": "model.layers.0.mlp",
            "path": "model.layers.0.mlp",
            "role": "mlp-like",
            "width": 64
        }],
        "meta": {}
    })
}

#[test]
fn one_shot_worker_directs_live_requests_to_the_resident_service() {
    let result = atlas(&["worker", "--request", r#"{"op":"live","action":"status","session":"example"}"#]);
    assert!(!result.status.success());
    assert!(combined(&result).contains("atlas agent live"), "{}", combined(&result));
}

#[test]
fn worker_resolve_emits_execution_specs_and_check_passes() {
    let dir = temp_dir("worker-resolve");
    let geometry_path = dir.join("geometry.json");
    write_json(&geometry_path, &geometry());
    let plan_path = dir.join("plan.json");
    let geometry_arg = geometry_path.to_string_lossy().into_owned();
    let plan_arg = plan_path.to_string_lossy().into_owned();
    let output = atlas(&[
        "worker",
        "resolve",
        "--geometry",
        &geometry_arg,
        "--primitive",
        r#"{"primitive":"ablate","target":"heads.L0H1"}"#,
        "--out",
        &plan_arg,
    ]);
    assert!(output.status.success(), "{}", combined(&output));
    let plan: Value = serde_json::from_slice(&std::fs::read(&plan_path).unwrap()).unwrap();
    assert_eq!(plan["schema"], "atlas.intervention_plan/1");
    assert_eq!(plan["model"], "synth:dense");
    assert_eq!(
        plan["primitives"][0]["module"],
        "model.layers.0.self_attn.o_proj"
    );
    assert_eq!(plan["primitives"][0]["slice"]["dim"], json!([8, 16]));
    assert_eq!(plan["primitives"][0]["where"], "input");

    let check = atlas(&["check", &plan_arg, "--json"]);
    assert!(check.status.success(), "{}", combined(&check));
    let report: Value = serde_json::from_slice(&check.stdout).unwrap();
    assert_eq!(report["ok"], true);
    assert!(report["checks"]
        .as_array()
        .unwrap()
        .iter()
        .any(|item| item["name"] == "lint:space.intervention_plan_consistency"));
}

#[test]
fn worker_resolve_refuses_unknown_head_and_missing_geometry() {
    let dir = temp_dir("worker-resolve-bad");
    let geometry_path = dir.join("geometry.json");
    write_json(&geometry_path, &geometry());
    let geometry_arg = geometry_path.to_string_lossy().into_owned();
    let bad_head = atlas(&[
        "worker",
        "resolve",
        "--geometry",
        &geometry_arg,
        "--primitive",
        r#"{"primitive":"ablate","target":"heads.L0H9"}"#,
    ]);
    assert!(!bad_head.status.success());
    assert!(combined(&bad_head).contains("越界"), "{}", combined(&bad_head));

    let mount = atlas(&[
        "worker",
        "resolve",
        "--geometry",
        &geometry_arg,
        "--primitive",
        r#"{"primitive":"mount","adapter":"lora.s2000"}"#,
    ]);
    assert!(!mount.status.success());
    assert!(combined(&mount).contains("只有 ablate"), "{}", combined(&mount));

    let mut missing = geometry();
    missing["layers"][0]["attention"]["o_proj"] = Value::Null;
    let missing_path = dir.join("missing.json");
    write_json(&missing_path, &missing);
    let missing_arg = missing_path.to_string_lossy().into_owned();
    let missing_out = atlas(&[
        "worker",
        "resolve",
        "--geometry",
        &missing_arg,
        "--primitive",
        r#"{"primitive":"ablate","target":"heads.L0H0"}"#,
    ]);
    assert!(!missing_out.status.success());
    assert!(
        combined(&missing_out).contains("o_proj"),
        "{}",
        combined(&missing_out)
    );
}
