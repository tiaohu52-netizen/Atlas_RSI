use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::{json, Value};

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "atlas-recursion-cli-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn write(&self, name: &str, value: &Value) {
        fs::write(self.0.join(name), serde_json::to_vec(value).unwrap()).unwrap();
    }

    fn atlas(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_atlas"))
            .current_dir(&self.0)
            .env_remove("ATLAS_COMPOSITIONS")
            .args(args)
            .output()
            .unwrap()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn request(schema: &str) -> Value {
    json!({
        "schema": schema, "id": "recursion-audit", "round": 1,
        "axes": [{"name": "axis", "declared": ["a"], "observed": []}],
        "targets": [],
        "budget": {"max_actions": 2, "max_new_specs": 1, "max_measurements": 1},
    })
}

fn success(output: Output) -> Value {
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn v2_rounds_reuse_a_verified_prior_report() {
    let scratch = Scratch::new();
    let mut next = request("atlas.recursion_request/2");
    next["layers"] = json!(["R0"]);
    scratch.write("first.json", &next);
    let mut first = success(scratch.atlas(&["recursion", "next", "first.json"]));
    assert_eq!(first["schema"], "atlas.recursion_report/2");
    assert_eq!(first["round"], 1);
    assert_eq!(first["decidability_gain"]["total"], 0);
    scratch.write("prior.json", &first);
    assert!(scratch.atlas(&["check", "prior.json"]).status.success());

    next["round"] = json!(2);
    next["prior_report"] = first["report_digest"].clone();
    next["axes"][0]["observed"] = json!(["a"]);
    next["population"] = json!([{
        "spec_id": "observed-a", "spec_digest": format!("sha256:{}", "a".repeat(64)),
        "axes": {"axis": "a"}, "status": "measured"
    }]);
    scratch.write("next.json", &next);
    let report = success(scratch.atlas(&["recursion", "next", "next.json", "--prior", "prior.json"]));
    assert_eq!(report["round"], 2);
    assert_eq!(report["decidability_gain"]["newly_observed_axis_values"], 1);
    scratch.write("second.json", &report);
    assert!(scratch.atlas(&["check", "second.json"]).status.success());

    scratch.write(
        "invoke.json",
        &json!({
            "operation": "recursion.next",
            "inputs": {
                "request": {"kind": "inline", "value": {"schema": next["schema"], "value": next}},
                "prior": {"kind": "inline", "value": {"schema": first["schema"], "value": first}}
            }
        }),
    );
    let invoked = success(scratch.atlas(&["component", "invoke", "invoke.json"]));
    assert_eq!(invoked["status"], "ready");
    assert_eq!(invoked["output"]["value"], report);

    let missing = scratch.atlas(&["recursion", "next", "next.json"]);
    assert!(!missing.status.success());
    assert!(String::from_utf8_lossy(&missing.stderr).contains("prior"));

    let mut wrong_link = next.clone();
    wrong_link["prior_report"] = json!(format!("sha256:{}", "f".repeat(64)));
    scratch.write("wrong-link.json", &wrong_link);
    let wrong = scratch.atlas(&["recursion", "next", "wrong-link.json", "--prior", "prior.json"]);
    assert!(!wrong.status.success());
    assert!(String::from_utf8_lossy(&wrong.stderr).contains("report_digest"));

    let mut foreign = next.clone();
    foreign["id"] = json!("another-chain");
    scratch.write("foreign.json", &foreign);
    let wrong = scratch.atlas(&["recursion", "next", "foreign.json", "--prior", "prior.json"]);
    assert!(!wrong.status.success());
    assert!(String::from_utf8_lossy(&wrong.stderr).contains("id"));

    let mut unsupported = next.clone();
    unsupported["population"] = json!([]);
    scratch.write("unsupported.json", &unsupported);
    let unsupported = scratch.atlas(&[
        "recursion", "next", "unsupported.json", "--prior", "prior.json",
    ]);
    assert!(!unsupported.status.success());
    assert!(String::from_utf8_lossy(&unsupported.stderr).contains("observed"));

    first["decidability_gain"]["total"] = json!(17);
    scratch.write("tampered.json", &first);
    let tampered = scratch.atlas(&["recursion", "next", "next.json", "--prior", "tampered.json"]);
    assert!(!tampered.status.success());
    assert!(String::from_utf8_lossy(&tampered.stderr).contains("prior"));
}

#[test]
fn v1_round_output_remains_available() {
    let scratch = Scratch::new();
    let mut input = request("atlas.recursion_request/1");
    input["axes"] = json!([]);
    scratch.write("first.json", &input);
    let output = success(scratch.atlas(&["recursion", "next", "first.json"]));
    assert_eq!(output["schema"], "atlas.recursion_report/1");
}

#[test]
fn r3_keeps_missing_closure_open() {
    let scratch = Scratch::new();
    let mut input = request("atlas.recursion_request/2");
    input["layers"] = json!(["R3"]);
    input["axes"] = json!([]);
    scratch.write("first.json", &input);
    let report = success(scratch.atlas(&["recursion", "next", "first.json"]));
    assert_eq!(report["convergence"]["converged"], false);
    assert_eq!(report["gaps"][0]["kind"], "closure_missing");
    assert_eq!(report["actions"][0]["kind"], "refresh_closure");
}

#[test]
fn r3_replaces_caller_surface_and_checks_report_against_live_catalog() {
    let scratch = Scratch::new();
    let closure_request = atlas_capability::CapabilityClosureRequest {
        schema: atlas_capability::SCHEMA_CLOSURE_REQUEST.into(),
        available: vec!["atlas.value.json/1".into()],
        operations: vec![],
        max_depth: 8,
        max_nodes: 1024,
    };
    let closure = atlas_capability::capability_closure(&closure_request);
    let mut input = request("atlas.recursion_request/2");
    input["layers"] = json!(["R3"]);
    input["measurement_targets"] = json!(["atlas.check_report/1"]);
    input["closure"] = serde_json::to_value(closure).unwrap();
    input["measurement_basis_request"] = json!({
        "schema": "atlas.measurement_basis_request/1",
        "candidates": ["atlas.value.json/1"],
        "targets": input["measurement_targets"],
        "operations": [],
        "exact_limit": 8
    });
    scratch.write("valid.json", &input);
    let mut report = success(scratch.atlas(&["recursion", "next", "valid.json"]));
    assert_eq!(report["request"]["catalog_attestation"]["operations"].as_array().unwrap().is_empty(), false);
    scratch.write("report.json", &report);
    assert!(scratch.atlas(&["check", "report.json"]).status.success());

    report["request"]["catalog_attestation"]["catalog_digest"] =
        json!(format!("sha256:{}", "0".repeat(64)));
    scratch.write("tampered-report.json", &report);
    assert!(!scratch.atlas(&["check", "tampered-report.json"]).status.success());
}
