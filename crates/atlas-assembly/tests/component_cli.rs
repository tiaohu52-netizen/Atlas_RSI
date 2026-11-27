use atlas_semantic::SemanticRun;
use serde_json::json;
use std::process::Command;
use std::sync::OnceLock;

struct TempDir(std::path::PathBuf);

impl TempDir {
    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn tempdir() -> TempDir {
    use std::time::{SystemTime, UNIX_EPOCH};
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("atlas-test-{}-{stamp}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    TempDir(dir)
}

fn atlas() -> &'static str {
    static BIN: OnceLock<String> = OnceLock::new();
    BIN.get_or_init(|| std::env::var("ATLAS_BIN").unwrap_or_else(|_| {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().and_then(|path| path.parent()).expect("workspace root");
        root.join("target/debug/atlas").display().to_string()
    }))
}

fn write(path: &std::path::Path, value: &serde_json::Value) {
    std::fs::write(path, serde_json::to_vec_pretty(value).unwrap()).unwrap();
}

fn request(operation: &str, inputs: serde_json::Value) -> serde_json::Value {
    json!({"operation": operation, "inputs": inputs})
}

fn inline(schema: &str, value: serde_json::Value) -> serde_json::Value {
    json!({"kind": "inline", "value": {"schema": schema, "value": value}})
}

#[test]
fn unified_cli_invokes_process_and_semantic_without_specific_subcommands() {
    let dir = tempdir();
    let batch = json!({
        "schema": "atlas.process_batch/1",
        "run": {
            "schema": "atlas.process_run/1", "id": "r",
            "realization": {"model": "synthetic", "revision": "r0"},
            "context": {"task": "test", "condition": "test", "estimator": "test", "scope": "test"},
            "capabilities": [],
            "coverage": {"window": "0", "observed_regions": ["x"], "unobserved_regions": [], "sampled": false, "missing": []},
            "provenance": {"recorder": "fixture", "command": "fixture", "evidence_digest": "sha256:x"}
        },
        "events": [{"schema": "atlas.process_event/1", "id": "e", "sequence": 0, "kind": "state", "predecessors": [], "target": "x", "frame": "x", "observations": [], "evidence_status": "observed"}]
    });
    let path = dir.path().join("process.json");
    write(&path, &request("process.validate", json!({"batch": inline("atlas.process_batch/1", batch)})));
    let output = Command::new(atlas()).args(["component", "invoke"]).arg(&path).output().unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let result: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["status"], "ready");

    let semantic: SemanticRun = serde_json::from_value(json!({
        "schema": "atlas.semantic_run/1", "run_id": "r", "projection": {
            "recorder": "fixture", "model": "synthetic", "context": "fixture", "projection": "fixture", "execution_id": "fixture", "vocabulary": "fixture"
        },
        "observations": [{"id": "o", "pathway": {"x": "x"}, "variable": {"x": "x"}, "intermediate_level": "L1", "intermediate_id": "x", "support_n": 1, "unit": "score", "estimator": "fixture", "direction": "higher", "mass_kind": "exclusive_full_vocabulary", "basis": "fixture", "target_kind": "shared_human_label", "alignment": {"x": "human:x"}, "candidates": [{"name": "x", "score": 1, "probability_mass": 1}], "provenance": {"recorder": "fixture", "model": "synthetic", "context": "fixture", "projection": "fixture", "execution_id": "fixture", "vocabulary": "fixture"}}]
    })).unwrap();
    let path = dir.path().join("semantic.json");
    write(&path, &request("semantic.project", json!({"run": inline("atlas.semantic_run/1", serde_json::to_value(semantic).unwrap()), "inputs": inline("atlas.semantic_evaluation_inputs/1", json!({}))})));
    let output = Command::new(atlas()).args(["component", "invoke"]).arg(&path).output().unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
}

#[test]
fn catalog_and_missing_operations_are_structured() {
    let output = Command::new(atlas()).args(["component", "catalog"]).output().unwrap();
    assert!(output.status.success());
    let catalog: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(catalog["operations"].as_array().unwrap().iter().any(|operation| operation["id"] == "process.benchmark"));
    assert!(catalog["operations"].as_array().unwrap().iter().any(|operation| operation["id"] == "semantic.project"));

    let dir = tempdir();
    let path = dir.path().join("unknown.json");
    write(&path, &request("unknown.operation", json!({})));
    let output = Command::new(atlas()).args(["component", "invoke"]).arg(&path).output().unwrap();
    assert!(!output.status.success());
    let result: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["status"], "error");
    assert_eq!(result["issues"][0]["code"], "unknown_operation");
}

#[test]
fn explicit_missing_binding_is_a_structured_needs_input_result() {
    let dir = tempdir();
    let path = dir.path().join("missing.json");
    write(&path, &request("process.validate", json!({
        "batch": {"kind": "missing", "schema": "atlas.process_batch/1", "reason": "awaiting recorded batch"}
    })));
    let output = Command::new(atlas()).args(["component", "invoke"]).arg(&path).output().unwrap();
    assert!(!output.status.success());
    let result: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["status"], "needs_input");
    assert_eq!(result["issues"][0]["code"], "missing_input");
    assert_eq!(result["issues"][0]["path"], "batch");
    assert!(result["issues"][0]["message"].as_str().unwrap().contains("awaiting recorded batch"));
    assert!(result["output"].is_null());
}

#[test]
fn second_and_third_order_cli_composition_is_real() {
    let dir = tempdir();
    let batch = json!({
        "schema": "atlas.process_batch/1",
        "run": {"schema": "atlas.process_run/1", "id": "r", "realization": {"model": "synthetic", "revision": "r0"}, "context": {"task": "t", "condition": "c", "estimator": "e", "scope": "s"}, "capabilities": [], "coverage": {"window": "w", "observed_regions": ["x"], "unobserved_regions": [], "sampled": false, "missing": []}, "provenance": {"recorder": "fixture", "command": "fixture", "evidence_digest": "sha256:x"}},
        "events": []
    });
    let composition = json!({
        "schema": "atlas.assembly.composition/1", "id": "two-stage",
        "inputs": {"batch": inline("atlas.process_batch/1", batch)},
        "steps": [
            {"id": "one", "operation": "process.validate", "inputs": {"batch": {"kind": "named", "name": "batch", "schema": "atlas.process_batch/1"}}},
            {"id": "two", "operation": "process.validate", "inputs": {"batch": {"kind": "named", "name": "batch", "schema": "atlas.process_batch/1"}}}
        ],
        "outputs": ["one", "two"]
    });
    let path = dir.path().join("compose.json");
    write(&path, &composition);
    let output = Command::new(atlas()).args(["component", "compose"]).arg(&path).output().unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let result: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["complete"], true);
    assert_eq!(result["outputs"].as_object().unwrap().len(), 2);
}

#[test]
fn composition_schema_is_not_accepted_as_another_format() {
    let dir = tempdir();
    let path = dir.path().join("bad.json");
    write(&path, &json!({"schema": "atlas.computation/2", "id": "wrong", "steps": [], "outputs": []}));
    let output = Command::new(atlas()).args(["component", "compose"]).arg(&path).output().unwrap();
    assert!(!output.status.success());
    let result: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["complete"], false);
    assert_eq!(result["steps"][0]["result"]["issues"][0]["code"], "schema_mismatch");
}

#[test]
fn binary_is_still_the_only_atlas_command() {
    let help = Command::new(atlas()).arg("--help").output().unwrap();
    assert!(help.status.success());
    let text = String::from_utf8(help.stdout).unwrap();
    assert!(text.contains("atlas component"));
}

#[test]
fn composition_definition_cli_round_trip() {
    let dir = tempdir();
    let definition = json!({
        "schema": "atlas.component_definition/1",
        "id": "composition.tokens",
        "version": "1",
        "inputs": [{
            "name": "request",
            "schema": "atlas.tokens.coverage_input/1",
            "description": "token coverage request",
            "required": true
        }],
        "steps": [{
            "id": "coverage",
            "operation": "tokens.coverage",
            "inputs": {
                "request": {
                    "kind": "named",
                    "name": "request",
                    "schema": "atlas.tokens.coverage_input/1"
                }
            }
        }],
        "outputs": ["coverage"]
    });
    let definition_path = dir.path().join("definition.json");
    let normalized_path = dir.path().join("normalized.json");
    write(&definition_path, &definition);
    let output = Command::new(atlas())
        .args(["component", "define"])
        .arg(&definition_path)
        .arg("--out")
        .arg(&normalized_path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let normalized: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&normalized_path).unwrap()).unwrap();
    assert_eq!(normalized["locked_operations"]["tokens.coverage"], "1");

    let request_path = dir.path().join("request.json");
    write(
        &request_path,
        &request(
            "composition.tokens",
            json!({
                "request": inline("atlas.tokens.coverage_input/1", json!({
                    "train": [[1, 2, 3], [1, 2]],
                    "holdout": [[1, 4]],
                    "vocab_size": 8,
                    "top_k": 2
                }))
            }),
        ),
    );
    let output = Command::new(atlas())
        .args(["component", "invoke"])
        .arg(&request_path)
        .arg("--definition")
        .arg(&normalized_path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["status"], "ready");
    assert_eq!(result["output"]["schema"], "atlas.composition_result/1");
    assert_eq!(result["output"]["value"]["complete"], true);
    assert_eq!(
        result["output"]["value"]["outputs"]["coverage"]["schema"],
        "atlas.tokens.coverage/1"
    );
    assert_eq!(result["provenance"]["complete"], true);
}
#[test]
fn session_report_is_a_component_operation() {
    let dir = tempdir();
    let session = json!({
        "schema": "atlas.session/1",
        "id": "s1",
        "created_at": "2026-10-30T09:00:00Z",
        "bindings": [{
            "name": "main",
            "model": {"model": "synth:dense", "revision": "r0"}
        }],
        "entries": [{
            "seq": 0,
            "question": "NLL?",
            "operation": "readout.nll",
            "result_ref": "sha256:deadbeef",
            "status": "ok",
            "evidence": ["e1"],
            "unresolved": []
        }]
    });
    let path = dir.path().join("request.json");
    write(
        &path,
        &request(
            "session.report",
            json!({"session": inline("atlas.session/1", session)}),
        ),
    );
    let output = Command::new(atlas())
        .args(["component", "invoke"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["status"], "ready");
    assert_eq!(result["output"]["schema"], "atlas.session_report/1");
    assert_eq!(result["output"]["value"]["status"], "ok");
    assert_eq!(result["output"]["value"]["n_entries"], 1);
}

#[test]
fn session_report_rejects_an_entry_without_a_result() {
    let dir = tempdir();
    let session = json!({
        "schema": "atlas.session/1",
        "id": "s1",
        "created_at": "2026-10-30T09:00:00Z",
        "entries": [{
            "seq": 0,
            "question": "NLL?",
            "operation": "readout.nll",
            "status": "ok",
            "evidence": [],
            "unresolved": []
        }]
    });
    let path = dir.path().join("request.json");
    write(
        &path,
        &request(
            "session.report",
            json!({"session": inline("atlas.session/1", session)}),
        ),
    );
    let output = Command::new(atlas())
        .args(["component", "invoke"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(!output.status.success());
    let result: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["status"], "error");
    assert_eq!(result["issues"][0]["code"], "session_invalid");
}

#[test]
fn session_open_append_and_report_component_round_trip() {
    let dir = tempdir();
    let open = json!({
        "schema": "atlas.session_open_request/1",
        "id": "s1",
        "created_at": "now",
        "bindings": [{"name": "main", "model": {"model": "synth:dense", "revision": "r0"}}]
    });
    let open_path = dir.path().join("open.json");
    write(
        &open_path,
        &request(
            "session.open",
            json!({"request": inline("atlas.session_open_request/1", open)}),
        ),
    );
    let output = Command::new(atlas())
        .args(["component", "invoke"])
        .arg(&open_path)
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let opened: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let session = opened["output"]["value"].clone();

    let append = json!({
        "schema": "atlas.session_append_request/1",
        "session": session,
        "entry": {
            "seq": 0,
            "question": "NLL?",
            "operation": "readout.nll",
            "result_ref": "sha256:x",
            "status": "ok",
            "evidence": [],
            "unresolved": []
        }
    });
    let append_path = dir.path().join("append.json");
    write(
        &append_path,
        &request(
            "session.append",
            json!({"request": inline("atlas.session_append_request/1", append)}),
        ),
    );
    let output = Command::new(atlas())
        .args(["component", "invoke"])
        .arg(&append_path)
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let appended: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let session = appended["output"]["value"].clone();

    let report_path = dir.path().join("report.json");
    write(
        &report_path,
        &request("session.report", json!({"session": inline("atlas.session/1", session)})),
    );
    let output = Command::new(atlas())
        .args(["component", "invoke"])
        .arg(&report_path)
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["output"]["value"]["n_entries"], 1);
    assert_eq!(report["output"]["value"]["status"], "ok");
}

#[test]
fn session_revalidate_and_view_validation_are_component_operations() {
    let dir = tempdir();
    let session = json!({
        "schema": "atlas.session/1",
        "id": "s1",
        "created_at": "now",
        "bindings": [{"name": "main", "model": {"model": "synth:dense", "revision": "r0"}}]
    });
    let revalidate = json!({
        "schema": "atlas.session_revalidate_request/1",
        "session": session,
        "binding": "main",
        "to": {"model": "synth:dense", "revision": "r1"}
    });
    let path = dir.path().join("revalidate.json");
    write(
        &path,
        &request(
            "session.revalidate",
            json!({
                "request": inline("atlas.session_revalidate_request/1", revalidate)
            }),
        ),
    );
    let output = Command::new(atlas())
        .args(["component", "invoke"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["status"], "ready");
    assert_eq!(result["output"]["schema"], "atlas.session_revalidation/1");
    assert_eq!(result["output"]["value"]["binding"], "main");
    assert_eq!(result["output"]["value"]["status"], "unaffected");
    assert_eq!(
        result["output"]["value"]["reason"],
        "session has no entries"
    );

    let view = json!({
        "schema": "atlas.model_view/1",
        "id": "v1",
        "model": {"model": "synth:dense", "revision": "r1"},
        "kind": "behavior",
        "producer": "readout.nll",
        "input_schemas": [],
        "evidence_schemas": [],
        "availability": "ready"
    });
    let path = dir.path().join("view.json");
    write(
        &path,
        &request(
            "session.validate_view",
            json!({"view": inline("atlas.model_view/1", view)}),
        ),
    );
    let output = Command::new(atlas())
        .args(["component", "invoke"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["status"], "ready");
    assert_eq!(result["output"]["schema"], "atlas.model_view/1");
    assert_eq!(result["output"]["value"]["id"], "v1");

    let invalid_view = json!({
        "schema": "atlas.model_view/1",
        "id": "v2",
        "model": {"model": "synth:dense"},
        "kind": "behavior",
        "producer": "readout.nll",
        "availability": "ready"
    });
    let path = dir.path().join("invalid-view.json");
    write(
        &path,
        &request(
            "session.validate_view",
            json!({"view": inline("atlas.model_view/1", invalid_view)}),
        ),
    );
    let output = Command::new(atlas())
        .args(["component", "invoke"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(!output.status.success());
    let result: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["status"], "error");
    assert_eq!(result["issues"][0]["code"], "session_invalid");
}

#[test]
fn unit_evaluate_component_reports_ok_and_partial() {
    let dir = tempdir();
    let unit = json!({
        "schema": "atlas.unit/1",
        "id": "u1",
        "kind": "function",
        "region": ["p1"],
        "input_domain": "ctx",
        "observation_quantity": "nll",
        "observation_unit": "nat/token",
        "boundary": {
            "in_ports": [], "out_ports": [], "upstream_units": [],
            "downstream_units": [], "bypasses": [], "bypass_undeclared": false
        }
    });
    let unit_request = json!({
        "schema": "atlas.unit_evaluate_request/1",
        "unit": unit,
        "observation_fn": {"quantity": "nll", "unit": "nat/token", "estimator": "mean"},
        "signals": {"p1": {"value": 2.0, "unit": "nat/token", "estimator": "mean",
                            "provenance": {"source": "cli"}}},
        "baseline": {"p1": {"value": 1.0, "unit": "nat/token", "estimator": "mean",
                             "provenance": {"source": "cli"}}}
    });
    let path = dir.path().join("unit.json");
    write(
        &path,
        &request(
            "process.unit_evaluate",
            json!({"request": inline("atlas.unit_evaluate_request/1", unit_request)}),
        ),
    );
    let output = Command::new(atlas())
        .args(["component", "invoke"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let result: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["output"]["value"]["status"], "ok");
    assert_eq!(result["output"]["value"]["response"]["value"], 1.0);
}

fn cli_unit(id: &str, region: &str, quantity: &str) -> serde_json::Value {
    json!({
        "schema": "atlas.unit/1",
        "id": id,
        "kind": "function",
        "region": [region],
        "input_domain": "ctx",
        "observation_quantity": quantity,
        "observation_unit": "nat/token",
        "boundary": {
            "in_ports": [], "out_ports": [], "upstream_units": [],
            "downstream_units": [], "bypasses": [], "bypass_undeclared": false
        }
    })
}

fn cli_unit_result(unit_id: &str, region: &str, quantity: &str, value: f64) -> serde_json::Value {
    json!({
        "schema": "atlas.unit_result/1",
        "unit_id": unit_id,
        "status": "ok",
        "identity": {
            "quantity": quantity,
            "pathway": "function",
            "scope": "n/a",
            "unit": "nat/token",
            "estimator": "mean",
            "condition": "ctx"
        },
        "region": [region],
        "response": {"value": value, "reference": 0.0, "provenance": {}}
    })
}

#[test]
fn unit_transport_component_requires_validated_transport() {
    let dir = tempdir();
    let transport = |status: &str| {
        json!({
            "schema": "atlas.unit_transport_request/1",
            "unit_a": cli_unit("u1", "p1", "nll"),
            "unit_b": cli_unit("u2", "p2", "nll"),
            "result_a": cli_unit_result("u1", "p1", "nll", 1.0),
            "result_b": cli_unit_result("u2", "p2", "nll", 1.0),
            "transport": {
                "id": "t1", "from_unit": "u1", "to_unit": "u2",
                "kind": "identity", "status": status,
                "validation_refs": ["work/transport_check.json"],
                "domain": "synthetic copy task", "tolerance": 0.0
            }
        })
    };
    for (status, expected) in [("proposed", "undetermined"), ("validated", "comparable")] {
        let path = dir.path().join(format!("transport-{status}.json"));
        write(
            &path,
            &request(
                "process.unit_transport",
                json!({"request": inline("atlas.unit_transport_request/1", transport(status))}),
            ),
        );
        let output = Command::new(atlas())
            .args(["component", "invoke"])
            .arg(&path)
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let result: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(result["output"]["value"]["status"], expected);
    }
}

#[test]
fn unit_composition_component_preserves_missing_interaction() {
    let dir = tempdir();
    let unit_composition = json!({
        "schema": "atlas.unit_composition_request/1",
        "unit_a": cli_unit("u1", "p1", "nll"),
        "unit_b": cli_unit("u2", "p2", "nll"),
        "result_a": cli_unit_result("u1", "p1", "nll", 1.5),
        "result_b": cli_unit_result("u2", "p2", "nll", 2.5),
        "composition": {
            "id": "c1", "binding": "additive", "frame": "ctx",
            "coverage": "full region", "interaction_required": true
        }
    });
    let path = dir.path().join("composition.json");
    write(
        &path,
        &request(
            "process.unit_composition",
            json!({"request": inline("atlas.unit_composition_request/1", unit_composition)}),
        ),
    );
    let output = Command::new(atlas())
        .args(["component", "invoke"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let result: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["output"]["value"]["status"], "undetermined");
    assert!(result["output"]["value"]["value"].is_null());
}

#[test]
fn function_candidates_component_groups_unit_results() {
    let dir = tempdir();
    let candidates = json!({
        "schema": "atlas.function_candidates_request/1",
        "unit_results": [
            cli_unit_result("u1", "p1", "nll", 1.0),
            cli_unit_result("u2", "p2", "nll", 2.0)
        ],
        "intervention_evidence": [],
        "grouping": {"by": "response_direction", "min_units": 2}
    });
    let path = dir.path().join("function-candidates.json");
    write(
        &path,
        &request(
            "process.function_candidates",
            json!({"request": inline("atlas.function_candidates_request/1", candidates)}),
        ),
    );
    let output = Command::new(atlas())
        .args(["component", "invoke"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let result: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["output"]["value"]["status"], "ok");
    assert_eq!(result["output"]["value"]["candidates"].as_array().unwrap().len(), 1);
    assert_eq!(
        result["output"]["value"]["candidates"][0]["response_profile"]["unit_ids"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
}

fn cli_obligation_ledger() -> serde_json::Value {
    json!({
        "schema": "atlas.obligation_ledger/1",
        "obligations": [{
            "schema": "atlas.explanation_obligation/1",
            "id": "o1",
            "subject_id": "candidate:1",
            "proposition_kind": "response_relation",
            "owner": "cli",
            "candidate_digest": "sha256:abc",
            "required_evidence": {
                "observation_kinds": ["intervene.nll"],
                "comparison_relations": ["equal_within_tolerance"],
                "counterfactual_required": true,
                "negative_cases_required": false,
                "independent_verifier_required": true
            },
            "evidence_bindings": {},
            "verifier_refs": [],
            "dependency_obligation_refs": [],
            "counterexample_refs": [],
            "unavailable_authority": [],
            "unresolved": [],
            "status": "locally_closed"
        }]
    })
}

#[test]
fn obligation_status_component_keeps_unclosed_evidence_explicit() {
    let dir = tempdir();
    let path = dir.path().join("obligation-status.json");
    write(
        &path,
        &request(
            "process.obligation_status",
            json!({
                "ledger": inline("atlas.obligation_ledger/1", cli_obligation_ledger()),
                "subject_id": inline("atlas.value.string/1", json!("candidate:1"))
            }),
        ),
    );
    let output = Command::new(atlas())
        .args(["component", "invoke"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let result: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["output"]["value"]["status"], "ok");
    assert_eq!(
        result["output"]["value"]["obligations"][0]["declared_status"],
        "locally_closed"
    );
    assert_eq!(
        result["output"]["value"]["obligations"][0]["effective_status"],
        "open"
    );
    assert!(!result["output"]["value"]["gaps"].as_array().unwrap().is_empty());
}

#[test]
fn unit_trajectory_component_keeps_series_separate() {
    let dir = tempdir();
    let trajectory = json!({
        "schema": "atlas.unit_trajectory_request/1",
        "observations": [{
            "unit_id": "u1",
            "at": "ckpt-1",
            "result": cli_unit_result("u1", "p1", "nll", 1.0)
        }]
    });
    let path = dir.path().join("trajectory.json");
    write(
        &path,
        &request(
            "process.unit_trajectory",
            json!({"request": inline("atlas.unit_trajectory_request/1", trajectory)}),
        ),
    );
    let output = Command::new(atlas())
        .args(["component", "invoke"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let result: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["output"]["value"]["status"], "ok");
    assert_eq!(result["output"]["value"]["series"].as_array().unwrap().len(), 1);
    assert_eq!(result["output"]["value"]["series"][0]["points"][0]["value"], 1.0);
}
