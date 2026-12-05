mod common;

use std::io::Write;
use std::process::{Command, Stdio};

use common::{atlas, combined, temp_dir, workspace_root, write_json};
use serde_json::{json, Value};

fn specimen_invocation() -> Value {
    let base = json!({
        "format": "atlas-multilinear-specimen-v1",
        "axes": ["x", "y"],
        "terms": [
            {"axes": [], "coefficient": [2]},
            {"axes": ["x"], "coefficient": [1]},
            {"axes": ["y"], "coefficient": [3]},
            {"axes": ["x", "y"], "coefficient": [5]}
        ],
        "readout": {"leaves": []},
        "reference": {"active": []}
    });
    json!({
        "operation": "worker.specimen_operator",
        "inputs": {
            "request": {
                "kind": "inline",
                "value": {
                    "schema": "atlas.value.json/1",
                    "value": {
                        "source": base,
                        "surrogate": base,
                        "domain": [[], ["x"]],
                        "operators": {"id": [{"probe": {"mask": [], "output": 0}}]},
                        "steps": ["id"]
                    }
                }
            }
        }
    })
}

#[test]
fn component_invoke_routes_worker_operation_over_resident_bridge() {
    let dir = temp_dir("worker-bridge-invoke");
    let req_path = dir.join("invoke.json");
    write_json(&req_path, &specimen_invocation());
    let out = atlas(&[
        "component",
        "invoke",
        req_path.to_str().unwrap(),
    ]);
    assert!(out.status.success(), "{}", combined(&out));
    let payload: Value = serde_json::from_slice(&out.stdout).expect("component invoke output JSON");
    assert_eq!(payload["status"], "ready", "{payload}");
    assert_eq!(payload["output"]["schema"], "atlas.specimen_operator_report/1", "{payload}");
    assert_eq!(payload["output"]["value"]["status"], "transportable", "{payload}");
}

#[test]
fn component_invoke_stream_reuses_worker_session() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_atlas"))
        .current_dir(workspace_root())
        .args(["component", "invoke", "--stream"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn atlas component invoke --stream");
    {
        let stdin = child.stdin.as_mut().expect("stdin");
        let req = serde_json::to_string(&specimen_invocation()).unwrap();
        writeln!(stdin, "{req}").unwrap();
        writeln!(stdin, "{req}").unwrap();
    }
    let output = child.wait_with_output().expect("wait component invoke stream");
    assert!(output.status.success(), "{}", combined(&output));
    let stdout = String::from_utf8_lossy(&output.stdout);
    let lines: Vec<Value> = stdout
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).expect("stream JSON line"))
        .collect();
    assert_eq!(lines.len(), 2, "expected two responses: {stdout}");
    for line in &lines {
        assert_eq!(line["status"], "ready", "{line}");
        assert_eq!(line["output"]["schema"], "atlas.specimen_operator_report/1", "{line}");
    }
}

#[test]
fn check_validates_and_rejects_continuous_equivalence_reports() {
    let dir = temp_dir("worker-bridge-check");
    let valid_path = dir.join("valid_cont.json");
    let valid_digest = format!("sha256:{}", "b".repeat(64));
    write_json(
        &valid_path,
        &json!({
            "schema": "atlas.continuous_equivalence_report/1",
            "action": "evaluate_box",
            "precision": "P1",
            "status": "certified",
            "sensitivities": {
                "k0": {"lower": -0.5, "upper": 0.5}
            },
            "artifact_ref": {
                "schema": "atlas.continuous_equivalence_report/1",
                "kind": "continuous_equivalence_report",
                "level": "L2",
                "precision": "P1",
                "digest": valid_digest,
                "id": "continuous_equivalence:cli-test"
            }
        }),
    );
    let ok = atlas(&["check", valid_path.to_str().unwrap(), "--json"]);
    assert!(ok.status.success(), "{}", combined(&ok));
    let ok_json: Value = serde_json::from_slice(&ok.stdout).unwrap();
    assert_eq!(ok_json["ok"], true, "{ok_json}");

    let invalid_path = dir.join("invalid_cont.json");
    write_json(
        &invalid_path,
        &json!({
            "schema": "atlas.continuous_equivalence_report/1",
            "action": "regional_attribution",
            "precision": "P3",
            "status": "certified",
            "sensitivities": {
                "k0": {"lower": 1.0, "upper": -1.0}
            },
            "cross_region": {}
        }),
    );
    let bad = atlas(&["check", invalid_path.to_str().unwrap(), "--json"]);
    assert!(!bad.status.success(), "P3 certified must be rejected: {}", combined(&bad));
    let bad_json: Value = serde_json::from_slice(&bad.stdout).unwrap();
    assert_eq!(bad_json["ok"], false, "{bad_json}");
}

#[test]
fn rsi_loop_auto_lab_follow_up_and_method_promotion_end_to_end() {
    let dir = temp_dir("rsi-auto-loop");
    let events_path = dir.join("events.ndjson");
    let promote_path = dir.join("promoted_methods.json");
    let out = atlas(&[
        "rsi",
        "loop",
        "--seed",
        "7",
        "--rounds",
        "1",
        "--difficulty",
        "3",
        "--auto-lab",
        "--follow-up-rounds",
        "1",
        "--promote-methods",
        promote_path.to_str().unwrap(),
        "--events-out",
        events_path.to_str().unwrap(),
    ]);
    assert!(out.status.success(), "{}", combined(&out));
    let report: Value = serde_json::from_slice(&out.stdout).expect("rsi loop JSON report");
    assert_eq!(report["schema"], "atlas.rsi_closed_loop/1");
    assert_eq!(report["authority"], "proposal");
    let artifacts = report["lab_artifacts"].as_array().expect("lab_artifacts");
    assert!(!artifacts.is_empty(), "expected dispatched lab_artifacts: {report}");

    let events_text = std::fs::read_to_string(&events_path).expect("events ndjson");
    assert!(events_text.contains("lab_dispatch_requested"), "{events_text}");
    assert!(events_text.contains("lab_artifacts_observed"), "{events_text}");
    assert!(events_text.contains("atlas.rsi_trigger_proposal/1"), "{events_text}");

    let manifest: Value = serde_json::from_slice(&std::fs::read(&promote_path).expect("manifest file"))
        .expect("manifest json");
    assert_eq!(manifest["schema"], "atlas.math_method_manifest/1");
    assert!(
        !manifest["methods"].as_array().unwrap().is_empty(),
        "expected discovered methods in manifest: {manifest}"
    );
}

#[test]
fn component_invoke_stream_auto_promotes_discovered_formula_live() {
    let disc_req = json!({
        "operation": "rsi.discovery",
        "inputs": {
            "request": {
                "kind": "inline",
                "value": {
                    "schema": "atlas.rsi_discovery_request/1",
                    "value": {
                        "seed": 7,
                        "difficulty": 3,
                        "split": {"train": 6, "dev": 6, "sealed": 6}
                    }
                }
            }
        }
    });
    let mut child = Command::new(env!("CARGO_BIN_EXE_atlas"))
        .current_dir(workspace_root())
        .args(["component", "invoke", "--stream", "--auto-promote"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn atlas component invoke --stream --auto-promote");

    let mut stdin = child.stdin.take().expect("stdin");
    let stdout = child.stdout.take().expect("stdout");
    let mut reader = std::io::BufReader::new(stdout);
    use std::io::BufRead;

    writeln!(stdin, "{}", serde_json::to_string(&disc_req).unwrap()).unwrap();
    stdin.flush().unwrap();

    let mut line1 = String::new();
    reader.read_line(&mut line1).expect("read discovery result");
    let disc_res: Value = serde_json::from_str(&line1).expect("discovery result json");
    assert_eq!(disc_res["status"], "ready", "{disc_res}");
    let first_name = disc_res["output"]["value"]["discovered"][0]["name"]
        .as_str()
        .expect("discovered formula name")
        .to_string();

    let call_promoted = json!({
        "operation": format!("math.discovered.{first_name}"),
        "inputs": {
            "tensor": {
                "kind": "inline",
                "value": {
                    "schema": "atlas.value.json/1",
                    "value": {
                        "schema": "atlas.value.json/1",
                        "subject": "stream-live-check",
                        "matrix": [[5.0, 0.0], [0.0, 2.0]]
                    }
                }
            }
        }
    });
    writeln!(stdin, "{}", serde_json::to_string(&call_promoted).unwrap()).unwrap();
    stdin.flush().unwrap();
    drop(stdin);

    let mut line2 = String::new();
    reader.read_line(&mut line2).expect("read promoted math result");
    let status = child.wait().expect("wait stream");
    assert!(status.success());
    let math_res: Value = serde_json::from_str(&line2).expect("promoted math json");
    assert_eq!(math_res["status"], "ready", "{math_res}");
    assert!(math_res["output"]["value"]["value"].is_number(), "{math_res}");
}

#[test]
fn component_invoke_routes_paper_gauntlet_call_and_compose() {
    let dir = temp_dir("worker-bridge-paper");
    let call_req_path = dir.join("paper_call.json");
    let compose_req_path = dir.join("paper_compose.json");

    write_json(
        &call_req_path,
        &json!({
            "operation": "worker.paper_gauntlet",
            "inputs": {
                "request": {
                    "kind": "inline",
                    "value": {
                        "schema": "atlas.value.json/1",
                        "value": {
                            "action": "call",
                            "method": "perceptron",
                            "params": {
                                "X": [[0, 0], [0, 1], [1, 0], [1, 1]],
                                "y": [0, 1, 1, 0],
                                "degree": 2,
                                "max_epochs": 40
                            }
                        }
                    }
                }
            }
        }),
    );
    let out1 = atlas(&["component", "invoke", call_req_path.to_str().unwrap()]);
    assert!(out1.status.success(), "{}", combined(&out1));
    let payload1: Value = serde_json::from_slice(&out1.stdout).expect("paper call output JSON");
    assert_eq!(payload1["status"], "ready", "{payload1}");
    assert_eq!(payload1["output"]["schema"], "atlas.specimen_operator_report/1", "{payload1}");
    assert_eq!(payload1["output"]["value"]["reading"]["status"], "ready", "{payload1}");
    assert_eq!(payload1["output"]["value"]["reading"]["accuracy"], 1.0, "{payload1}");

    write_json(
        &compose_req_path,
        &json!({
            "operation": "worker.paper_gauntlet",
            "inputs": {
                "request": {
                    "kind": "inline",
                    "value": {
                        "schema": "atlas.value.json/1",
                        "value": {
                            "action": "compose",
                            "pipeline": "rome_edit_to_int8_audit"
                        }
                    }
                }
            }
        }),
    );
    let out2 = atlas(&["component", "invoke", compose_req_path.to_str().unwrap()]);
    assert!(out2.status.success(), "{}", combined(&out2));
    let payload2: Value = serde_json::from_slice(&out2.stdout).expect("paper compose output JSON");
    assert_eq!(payload2["status"], "ready", "{payload2}");
    assert_eq!(payload2["output"]["value"]["composed"]["status"], "ready", "{payload2}");
}

#[test]
fn paper_gauntlet_run_all_and_native_parity_pass_atlas_check() {
    let dir = temp_dir("worker-bridge-paper-parity");
    let run_all_path = dir.join("run_all.json");
    let report_path = dir.join("run_all_report.json");
    let parity_path = dir.join("native_parity.json");

    write_json(
        &run_all_path,
        &json!({
            "operation": "worker.paper_gauntlet",
            "inputs": {
                "request": {
                    "kind": "inline",
                    "value": {
                        "schema": "atlas.value.json/1",
                        "value": {"action": "run_all"}
                    }
                }
            }
        }),
    );
    let out_all = atlas(&["component", "invoke", run_all_path.to_str().unwrap()]);
    assert!(out_all.status.success(), "{}", combined(&out_all));
    let payload_all: Value = serde_json::from_slice(&out_all.stdout).expect("run_all JSON");
    assert_eq!(payload_all["status"], "ready", "{payload_all}");
    let report_val = &payload_all["output"]["value"];
    assert_eq!(report_val["suite"]["total_claims"], 25, "{payload_all}");
    assert_eq!(report_val["suite"]["qualified_claims"], 25, "{payload_all}");
    assert_eq!(report_val["suite"]["false_positives_total"], 0, "{payload_all}");

    write_json(&report_path, report_val);
    let check_out = atlas(&["check", report_path.to_str().unwrap(), "--json"]);
    assert!(check_out.status.success(), "{}", combined(&check_out));
    let check_json: Value = serde_json::from_slice(&check_out.stdout).expect("check JSON");
    assert_eq!(check_json["ok"], true, "{check_json}");

    write_json(
        &parity_path,
        &json!({
            "operation": "worker.paper_gauntlet",
            "inputs": {
                "request": {
                    "kind": "inline",
                    "value": {
                        "schema": "atlas.value.json/1",
                        "value": {"action": "native_parity"}
                    }
                }
            }
        }),
    );
    let out_parity = Command::new(env!("CARGO_BIN_EXE_atlas"))
        .current_dir(workspace_root())
        .env("ATLAS_BIN", env!("CARGO_BIN_EXE_atlas"))
        .args(["component", "invoke", parity_path.to_str().unwrap()])
        .output()
        .expect("run native_parity invoke");
    assert!(out_parity.status.success(), "{}", combined(&out_parity));
    let parity_json: Value = serde_json::from_slice(&out_parity.stdout).expect("parity JSON");
    assert_eq!(parity_json["status"], "ready", "{parity_json}");
    let max_diff = parity_json["output"]["value"]["max_abs_diff"]
        .as_f64()
        .expect("max_abs_diff number");
    assert!(max_diff < 1e-10, "native formula parity diff too large: {max_diff}");
}

#[test]
fn rsi_loop_auto_lab_dispatches_paper_gauntlet_end_to_end() {
    let out = atlas(&[
        "rsi",
        "loop",
        "--seed",
        "7",
        "--rounds",
        "2",
        "--difficulty",
        "3",
        "--auto-lab",
        "--lab-op",
        "paper",
    ]);
    assert!(out.status.success(), "{}", combined(&out));
    let report: Value = serde_json::from_slice(&out.stdout).expect("rsi paper lab loop report");
    let lab_artifacts = report["lab_artifacts"].as_array().expect("lab_artifacts array");
    assert_eq!(lab_artifacts.len(), 2, "expected 2 paper lab artifacts: {report}");
    for artifact in lab_artifacts {
        assert_eq!(artifact["schema"], "atlas.specimen_operator_report/1", "{artifact}");
    }
}

#[test]
fn component_compose_collaborates_across_rust_formula_and_worker_ops() {
    let dir = temp_dir("worker-compose-collab");
    let comp_path = dir.join("compose_collab.json");
    write_json(
        &comp_path,
        &json!({
            "schema": "atlas.assembly.composition/1",
            "id": "collab-paper-and-formula",
            "inputs": {
                "paper_req": {
                    "kind": "inline",
                    "value": {
                        "schema": "atlas.value.json/1",
                        "value": {
                            "action": "compose",
                            "pipeline": "superposition_to_sae_disentangle"
                        }
                    }
                },
                "formula_comp": {
                    "kind": "inline",
                    "value": {
                        "schema": "atlas.computation/2",
                        "value": {
                            "schema": "atlas.computation/2",
                            "id": "welch-check",
                            "inputs": [
                                {"id": "n_features", "role": "artifact", "unit": "scalar", "value": 10.0},
                                {"id": "dim", "role": "artifact", "unit": "scalar", "value": 6.0}
                            ],
                            "nodes": [{
                                "id": "eval",
                                "op": "atlas.paper_sae_welch_coherence_bound",
                                "level": "l2",
                                "args": [
                                    {"port": "n_features", "input": "n_features"},
                                    {"port": "dim", "input": "dim"}
                                ],
                                "outputs": [{"name": "value", "identity": {"unit": "scalar", "estimator": "analytic"}}]
                            }],
                            "outputs": [{
                                "id": "result",
                                "node": "eval",
                                "port": "value",
                                "quantity": "welch_bound",
                                "unit": "scalar",
                                "estimator": "analytic"
                            }]
                        }
                    }
                }
            },
            "steps": [
                {
                    "id": "paper_stage",
                    "operation": "worker.paper_gauntlet",
                    "inputs": {
                        "request": {"kind": "named", "name": "paper_req", "schema": "atlas.value.json/1"}
                    }
                },
                {
                    "id": "formula_stage",
                    "operation": "compute.evaluate",
                    "inputs": {
                        "computation": {"kind": "named", "name": "formula_comp", "schema": "atlas.computation/2"}
                    }
                }
            ],
            "outputs": ["paper_stage", "formula_stage"]
        }),
    );
    let out = atlas(&["component", "compose", comp_path.to_str().unwrap()]);
    assert!(out.status.success(), "{}", combined(&out));
    let payload: Value = serde_json::from_slice(&out.stdout).expect("compose output JSON");
    assert_eq!(payload["complete"], true, "{payload}");
    assert_eq!(
        payload["outputs"]["paper_stage"]["value"]["composed"]["status"],
        "ready",
        "{payload}"
    );
    let welch_val = payload["outputs"]["formula_stage"]["value"]["outputs"][0]["value"]
        .as_f64()
        .expect("welch formula output");
    assert!((welch_val - (4.0_f64 / 54.0_f64).sqrt()).abs() < 1e-12);
}

#[test]
fn agent_guide_coverage_summary_and_worker_mode_precedence() {
    let dir = temp_dir("agent-guide-and-mode");
    let guide_out = atlas(&["agent", "guide", "--json"]);
    assert!(guide_out.status.success(), "{}", combined(&guide_out));
    let guide: Value = serde_json::from_slice(&guide_out.stdout).expect("guide JSON");
    assert_eq!(guide["routes"].as_array().map(Vec::len), Some(7), "{guide}");
    assert!(!guide["soundness_rules"].as_array().unwrap().is_empty());

    let cov_out = atlas(&["agent", "coverage", "--json"]);
    assert!(cov_out.status.success(), "{}", combined(&cov_out));
    let cov: Value = serde_json::from_slice(&cov_out.stdout).expect("coverage JSON");
    assert!(cov["summary"]["catalog_operations"].as_u64().unwrap_or(0) > 300);
    assert!(cov["summary"]["worker_operations"].as_u64().unwrap_or(0) >= 100);

    // Verify MCP atlas_catalog exposes component='worker' & specific worker.* mode ops
    let mut child = Command::new(env!("CARGO_BIN_EXE_atlas"))
        .current_dir(workspace_root())
        .args(["agent", "serve"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn agent serve");
    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(
            stdin,
            "{}",
            json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"atlas_catalog","arguments":{"component":"worker"}}})
        )
        .unwrap();
        writeln!(
            stdin,
            "{}",
            json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"atlas_catalog","arguments":{"operation":"worker.paper_gauntlet.compose"}}})
        )
        .unwrap();
        writeln!(
            stdin,
            "{}",
            json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"atlas_catalog","arguments":{"output_schema":"atlas.specimen_operator_report/1"}}})
        )
        .unwrap();
        writeln!(
            stdin,
            "{}",
            json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"atlas_catalog","arguments":{"output_schema":"atlas.explore_delta/1"}}})
        )
        .unwrap();
    }
    let mcp_out = child.wait_with_output().expect("wait agent serve");
    assert!(mcp_out.status.success(), "{}", combined(&mcp_out));
    let lines: Vec<Value> = String::from_utf8_lossy(&mcp_out.stdout)
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 4);
    assert!(lines[0]["result"]["structuredContent"]["operations"]
        .as_array()
        .unwrap()
        .iter()
        .any(|op| op["id"] == "worker.paper_gauntlet"));
    assert_eq!(
        lines[1]["result"]["structuredContent"]["operation"]["id"],
        "worker.paper_gauntlet.compose"
    );
    assert!(lines[2]["result"]["structuredContent"]["operations"]
        .as_array()
        .unwrap()
        .iter()
        .any(|op| op["id"] == "worker.paper_gauntlet"));
    assert!(lines[3]["result"]["structuredContent"]["operations"]
        .as_array()
        .unwrap()
        .iter()
        .any(|op| op["id"] == "explore.delta"));

    let bad_lab_op = atlas(&["rsi", "loop", "--lab-op", "bogus"]);
    assert!(!bad_lab_op.status.success());
    assert!(combined(&bad_lab_op).contains("auto|specimen|paper|transformer|discover"));

    // Verify fixed_request discriminator cannot be hijacked by user-supplied request.action
    let mode_req = dir.join("mode_precedence.json");
    write_json(
        &mode_req,
        &json!({
            "operation": "worker.paper_gauntlet.compose",
            "inputs": {
                "request": {
                    "kind": "inline",
                    "value": {
                        "schema": "atlas.value.json/1",
                        "value": {
                            "action": "registry",
                            "pipeline": "dpo_to_rmsnorm_stability"
                        }
                    }
                }
            }
        }),
    );
    let mode_out = atlas(&["component", "invoke", mode_req.to_str().unwrap()]);
    assert!(mode_out.status.success(), "{}", combined(&mode_out));
    let mode_json: Value = serde_json::from_slice(&mode_out.stdout).unwrap();
    assert_eq!(mode_json["output"]["value"]["action"], "compose", "{mode_json}");
    assert_eq!(mode_json["output"]["value"]["composed"]["status"], "ready", "{mode_json}");
}

#[test]
fn specimen_transformer_live_probe_and_agent_compile_work_end_to_end() {
    let dir = temp_dir("transformer-probe-compile");

    // 1. Invoke worker.specimen_transformer.hybrid_certify & verify with atlas check (specimen.hybrid_sound)
    let hyb_req = dir.join("hyb_req.json");
    write_json(
        &hyb_req,
        &json!({
            "operation": "worker.specimen_transformer",
            "inputs": {
                "request": {
                    "kind": "inline",
                    "value": {
                        "schema": "atlas.value.json/1",
                        "value": {
                            "action": "hybrid_certify",
                            "prompt_tokens": [1, 2, 4],
                            "eps": 1e-5,
                            "steps": 2
                        }
                    }
                }
            }
        }),
    );
    let hyb_out = atlas(&["component", "invoke", hyb_req.to_str().unwrap()]);
    assert!(hyb_out.status.success(), "{}", combined(&hyb_out));
    let hyb_json: Value = serde_json::from_slice(&hyb_out.stdout).unwrap();
    let hyb_report = dir.join("hyb_report.json");
    write_json(&hyb_report, &hyb_json["output"]["value"]);
    let chk_hyb = atlas(&["check", hyb_report.to_str().unwrap(), "--json"]);
    assert!(chk_hyb.status.success(), "{}", combined(&chk_hyb));

    // 2. Invoke worker.live_probe.diff_certify & verify with atlas check
    let probe_req = dir.join("probe_req.json");
    write_json(
        &probe_req,
        &json!({
            "operation": "worker.live_probe",
            "inputs": {
                "request": {
                    "kind": "inline",
                    "value": {
                        "schema": "atlas.value.json/1",
                        "value": {
                            "action": "diff_certify",
                            "w_before": [[0.4, 0.1], [-0.2, 0.5]],
                            "w_after": [[0.401, 0.1], [-0.2, 0.501]],
                            "logit_gap": 0.5
                        }
                    }
                }
            }
        }),
    );
    let probe_out = atlas(&["component", "invoke", probe_req.to_str().unwrap()]);
    assert!(probe_out.status.success(), "{}", combined(&probe_out));
    let probe_json: Value = serde_json::from_slice(&probe_out.stdout).unwrap();
    assert_eq!(probe_json["output"]["value"]["status"], "certified", "{probe_json}");
    let probe_report = dir.join("probe_report.json");
    write_json(&probe_report, &probe_json["output"]["value"]);
    let chk_probe = atlas(&["check", probe_report.to_str().unwrap(), "--json"]);
    assert!(chk_probe.status.success(), "{}", combined(&chk_probe));

    // 3. Compile a goal into a validated task JSON via `atlas agent compile` and execute it end-to-end
    let compiled_task = dir.join("compiled_task.json");
    let task_root = dir.join("agent_root");
    let comp_out = atlas(&[
        "agent",
        "compile",
        "--goal",
        "hybrid transformer rollout and margin certification",
        "--id",
        "compiled-hyb-test",
        "--evidence",
        "P1",
        "--budget",
        "2",
        "--out",
        compiled_task.to_str().unwrap(),
        "--json",
    ]);
    assert!(comp_out.status.success(), "{}", combined(&comp_out));
    let comp_json: Value = serde_json::from_slice(&comp_out.stdout).unwrap();
    assert_eq!(comp_json["route_family"], "transformer_hybrid_specimen", "{comp_json}");
    assert_eq!(comp_json["validation"]["valid"], true, "{comp_json}");

    let create_out = atlas(&[
        "agent",
        "create",
        compiled_task.to_str().unwrap(),
        "--root",
        task_root.to_str().unwrap(),
    ]);
    assert!(create_out.status.success(), "{}", combined(&create_out));
    let run_out = atlas(&[
        "agent",
        "run",
        "compiled-hyb-test",
        "--root",
        task_root.to_str().unwrap(),
    ]);
    assert!(run_out.status.success(), "{}", combined(&run_out));
}

#[test]
fn rsi_loop_discover_lab_op_emits_verified_hybrid_and_parity_artifacts() {
    let dir = temp_dir("rsi-discover");
    let report_path = dir.join("loop_discover.json");
    let out = atlas(&[
        "rsi",
        "loop",
        "--seed",
        "7",
        "--rounds",
        "2",
        "--auto-lab",
        "--lab-op",
        "discover",
        "--out",
        report_path.to_str().unwrap(),
    ]);
    assert!(out.status.success(), "{}", combined(&out));
    let report: Value = serde_json::from_slice(&std::fs::read(&report_path).unwrap()).unwrap();
    assert_eq!(
        report["lab_artifacts"].as_array().map(Vec::len),
        Some(4),
        "expected 2 artifacts per round * 2 rounds: {report}"
    );
}
