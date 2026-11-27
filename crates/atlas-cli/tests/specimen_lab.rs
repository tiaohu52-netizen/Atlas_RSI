//! Public specimen-lab contracts, invocation parity, and offline report rechecking.

mod common;

use common::{combined, temp_dir, workspace_root, write_json};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const OP: &str = "recursion.specimen_lab";
const REQUEST: &str = "atlas.specimen_lab_request/1";
const REPORT: &str = "atlas.specimen_lab_report/1";
const RULE: &str = "lint:rsi.specimen_lab_sound";

fn read(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn fixture() -> Value {
    read(&workspace_root().join("fixtures/specimen_lab/request.json"))
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        Self(temp_dir(tag))
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_atlas"));
        cmd.current_dir(&self.0)
            .env_remove("ATLAS_COMPOSITIONS")
            .env_remove("ATLAS_STORE")
            .args(args);
        cmd
    }

    fn run(&self, args: &[&str]) -> Output {
        self.command(args).output().unwrap()
    }

    fn ok(&self, args: &[&str]) -> Output {
        let out = self.run(args);
        assert!(out.status.success(), "{}", combined(&out));
        out
    }

    fn json(&self, args: &[&str]) -> Value {
        serde_json::from_slice(&self.ok(args).stdout).unwrap()
    }

    fn write(&self, name: &str, value: &Value) {
        write_json(&self.0.join(name), value);
    }

    fn invoke(&self, request: &Value) -> Value {
        self.write("invoke.json", &json!({
            "operation": OP,
            "inputs": {"request": {"kind": "inline", "value": {"schema": REQUEST, "value": request}}}
        }));
        let result = self.json(&["component", "invoke", "invoke.json"]);
        assert_eq!(result["operation"], OP);
        assert_eq!(result["status"], "ready");
        assert_eq!(result["output"]["schema"], REPORT);
        result["output"]["value"].clone()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn public_ports_schema_kinds_and_help_are_discoverable() {
    let s = Scratch::new("specimen-discovery");
    let help = String::from_utf8(s.ok(&["machine", "specimen", "--help"]).stdout).unwrap();
    for text in [
        "machine specimen <request.json>",
        "--predictions",
        "--observations",
        "--out",
        OP,
        REQUEST,
        REPORT,
    ] {
        assert!(help.contains(text), "missing {text} in {help}");
    }
    assert_eq!(s.run(&["machine", "specimen"]).status.code(), Some(2));
    let catalog = s.json(&["component", "catalog"]);
    let mut ops = catalog["operations"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|op| op["id"] == OP);
    let op = ops.next().expect("registered specimen lab operation");
    assert!(ops.next().is_none());
    assert_eq!(op["component"], "recursion");
    assert_eq!(op["inputs"].as_array().unwrap().len(), 1);
    assert_eq!(op["inputs"][0]["name"], "request");
    assert_eq!(op["inputs"][0]["schema"], REQUEST);
    assert_eq!(op["output"]["name"], "report");
    assert_eq!(op["output"]["schema"], REPORT);

    let kinds = String::from_utf8(s.ok(&["schema", "--list"]).stdout).unwrap();
    for (kind, id) in [
        ("specimen_lab_request", REQUEST),
        ("specimen_lab_report", REPORT),
    ] {
        assert!(kinds
            .lines()
            .any(|row| row == format!("{kind}\t{id}\trecursion")));
        let schema = s.json(&["schema", "--kind", kind]);
        assert!(schema["properties"]["schema"].is_object());
    }
}

#[test]
fn retrieval_feedback_ports_kinds_and_proposal_rule_are_public() {
    let s = Scratch::new("retrieval-feedback-discovery");
    let request = "atlas.retrieval_probe_request/1";
    let proposal = "atlas.retrieval_selection_proposal/1";
    let catalog = s.json(&["component", "catalog"]);
    let op = catalog["operations"]
        .as_array()
        .unwrap()
        .iter()
        .find(|op| op["id"] == "recursion.retrieval_feedback")
        .expect("retrieval feedback operation");
    assert_eq!(op["component"], "recursion");
    assert_eq!(op["read_only"], true);
    assert_eq!(op["inputs"].as_array().unwrap().len(), 1);
    assert_eq!(op["inputs"][0]["name"], "request");
    assert_eq!(op["inputs"][0]["schema"], request);
    assert_eq!(op["inputs"][0]["required"], true);
    assert_eq!(op["output"]["name"], "proposal");
    assert_eq!(op["output"]["schema"], proposal);

    let kinds = String::from_utf8(s.ok(&["schema", "--list"]).stdout).unwrap();
    for (kind, id) in [
        ("retrieval_probe_request", request),
        ("retrieval_selection_proposal", proposal),
    ] {
        assert!(kinds
            .lines()
            .any(|row| row == format!("{kind}\t{id}\trecursion")));
    }
    let rules = String::from_utf8(s.ok(&["check", "--list-rules"]).stdout).unwrap();
    assert!(rules
        .lines()
        .any(|row| row == "lint\trsi.retrieval_feedback_sound\tretrieval_selection_proposal"));
}

#[test]
fn machine_and_component_emit_the_same_checkable_report() {
    let s = Scratch::new("specimen-report");
    let request = fixture();
    s.write("request.json", &request);
    s.ok(&["check", "request.json"]);
    let out = s.ok(&[
        "machine",
        "specimen",
        "request.json",
        "--out",
        "report.json",
    ]);
    assert!(out.stdout.is_empty());
    let mut report = read(&s.0.join("report.json"));
    assert_eq!(report, s.invoke(&request));
    assert_eq!(report["schema"], REPORT);
    assert!(report["report_digest"]
        .as_str()
        .unwrap()
        .starts_with("sha256:"));
    assert!(!report["provenance"].is_null());
    let checked = s.json(&["check", "report.json", "--json"]);
    assert!(checked["checks"]
        .as_array()
        .unwrap()
        .iter()
        .any(|c| c["name"] == RULE && c["ok"] == true));

    // The forged digest is still a well-formed SHA-256 string: the semantic rule must reject it.
    report["report_digest"] = json!(format!("sha256:{}", "0".repeat(64)));
    s.write("tampered.json", &report);
    let bad = s.run(&["check", "tampered.json", "--json"]);
    assert_eq!(bad.status.code(), Some(1), "{}", combined(&bad));
    let check: Value = serde_json::from_slice(&bad.stdout).unwrap();
    assert!(check["checks"]
        .as_array()
        .unwrap()
        .iter()
        .any(|c| c["name"] == RULE && c["ok"] == false));
}

/// Two independent files for the same coordinate: neither carries the other side.
fn transfer_anchors() -> (Value, Value) {
    let model = format!("sha256:{}", "1".repeat(64));
    let observation = json!({"model_digest": model, "conditions_digest": format!("sha256:{}", "2".repeat(64)),
        "case_id": "example", "target": "reading", "value": 3.0});
    let mut prediction = observation.clone();
    prediction["theory"] = json!("fixture");
    prediction["tolerance"] = json!(0.125);
    let predictions = json!({"schema": "atlas.specimen_transfer/1", "source": "fixture",
        "condition": "held out", "model_digest": model, "predictions": [prediction], "observations": []});
    let mut anchor = predictions.clone();
    anchor["predictions"] = json!([]);
    anchor["observations"] = json!([observation]);
    (predictions, anchor)
}

#[test]
fn observations_file_matches_an_explicitly_assembled_component_input() {
    let s = Scratch::new("specimen-observations");
    let (predictions, anchor) = transfer_anchors();
    let mut request = fixture();
    request["transfer"] = predictions;
    s.write("predictions.json", &request);
    request["transfer"]["observations"] = anchor["observations"].clone();
    let expected = s.invoke(&request);
    assert_eq!(expected["transfer"]["comparisons"][0]["observed"], 3.0);
    for attachment in [json!({"anchor": &anchor}), anchor] {
        s.write("observations.json", &attachment);
        let got = s.json(&[
            "machine",
            "specimen",
            "predictions.json",
            "--observations",
            "observations.json",
        ]);
        assert_eq!(got, expected);
    }
    // Observations must not silently replace the predeclared predictions.
    s.write("leaked.json", &request["transfer"]);
    let failed = s.run(&[
        "machine",
        "specimen",
        "predictions.json",
        "--observations",
        "leaked.json",
        "--out",
        "bad.json",
    ]);
    assert_eq!(failed.status.code(), Some(1), "{}", combined(&failed));
    assert!(!s.0.join("bad.json").exists());
}

#[test]
fn prediction_file_alone_keeps_the_comparison_pending() {
    let s = Scratch::new("specimen-predictions");
    let (predictions, _) = transfer_anchors();
    let mut request = fixture();
    request.as_object_mut().unwrap().remove("transfer");
    s.write("request.json", &request);
    s.write("forecast.json", &predictions);
    let got = s.json(&[
        "machine",
        "specimen",
        "request.json",
        "--predictions",
        "forecast.json",
    ]);
    request["transfer"] = predictions;
    assert_eq!(got, s.invoke(&request));
    let comparison = &got["transfer"]["comparisons"][0];
    assert_eq!(comparison["status"], "awaiting_observation");
    assert!(comparison["observed"].is_null());
}

#[test]
fn separate_prediction_and_observation_files_match_component_without_prefilled_transfer() {
    let s = Scratch::new("specimen-separate-anchors");
    let (predictions, observations) = transfer_anchors();
    let mut request = fixture();
    request.as_object_mut().unwrap().remove("transfer");
    s.write("request.json", &request);
    s.write("forecast.json", &json!({"anchor": &predictions}));
    s.write("capture.json", &observations);
    // Even when observations are named first on the command line, predictions are attached first.
    let got = s.json(&[
        "machine",
        "specimen",
        "request.json",
        "--observations",
        "capture.json",
        "--predictions",
        "forecast.json",
    ]);
    request["transfer"] = predictions;
    request["transfer"]["observations"] = observations["observations"].clone();
    assert_eq!(got, s.invoke(&request));
    assert_eq!(got["transfer"]["comparisons"][0]["observed"], 3.0);
}

#[test]
fn prediction_file_cannot_overwrite_a_predeclared_forecast() {
    let s = Scratch::new("specimen-forecast-overwrite");
    let (mut replacement, _) = transfer_anchors();
    let mut request = fixture();
    request["transfer"] = replacement.clone();
    s.write("request.json", &request);
    replacement["predictions"][0]["value"] = json!(42.0);
    s.write("replacement.json", &replacement);
    let out = s.run(&[
        "machine",
        "specimen",
        "request.json",
        "--predictions",
        "replacement.json",
        "--out",
        "report.json",
    ]);
    assert_eq!(out.status.code(), Some(1), "{}", combined(&out));
    assert!(combined(&out).contains("--predictions replacement.json"));
    assert!(!s.0.join("report.json").exists());
    assert_eq!(read(&s.0.join("request.json")), request);
}

#[test]
fn shortcut_does_not_bypass_catalog_discovery() {
    let s = Scratch::new("specimen-catalog");
    s.write("request.json", &fixture());
    let approved = s.0.join("approved");
    fs::create_dir(&approved).unwrap();
    write_json(&approved.join("broken.json"), &json!({}));
    let out = s
        .command(&[
            "machine",
            "specimen",
            "request.json",
            "--out",
            "report.json",
        ])
        .env("ATLAS_COMPOSITIONS", approved)
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(combined(&out).contains("broken.json"));
    assert!(!s.0.join("report.json").exists());
}
