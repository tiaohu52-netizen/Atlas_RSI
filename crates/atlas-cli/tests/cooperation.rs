//! Public CLI tests: computation, not a golden copy of a report, is the oracle.

mod common;

use atlas_capability::cooperation::{digest, CooperationReport};
use common::{combined, temp_dir, workspace_root, write_json};
use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::mpsc;
use std::time::Duration;

const LIVE: &str = "live:cooperation.replay";
const STRUCTURE: &str = "lint:cooperation.structure";
const REPORT: &str = "atlas.cooperation_report/1";
const BOUND: &str = "atlas.lowrank_bound/1";
const RANDOM_BOUND: &str = "atlas.randnla_bound/1";

struct Cli {
    dir: PathBuf,
    methods: Option<PathBuf>,
    compositions: Option<PathBuf>,
}

impl Cli {
    fn new(tag: &str) -> Self {
        Self {
            dir: temp_dir(tag),
            methods: None,
            compositions: None,
        }
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_atlas"));
        cmd.current_dir(&self.dir)
            .args(args)
            .env_remove("ATLAS_STORE");
        for (key, path) in [
            ("ATLAS_MATH_METHODS", &self.methods),
            ("ATLAS_COMPOSITIONS", &self.compositions),
        ] {
            cmd.env_remove(key);
            if let Some(path) = path {
                cmd.env(key, path);
            }
        }
        cmd
    }

    fn run(&self, args: &[&str]) -> Output {
        self.command(args).output().unwrap()
    }

    fn ok(&self, args: &[&str]) -> Output {
        let output = self.run(args);
        assert!(output.status.success(), "{}", combined(&output));
        output
    }

    fn json(&self, args: &[&str]) -> Value {
        serde_json::from_slice(&self.ok(args).stdout).unwrap()
    }

    fn write(&self, name: &str, value: &Value) {
        write_json(&self.dir.join(name), value);
    }

    fn cooperate(&self, request: &Value) -> Value {
        self.write("request.json", request);
        self.json(&["capability", "cooperate", "request.json"])
    }

    fn checked(&self, value: &Value) {
        self.write("check.json", value);
        let check = self.json(&["check", "check.json", "--json"]);
        assert_eq!(check["ok"], true, "{check}");
        assert!(entry(&check, LIVE), "{check}");
    }

    fn rejected(&self, value: &Value) -> Value {
        self.write("check.json", value);
        let output = self.run(&["check", "check.json", "--json"]);
        assert_eq!(output.status.code(), Some(1), "{}", combined(&output));
        let check: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(check["ok"], false);
        assert!(!entry(&check, LIVE), "{check}");
        check
    }
}

impl Drop for Cli {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn read(path: impl AsRef<Path>) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn fixture(name: &str) -> Value {
    read(workspace_root().join("fixtures/cooperation").join(name))
}

fn entry(check: &Value, name: &str) -> bool {
    check["checks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["name"] == name)
        .unwrap_or_else(|| panic!("missing {name} in {check}"))["ok"]
        .as_bool()
        .unwrap()
}

fn route<'a>(report: &'a Value, target: &str) -> &'a Value {
    report["routes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["target"] == target)
        .unwrap()
}

fn seal(report: &mut CooperationReport) {
    report.report_digest.clear();
    report.report_digest = digest(report).unwrap();
}

#[test]
fn stream_replies_to_cooperation_before_eof_and_continues_after_missing_input() {
    let cli = Cli::new("cooperate-stream");
    let request = fixture("spectrum.json");
    let invocation = json!({"operation":"capability.cooperate", "inputs":{
        "request":{"kind":"inline","value":{"schema":request["schema"],"value":request}}
    }});
    cli.write("invocation.json", &invocation);
    let file = cli.json(&["component", "invoke", "invocation.json"]);
    let mut child = cli.command(&["component", "invoke", "--stream"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn().unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let (send, recv) = mpsc::channel();
    let reader = std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            if send.send(line.unwrap()).is_err() { break; }
        }
    });
    let mut exchange = |value: &Value| {
        writeln!(stdin, "{value}").unwrap();
        stdin.flush().unwrap();
        let line = recv.recv_timeout(Duration::from_secs(15)).expect("reply while stdin is still open");
        serde_json::from_str::<Value>(&line).unwrap()
    };
    let first = exchange(&invocation);
    let missing = exchange(&json!({"operation":"capability.cooperate"}));
    let second = exchange(&invocation);
    drop(stdin);
    assert!(child.wait().unwrap().success());
    reader.join().unwrap();
    assert_eq!(first, file);
    assert_eq!(missing["status"], "needs_input");
    assert_eq!(second, first);
}

#[test]
fn public_multi_target_command_emits_the_component_report_and_correct_scoped_values() {
    let cli = Cli::new("cooperate-spectrum");
    let req = fixture("spectrum.json");
    cli.write("request.json", &req);
    let help = cli.ok(&["capability", "cooperate", "--help"]);
    assert!(String::from_utf8(help.stdout)
        .unwrap()
        .contains("capability cooperate <request.json>"));
    assert_eq!(cli.run(&["capability", "cooperate"]).status.code(), Some(2));
    let output = cli.ok(&[
        "capability",
        "cooperate",
        "request.json",
        "--out",
        "result.json",
    ]);
    assert!(output.stdout.is_empty());
    let report = read(cli.dir.join("result.json"));
    assert_eq!(report["schema"], REPORT);
    assert_eq!(report["request"], req);
    cli.write(
        "invocation.json",
        &json!({"operation":"capability.cooperate", "inputs":{
            "request":{"kind":"inline","value":{"schema":req["schema"],"value":req}}
        }}),
    );
    let component = cli.json(&["component", "invoke", "invocation.json"]);
    assert_eq!(component["output"]["value"], report);
    cli.checked(&component);

    // The selected task's w delta, not the base W, the other task, or its bias.
    let steps = report["execution"]["result"]["steps"].as_object().unwrap();
    let spectra: Vec<_> = steps
        .values()
        .filter(|s| s["operation"] == "weights.spectrum")
        .collect();
    assert_eq!(spectra.len(), 1);
    assert_eq!(
        spectra[0]["output"]["value"]["singular_values"],
        json!([4.0, 3.0, 2.0, 1.0])
    );
    assert_eq!(report["execution"]["result"]["evaluations"], 4);
    for (target, field, expected) in [
        (BOUND, "tail_error", 14_f64.sqrt()),
        (RANDOM_BOUND, "hmt_bound", 28_f64.sqrt()),
    ] {
        let r = route(&report, target);
        assert_eq!(r["status"], "ready");
        assert_eq!(r["output"]["schema"], target);
        assert_eq!(r["output"], steps[r["root"].as_str().unwrap()]["output"]);
        assert!((r["output"]["value"][field].as_f64().unwrap() - expected).abs() < 1e-12);
    }
    cli.checked(&report);
}

#[test]
fn discovery_emits_no_values_and_partial_evaluations_keep_the_reason_and_the_successful_sibling() {
    let cli = Cli::new("cooperate-modes");
    let mut req = fixture("spectrum.json");
    req["inputs"]["randnla_params"]["value"]["oversampling"] = json!(1); // HMT cannot evaluate at p=1.
    req["mode"] = json!("discover");
    let discovery = cli.cooperate(&req);
    assert!(discovery["execution"].is_null());
    for target in [BOUND, RANDOM_BOUND] {
        let r = route(&discovery, target);
        assert_eq!(r["status"], "planned");
        assert!(r["output"].is_null() && r["root"].is_null());
    }
    cli.checked(&discovery);
    req["mode"] = json!("evaluate");
    let partial = cli.cooperate(&req);
    assert_eq!(route(&partial, BOUND)["status"], "ready");
    let bad = route(&partial, RANDOM_BOUND);
    assert_eq!(bad["status"], "undetermined");
    assert!(bad["output"].is_null());
    assert!(
        partial["execution"]["result"]["steps"][bad["root"].as_str().unwrap()]["reason"]
            .as_str()
            .unwrap()
            .contains("oversampling")
    );
    cli.checked(&partial);
    req["max_solves"] = json!(1);
    let limited = cli.cooperate(&req);
    assert_eq!(limited["search"]["solves"], 1);
    assert_eq!(limited["search"]["truncated"], true);
    assert!(limited["search"]["targets"]
        .as_array()
        .unwrap()
        .iter()
        .any(|t| !t["unsearched"].as_array().unwrap().is_empty()));
}

#[test]
fn rehashing_a_forged_fingerprint_root_pair_or_consistent_leaf_value_does_not_pass_check() {
    let cli = Cli::new("cooperate-forgery");
    let original: CooperationReport =
        serde_json::from_value(cli.cooperate(&fixture("spectrum.json"))).unwrap();
    let mut changed = original.clone();
    changed.catalog_digest = format!("sha256:{}", "0".repeat(64));
    seal(&mut changed);
    cli.rejected(&json!(changed));

    let mut changed = original.clone();
    let (first, other) = changed.routes.split_at_mut(1);
    std::mem::swap(&mut first[0].root, &mut other[0].root);
    seal(&mut changed);
    assert!(!entry(&cli.rejected(&json!(changed)), STRUCTURE));

    let mut changed = original;
    let r = changed
        .routes
        .iter_mut()
        .find(|r| r.target == BOUND)
        .unwrap();
    r.output.as_mut().unwrap().value["tail_error"] = json!(123.456);
    changed
        .execution
        .as_mut()
        .unwrap()
        .result
        .steps
        .get_mut(r.root.as_ref().unwrap())
        .unwrap()
        .output = r.output.clone();
    seal(&mut changed);
    // The projections agree with each other and the digest is valid. The false
    // number must still cause a nonzero process exit, specifically at live replay.
    assert!(entry(&cli.rejected(&json!(changed)), STRUCTURE));
}

#[test]
fn approved_methods_and_compositions_can_be_renamed_or_removed_without_fabricating_a_route() {
    let mut cli = Cli::new("cooperate-approved");
    let pack = read(workspace_root().join("crates/atlas-assembly/data/math_methods.json"));
    let mut method = pack["methods"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["id"] == "math.gate_difference")
        .unwrap()
        .clone();
    // Registered generic output contract; none of the bundled domain methods produces it.
    let target = "atlas.math_method_value/1";
    let factors = "atlas.routing_factors/1";
    method["id"] = json!("math.cli_delta");
    method["output"]["schema"] = json!(target);
    let mut methods = json!({"schema":pack["schema"], "methods":[method]});
    cli.write("local-methods.json", &methods);
    cli.methods = Some(cli.dir.join("local-methods.json"));
    let defs = cli.dir.join("approved");
    fs::create_dir(&defs).unwrap();
    write_json(
        &defs.join("wrapped.json"),
        &json!({
            "schema":"atlas.component_definition/1", "id":"local.wrap_delta", "version":"1",
            "inputs":[{"name":"factors","schema":factors,"description":"physical input","required":true}],
            "steps":[{"id":"difference","operation":"math.cli_delta", "inputs":{
                "factors":{"kind":"named","name":"factors","schema":factors}
            }}], "outputs":["difference"], "typed_output":{"step":"difference","schema":target}
        }),
    );
    cli.compositions = Some(defs);
    let req = json!({"schema":"atlas.cooperation_request/1", "mode":"evaluate", "targets":[target],
        "inputs":{"factors":{"schema":factors,"value":{"schema":factors,"subject":"panel:Q",
            "edited_state":7.0,"base_expert_weight":2.0,"edited_expert_weight":5.0}}},
        "max_solves":12,"max_routes":4});
    let both = cli.cooperate(&req);
    let ops = |r: &Value| -> Vec<String> {
        r["routes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|route| {
                let step = &r["execution"]["result"]["steps"][route["root"].as_str().unwrap()];
                assert_eq!(step["output"]["value"]["value"], 3.0);
                assert_eq!(step["output"]["value"]["subject"], "panel:Q");
                step["operation"].as_str().unwrap().to_string()
            })
            .collect()
    };
    let roots = ops(&both);
    assert!(roots.iter().any(|id| id == "local.wrap_delta"));
    assert!(roots.iter().any(|id| id == "math.cli_delta"));
    cli.checked(&both);

    let empty = cli.dir.join("empty-approved");
    fs::create_dir(&empty).unwrap();
    cli.compositions = Some(empty); // A valid directory, not a loading failure.
    cli.rejected(&both);
    let direct = cli.cooperate(&req);
    assert_eq!(ops(&direct), ["math.cli_delta"]);
    methods["methods"][0]["id"] = json!("math.cli_renamed");
    cli.write("local-methods.json", &methods);
    cli.rejected(&direct);
    let renamed = cli.cooperate(&req);
    assert_eq!(ops(&renamed), ["math.cli_renamed"]);
    cli.checked(&renamed);

    cli.methods = None;
    cli.rejected(&renamed);
    let absent = cli.cooperate(&req);
    assert_eq!(absent["routes"], json!([]));
    assert!(absent["execution"].is_null());
    assert_eq!(absent["search"]["targets"][0]["target"], target);
    assert!(!absent["search"]["targets"][0]["gaps"]
        .as_array()
        .unwrap()
        .is_empty());
    cli.checked(&absent);
}

#[test]
fn specimen_binds_each_routing_case_and_check_replays_the_embedded_panel() {
    let mut cli = Cli::new("cooperate-panel");
    let pack = read(workspace_root().join("crates/atlas-assembly/data/math_methods.json"));
    let mut alias = pack["methods"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["id"] == "math.additive_null")
        .unwrap()
        .clone();
    alias["id"] = json!("math.cli_panel_null");
    cli.write(
        "panel-method.json",
        &json!({"schema":pack["schema"], "methods":[alias]}),
    );
    cli.methods = Some(cli.dir.join("panel-method.json"));
    cli.write("lab.json", &fixture("routing-panel-base.json"));
    cli.write("config.json", &fixture("routing-config.json"));
    let lab = cli.json(&[
        "machine",
        "specimen",
        "lab.json",
        "--discover-cooperation",
        "config.json",
    ]);
    let panel = &lab["request"]["cooperation"];
    let cases = lab["request"]["cases"].as_array().unwrap();
    let receipts = panel["cases"].as_array().unwrap();
    assert_eq!(receipts.len(), cases.len());
    for case in cases {
        let r = &receipts
            .iter()
            .find(|row| row["case_id"] == case["case_id"])
            .unwrap()["report"];
        assert_eq!(
            r["request"]["inputs"]["case"]["value"],
            case["specimen"]["parameters"]
        );
        assert_eq!(r["schema"], REPORT);
        assert!(
            r["routes"].as_array().unwrap().iter().any(|route| {
                let root = route["root"].as_str().unwrap();
                r["execution"]["result"]["steps"][root]["operation"] == "math.cli_panel_null"
                    && route["output"]["value"]["value"] == 0.0
            }),
            "the machine shortcut must execute the caller's approved method"
        );
    }
    cli.checked(&lab);
    cli.checked(&lab["request"]);

    // Simulate an offline producer with valid per-case and outer report digests.
    // It may re-derive all the arena readings, but it cannot attest this catalog.
    use atlas_recursion::rsi::specimen_lab::{run, LabRequest};
    let mut req: LabRequest = serde_json::from_value(lab["request"].clone()).unwrap();
    for entry in &mut req.cooperation.as_mut().unwrap().cases {
        entry.report.catalog_digest = format!("sha256:{}", "a".repeat(64));
        seal(&mut entry.report);
    }
    let forged = json!(run(&req).expect("self-consistent offline panel"));
    let check = cli.rejected(&forged);
    assert!(entry(&check, "lint:rsi.specimen_lab_sound"));
}
