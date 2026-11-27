mod common;

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

struct FixtureDir(PathBuf);

impl Drop for FixtureDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct Client {
    process: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    id: u64,
}

impl Client {
    fn start(binary: &Path, workspace: &Path) -> Self {
        let mut process = native(binary, workspace)
            .args(["agent", "serve"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let input = process.stdin.take().unwrap();
        let output = BufReader::new(process.stdout.take().unwrap());
        Self {
            process,
            input,
            output,
            id: 0,
        }
    }

    fn send(&mut self, message: Value) {
        writeln!(self.input, "{message}").unwrap();
        self.input.flush().unwrap();
    }

    fn request(&mut self, method: &str, params: Value) -> Value {
        self.id += 1;
        self.send(json!({"jsonrpc":"2.0", "id":self.id, "method":method, "params":params}));
        let mut line = String::new();
        assert!(
            self.output.read_line(&mut line).unwrap() > 0,
            "MCP stdout closed"
        );
        let reply: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(reply["id"], self.id);
        assert!(reply.get("error").is_none(), "{reply}");
        reply["result"].clone()
    }

    fn tool(&mut self, name: &str, arguments: Value) -> Value {
        let reply = self.request("tools/call", json!({"name": name, "arguments": arguments}));
        assert_eq!(reply["isError"], false, "{reply}");
        assert_eq!(
            serde_json::from_str::<Value>(reply["content"][0]["text"].as_str().unwrap()).unwrap(),
            reply["structuredContent"]
        );
        reply["structuredContent"].clone()
    }

    fn finish(self) {
        drop(self.input);
        assert!(self.process.wait_with_output().unwrap().status.success());
    }
}

fn native(binary: &Path, workspace: &Path) -> Command {
    let mut command = Command::new(binary);
    command.current_dir(workspace).env("PATH", "");
    for variable in [
        "ATLAS_ROOT",
        "ATLAS_WORK",
        "ATLAS_STORE",
        "ATLAS_WORKER",
        "ATLAS_PYTHON",
        "ATLAS_BIN",
        "ATLAS_COMPOSITIONS",
        "ATLAS_MATH_METHODS",
    ] {
        command.env_remove(variable);
    }
    command
}

fn await_task(agent: &mut Client, id: &str) -> Value {
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        let status = agent.tool("atlas_task", json!({"action":"show", "id":id}));
        if status["status"] == "completed" {
            return status;
        }
        assert!(
            matches!(status["status"].as_str(), Some("ready" | "running"))
                && Instant::now() < deadline,
            "{status}"
        );
        thread::sleep(Duration::from_millis(30));
    }
}

fn readout(values: [f64; 2]) -> Value {
    json!({
        "kind": "inline",
        "value": {
            "schema": "atlas.explore_readout/1",
            "value": {
                "key": "activation", "kind": "vector", "unit": "count", "shape": [2],
                "values": values,
                "caliber": {"estimator":"e", "rowset":"r", "n":1, "aggregation":"mean", "scope":"mcp", "extra":{}}
            }
        }
    })
}

#[test]
fn standalone_atlas_exposes_tools_and_solves_a_typed_task_without_a_host() {
    let temp = FixtureDir(common::temp_dir("agent-mcp"));
    let workspace = temp.0.join("isolated").join("home");
    fs::create_dir_all(&workspace).unwrap();
    let binary = workspace.join(if cfg!(windows) { "atlas.exe" } else { "atlas" });
    if fs::hard_link(env!("CARGO_BIN_EXE_atlas"), &binary).is_err() {
        fs::copy(env!("CARGO_BIN_EXE_atlas"), &binary).unwrap();
    }
    let mut client = Client::start(&binary, &workspace);
    let init = client.request(
        "initialize",
        json!({
            "protocolVersion": "2025-11-25",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "1"}
        }),
    );
    assert_eq!(init["serverInfo"]["name"], "atlas");
    assert_eq!(init["protocolVersion"], "2025-11-25");
    client.send(json!({"jsonrpc":"2.0", "method":"notifications/initialized"}));
    let listing = client.request("tools/list", json!({}));
    let tools = listing["tools"].as_array().unwrap();
    assert!(tools
        .iter()
        .all(|tool| tool["inputSchema"]["type"] == "object"));
    assert!(tools.iter().any(|tool| tool["name"] == "atlas_task"));
    let environment = client.tool("atlas_environment", json!({}));
    assert_eq!(environment["worker_entry"], Value::Null);
    assert_eq!(
        environment["parameter_programming"]["request_contract"],
        "atlas.agent_task_request/1"
    );
    assert!(
        environment["parameter_programming"]["request_schema"]["properties"]["steps"].is_object()
    );
    let catalog = client.tool("atlas_catalog", json!({"operation":"explore.delta"}));
    assert_eq!(
        catalog["operation"]["output"]["schema"],
        "atlas.explore_delta/1"
    );
    let schema = client.tool(
        "atlas_schema",
        json!({"schema":"atlas.cooperation_request/1"}),
    );
    assert_eq!(schema["kind"], "cooperation_request");

    let delta = client.tool(
        "atlas_invoke",
        json!({"invocation": {
            "operation": "explore.delta",
            "inputs": {"a":readout([1.0, 2.0]), "b":readout([3.0, 5.0])}
        }}),
    );
    assert_eq!(delta["output"]["value"]["values"], json!([2.0, 3.0]));
    let id = "native:solve";
    let task = client.tool("atlas_task", json!({"action":"create", "request":{
        "schema":"atlas.agent_task_request/1", "id":id, "goal":"Find the direction of the measured difference", "budget":1,
        "solve": {
            "schema":"atlas.cooperation_request/1", "mode":"evaluate",
            "inputs":{"difference": delta["output"]},
            "targets":["atlas.explore_sign_consistency/1"], "max_solves":8, "max_routes":2
        }
    }}));
    assert_eq!(task["steps"][0]["id"], "capability.cooperate");
    client.tool("atlas_task", json!({"action":"run","id":id}));
    client.finish();
    let mut client = Client::start(&binary, &workspace);
    let init = client.request(
        "initialize",
        json!({
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "second-test-client", "version": "1"}
        }),
    );
    assert_eq!(init["protocolVersion"], "2025-06-18");
    client.send(json!({"jsonrpc":"2.0", "method":"notifications/initialized"}));
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        let response = client.tool("atlas_task", json!({"action":"show", "id":id}));
        if response["status"] == "completed" {
            break;
        }
        assert_eq!(response["status"], "running", "{response}");
        assert!(Instant::now() < deadline, "{response}");
        thread::sleep(Duration::from_millis(30));
    }
    let result = client.tool(
        "atlas_task",
        json!({
            "action":"result", "id":id, "step":"capability.cooperate", "part":"value"
        }),
    );
    let report = &result["output"];
    assert_eq!(report["schema"], "atlas.cooperation_report/1");
    assert!(
        report["routes"]
            .as_array()
            .unwrap()
            .iter()
            .any(|route| route["status"] == "ready"
                && route["output"]["schema"] == "atlas.explore_sign_consistency/1"),
        "{report}"
    );
    let check = client.tool("atlas_check", json!({"artifact":report}));
    assert_eq!(check["ok"], true, "{check}");
    assert!(check["checks"]
        .as_array()
        .unwrap()
        .iter()
        .any(|entry| entry["name"] == "live:cooperation.replay"));
    client.finish();

    let cli = native(&binary, &workspace)
        .args(["agent", "show", id, "--json"])
        .output()
        .unwrap();
    assert!(cli.status.success(), "{}", common::combined(&cli));
    assert_eq!(
        serde_json::from_slice::<Value>(&cli.stdout).unwrap()["status"],
        "completed"
    );
}

#[test]
fn parameter_program_validation_is_shared_and_has_no_side_effects() {
    let temp = FixtureDir(common::temp_dir("agent-validate"));
    let workspace = temp.0.join("isolated");
    fs::create_dir_all(&workspace).unwrap();
    let binary = workspace.join(if cfg!(windows) { "atlas.exe" } else { "atlas" });
    if fs::hard_link(env!("CARGO_BIN_EXE_atlas"), &binary).is_err() {
        fs::copy(env!("CARGO_BIN_EXE_atlas"), &binary).unwrap();
    }
    let mut request = json!({
        "schema": "atlas.agent_task_request/1",
        "id": "validate-only",
        "goal": "Validate typed steps before creating anything",
        "budget": 1,
        "steps": [{
            "id": "delta",
            "kind": "invoke",
            "invocation": {
                "operation": "explore.delta",
                "inputs": {"a": readout([1.0, 2.0])}
            },
            "variant": null
        }]
    });
    let mut client = Client::start(&binary, &workspace);
    let report = client.tool(
        "atlas_task",
        json!({"action":"validate", "request":request.clone()}),
    );
    assert_eq!(report["valid"], false);
    assert!(
        report["issues"]
            .as_array()
            .unwrap()
            .iter()
            .any(|issue| issue["code"] == "missing_input"),
        "{report}"
    );
    assert!(!workspace.join("work/agent/tasks").exists());

    request["steps"][0]["invocation"]["inputs"]["b"] = readout([3.0, 5.0]);
    let report = client.tool(
        "atlas_task",
        json!({"action":"validate", "request":request.clone()}),
    );
    assert_eq!(report["valid"], true, "{report}");
    client.finish();
    assert!(!workspace.join("work/agent/tasks").exists());

    let path = workspace.join("program.json");
    request["steps"][0]["invocation"]["inputs"]
        .as_object_mut()
        .unwrap()
        .remove("b");
    fs::write(&path, serde_json::to_vec(&request).unwrap()).unwrap();
    let invalid = native(&binary, &workspace)
        .args(["agent", "validate", path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert_eq!(
        invalid.status.code(),
        Some(2),
        "{}",
        common::combined(&invalid)
    );
    assert_eq!(
        serde_json::from_slice::<Value>(&invalid.stdout).unwrap()["valid"],
        false
    );
    assert!(!workspace.join("work/agent/tasks").exists());
}

#[test]
fn native_edit_trajectory_hands_a_measured_model_to_the_next_agent() {
    let temp = FixtureDir(common::temp_dir("model-program"));
    let workspace = temp.0.join("isolated").join("home");
    fs::create_dir_all(&workspace).unwrap();
    let binary = workspace.join(if cfg!(windows) { "atlas.exe" } else { "atlas" });
    if fs::hard_link(env!("CARGO_BIN_EXE_atlas"), &binary).is_err() {
        fs::copy(env!("CARGO_BIN_EXE_atlas"), &binary).unwrap();
    }
    let program: Value = serde_json::from_str(include_str!(
        "../../../fixtures/model_program/bf16-task.json"
    ))
    .unwrap();
    let id = program["id"].as_str().unwrap();
    let mut agent = Client::start(&binary, &workspace);
    let environment = agent.tool("atlas_environment", json!({}));
    assert_eq!(environment["worker_entry"], Value::Null);
    let arguments =
        environment["parameter_programming"]["model_operations"]["mcp_catalog_arguments"].clone();
    let model_operations = agent.tool("atlas_catalog", arguments);
    let available = model_operations["operations"].as_array().unwrap();
    assert!(available
        .iter()
        .all(|operation| operation["component"] == "model"));
    assert!(available
        .iter()
        .any(|operation| operation["id"] == "model.import"));
    assert!(available
        .iter()
        .any(|operation| operation["id"] == "model.tensor"));
    let edit = agent.tool("atlas_catalog", json!({"operation":"model.edit"}));
    assert_eq!(edit["operation"]["read_only"], false);
    assert_eq!(
        edit["operation"]["output"]["schema"],
        "atlas.model_edit_result/2"
    );
    assert!(edit["operation"]["inputs"]
        .as_array()
        .unwrap()
        .iter()
        .any(|port| {
            port["name"] == "target"
                && port["schema"] == "atlas.model_tensor_ref/1"
                && port["required"] == true
        }));
    let schema = agent.tool("atlas_schema", json!({"schema":"atlas.model_tensor_ref/1"}));
    assert_eq!(schema["kind"], "model_tensor_ref");
    let validation = agent.tool(
        "atlas_task",
        json!({"action":"validate", "request":program}),
    );
    assert_eq!(validation["valid"], true, "{validation}");
    agent.tool("atlas_task", json!({"action":"create", "request":program}));
    agent.tool("atlas_task", json!({"action":"run", "id":id}));
    let task = await_task(&mut agent, id);
    let result = |agent: &mut Client, step: &str| {
        agent.tool(
            "atlas_task",
            json!({"action":"result", "id":id, "step":step, "part":"value"}),
        )["output"]
            .clone()
    };
    let derived = result(&mut agent, "edit");
    let addressed = result(&mut agent, "address");
    let comparison = result(&mut agent, "compare");
    let parent = result(&mut agent, "base");
    let parameters = result(&mut agent, "parameters");
    assert_eq!(derived["target"], addressed);
    assert_eq!(addressed["model"], parent);
    assert_eq!(addressed["tensor"], parameters["tensors"]["w2"]);
    assert_eq!(derived["edit"]["before"], addressed["tensor"]["digest"]);
    assert_eq!(comparison["reference"], parent);
    assert_eq!(comparison["provenance"]["model"], derived["model"]);
    assert_eq!(derived["edit"]["within_tolerance"], true);
    assert_ne!(derived["edit"]["before"], derived["edit"]["after"]);
    assert!(derived["edit"]["input_measurement"].is_string());
    let verification = agent.tool("atlas_check", json!({"artifact":derived}));
    assert_eq!(verification["ok"], true, "{verification}");
    assert!(verification["checks"]
        .as_array()
        .unwrap()
        .iter()
        .any(|check| check["name"] == "live:model.edit.replay" && check["ok"] == true));
    let mut forged = derived.clone();
    forged["edit"]["protected_rows"][0]["value"][0] = json!(0.0);
    let disputed = agent.tool("atlas_check", json!({"artifact":forged}));
    assert_eq!(disputed["ok"], false, "{disputed}");
    let probability = |row: usize, side: &str| {
        comparison["value"][row][side]["expected_probability"]
            .as_f64()
            .unwrap()
    };
    assert!((probability(0, "observed") - probability(0, "baseline")).abs() < 0.001);
    assert!(probability(1, "baseline") < 0.5 && probability(1, "observed") > 0.5);
    let attempt = |id: &str| {
        &task["steps"]
            .as_array()
            .unwrap()
            .iter()
            .find(|step| step["id"] == id)
            .unwrap()["attempts"][0]
    };
    assert_eq!(attempt("edit")["request"]["actor"], "specimen-study");
    agent.finish();

    let carried_model = json!({
        "kind":"extract", "source":attempt("edit")["binding"],
        "pointer":"/model", "schema":"atlas.model_ref/1"
    });
    assert_eq!(carried_model["source"]["kind"], "artifact");
    let mut steps: Vec<_> = program["steps"]
        .as_array()
        .unwrap()
        .iter()
        .skip_while(|step| step["id"] != "address")
        .cloned()
        .collect();
    let [address, preserve, edit, compare] = steps.as_mut_slice() else {
        panic!("expected the address, preserve, edit and compare steps");
    };
    for step in [address, preserve, &mut *edit] {
        step["invocation"]["inputs"]["model"] = carried_model.clone();
        step["actor"] = json!("next-agent");
    }
    edit["invocation"]["inputs"]["request"]["value"]["value"]["edits"][0]["alpha"] = json!(-0.5);
    compare["invocation"]["inputs"]["baseline"] = attempt("base")["binding"].clone();
    let next = "program:bf16-next";
    let request = workspace.join("next.json");
    common::write_json(
        &request,
        &json!({
            "schema":"atlas.agent_task_request/1", "id":next,
            "goal":"Continue from the measured child using the original baseline", "budget":4, "steps":steps
        }),
    );
    let cli = |args: &[&str]| {
        let output = native(&binary, &workspace).args(args).output().unwrap();
        assert!(output.status.success(), "{}", common::combined(&output));
        serde_json::from_slice::<Value>(&output.stdout).unwrap()
    };
    let receipt_path = workspace.join("edit-receipt.json");
    common::write_json(&receipt_path, &derived);
    let checked = cli(&[
        "check",
        receipt_path.to_str().unwrap(),
        "--store",
        task["store"].as_str().unwrap(),
        "--json",
    ]);
    assert_eq!(checked["ok"], true, "{checked}");
    cli(&["agent", "create", request.to_str().unwrap(), "--json"]);
    let advanced = cli(&["agent", "run", next, "--json"]);
    assert_eq!(advanced["status"], "completed", "{advanced}");
    let grandchild = cli(&["agent", "result", next, "edit", "--value"]);
    let child_address = cli(&["agent", "result", next, "address", "--value"]);
    assert_eq!(grandchild["parent"], derived["model"]);
    assert_ne!(grandchild["model"], derived["model"]);
    assert_eq!(grandchild["target"], child_address);
    assert_eq!(child_address["model"], derived["model"]);
    assert_eq!(child_address["tensor"]["digest"], derived["edit"]["after"]);
    let remeasured = cli(&["agent", "result", next, "compare", "--value"]);
    assert_eq!(remeasured["reference"], parent);
    assert_eq!(remeasured["provenance"]["model"], grandchild["model"]);
    assert_eq!(
        remeasured["value"][0]["baseline"],
        comparison["value"][0]["baseline"]
    );
}

#[test]
fn agent_compares_opposing_model_edits_on_two_step_trajectories() {
    let temp = FixtureDir(common::temp_dir("causal-program"));
    let workspace = temp.0.join("isolated").join("home");
    fs::create_dir_all(&workspace).unwrap();
    let binary = workspace.join(if cfg!(windows) { "atlas.exe" } else { "atlas" });
    if fs::hard_link(env!("CARGO_BIN_EXE_atlas"), &binary).is_err() {
        fs::copy(env!("CARGO_BIN_EXE_atlas"), &binary).unwrap();
    }
    let program: Value = serde_json::from_str(include_str!(
        "../../../fixtures/model_program/causal-task.json"
    ))
    .unwrap();
    let id = program["id"].as_str().unwrap();
    let mut agent = Client::start(&binary, &workspace);
    assert_eq!(
        agent.tool("atlas_environment", json!({}))["worker_entry"],
        Value::Null
    );
    agent.tool("atlas_task", json!({"action":"create", "request":program}));
    agent.tool("atlas_task", json!({"action":"run", "id":id}));
    let task = await_task(&mut agent, id);
    let read = |agent: &mut Client, step: &str| {
        agent.tool(
            "atlas_task",
            json!({"action":"result", "id":id, "step":step, "part":"value"}),
        )["output"]
            .clone()
    };
    let address = read(&mut agent, "address");
    assert_eq!(address["model"], read(&mut agent, "base"));
    for edit in ["positive", "negative"] {
        assert_eq!(read(&mut agent, edit)["target"], address);
    }
    let positive = read(&mut agent, "positive-score");
    let negative = read(&mut agent, "negative-score");
    let mass = |report: &Value, row: usize, side: &str| {
        report["value"][row][side]["accepted_mass"]
            .as_f64()
            .unwrap()
    };
    assert!((mass(&positive, 0, "baseline") - 0.0305874834179086).abs() < 1e-12);
    assert!((mass(&positive, 1, "baseline") - 0.3890601275439235).abs() < 1e-12);
    assert!((mass(&positive, 0, "observed") - mass(&positive, 0, "baseline")).abs() < 0.0002);
    assert!(mass(&positive, 1, "observed") - mass(&positive, 1, "baseline") > 0.04);
    assert!(mass(&negative, 1, "baseline") - mass(&negative, 1, "observed") > 0.04);
    assert_eq!(positive["reference"], negative["reference"]);
    assert_eq!(positive["provenance"]["forward_passes"], 4);
    assert_eq!(positive["provenance"]["baseline_forward_passes"], 4);
    let paths = positive["value"][1]["observed"]["continuations"]
        .as_array()
        .unwrap();
    let conditional_sum = paths
        .iter()
        .map(|path| path["conditional_on_acceptance"].as_f64().unwrap())
        .sum::<f64>();
    assert!((conditional_sum - 1.0).abs() < 1e-12);

    // A caller can select using the measured gain, then pass the chosen child as a version.
    let (winner, step_id) = [(&positive, "positive"), (&negative, "negative")]
        .into_iter()
        .filter(|(result, _)| {
            (mass(result, 0, "observed") - mass(result, 0, "baseline")).abs() < 0.0002
        })
        .max_by(|(a, _), (b, _)| mass(a, 1, "observed").total_cmp(&mass(b, 1, "observed")))
        .unwrap();
    let step = task["steps"]
        .as_array()
        .unwrap()
        .iter()
        .find(|step| step["id"] == step_id)
        .unwrap();
    let carried_model = json!({"kind":"extract","source":step["attempts"][0]["binding"],
        "pointer":"/model", "schema":"atlas.model_ref/1"
    });
    assert_eq!(
        read(&mut agent, step_id)["model"],
        winner["provenance"]["model"]
    );
    agent.finish();
    let mut next = Client::start(&binary, &workspace);
    let version = next.tool(
        "atlas_invoke",
        json!({"invocation":{"operation":"model.inspect", "inputs":{"model":carried_model}}}),
    );
    assert_eq!(version["output"]["value"]["parent"], positive["reference"]);
    assert_eq!(version["output"]["value"]["edit"]["within_tolerance"], true);
    next.finish();
}
