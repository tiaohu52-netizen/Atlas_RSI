//! 任务生命周期：独立二进制也能解题，参数程序校验没有副作用。

use super::*;

#[test]
fn standalone_atlas_exposes_tools_and_solves_a_typed_task_without_a_host() {
    let temp = FixtureDir(common::temp_dir("agent-mcp"));
    let workspace = temp.0.join("isolated").join("home");
    fs::create_dir_all(&workspace).unwrap();
    let binary = surface_binary(&workspace);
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
    let binary = surface_binary(&workspace);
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
