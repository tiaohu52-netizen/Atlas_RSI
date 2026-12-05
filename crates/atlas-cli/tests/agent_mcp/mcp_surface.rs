//! MCP 面本身：schema 拆分、guide/doctor/focus 工具、task action 仍可调用。

use super::*;

#[test]
fn mcp_surface_splits_the_task_schema_and_keeps_atlas_task_usable() {
    let temp = FixtureDir(common::temp_dir("agent-mcp-surface"));
    let workspace = temp.0.join("isolated").join("home");
    fs::create_dir_all(&workspace).unwrap();
    let binary = surface_binary(&workspace);
    let mut client = Client::start(&binary, &workspace);
    let init = client.request(
        "initialize",
        json!({
            "protocolVersion": "2025-11-25",
            "capabilities": {},
            "clientInfo": {"name": "surface-test", "version": "1"}
        }),
    );
    let instructions = init["instructions"].as_str().unwrap().to_string();
    assert!(instructions.contains("atlas_doctor"), "{instructions}");
    assert!(instructions.contains("goals"), "{instructions}");
    assert!(instructions.contains("NLL"), "{instructions}");
    assert!(instructions.contains("undetermined"), "{instructions}");
    assert!(
        instructions.len() <= 2500,
        "the instructions must stay readable: {} bytes",
        instructions.len()
    );

    let listing = client.request("tools/list", json!({}));
    let tools = listing["tools"].as_array().unwrap();
    for name in [
        "atlas_task",
        "atlas_guide",
        "atlas_doctor",
        "atlas_focus",
        "atlas_narrate",
        "atlas_research",
        "atlas_pipeline",
        "atlas_evolve",
    ] {
        assert!(tools.iter().any(|tool| tool["name"] == name), "{name} missing");
    }
    let schema = |name: &str| -> Value {
        tools
            .iter()
            .find(|tool| tool["name"] == name)
            .unwrap()["inputSchema"]
            .clone()
    };

    // Every client pays for the whole tool surface when it connects.
    let mut total = 0usize;
    for tool in tools {
        let bytes = serde_json::to_vec(&tool["inputSchema"]).unwrap().len();
        total += bytes;
        println!("schema bytes {} {}", tool["name"], bytes);
    }
    let task_bytes = serde_json::to_vec(&schema("atlas_task")).unwrap().len();
    assert!(task_bytes <= 2000, "the atlas_task schema is {task_bytes} bytes");
    assert!(total <= 40000, "the tool schemas total {total} bytes");

    // The envelope keeps every action name.
    let task_schema = schema("atlas_task");
    let actions: Vec<&str> = task_schema["properties"]["action"]["enum"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_str().unwrap())
        .collect();
    for action in [
        "research", "evolve", "validate", "create", "queue", "run", "pause", "resume", "retry",
        "show", "list", "result",
    ] {
        assert!(actions.contains(&action), "{actions:?}");
    }

    // The full contract is not lost: it is one call away.
    let contract = client.tool(
        "atlas_schema",
        json!({"schema": "atlas.agent_task_request/1"}),
    );
    assert_eq!(contract["kind"], "atlas.agent_task_request/1");
    assert!(
        contract["definition"]["properties"]["steps"].is_object(),
        "{contract}"
    );
    client.finish();
}

#[test]
fn guide_doctor_focus_and_the_split_tools_answer_over_mcp() {
    let temp = FixtureDir(common::temp_dir("agent-mcp-split"));
    let workspace = temp.0.join("isolated").join("home");
    fs::create_dir_all(&workspace).unwrap();
    let binary = surface_binary(&workspace);
    let mut client = Client::start(&binary, &workspace);

    let guide = client.tool("atlas_guide", json!({}));
    let rules = guide["reliability_rules"].as_array().unwrap();
    assert!(rules
        .iter()
        .any(|rule| rule.as_str().unwrap().contains("atlas_doctor")));
    assert!(rules.iter().any(|rule| rule.as_str().unwrap().contains("NLL")));
    assert!(rules
        .iter()
        .any(|rule| rule.as_str().unwrap().contains("undetermined")));
    assert!(guide["routes"].as_array().unwrap().len() >= 5);

    let doctor = client.tool("atlas_doctor", json!({}));
    let checks = doctor["checks"].as_array().unwrap();
    assert!(checks.len() >= 6, "{doctor}");
    for name in [
        "worker",
        "python",
        "backends",
        "worker_operations",
        "catalog",
        "ports",
    ] {
        assert!(checks.iter().any(|check| check["name"] == name), "{doctor}");
    }
    // A missing worker stays a label; it is never folded into a boolean.
    let worker = checks
        .iter()
        .find(|check| check["name"] == "worker")
        .unwrap();
    assert!(
        matches!(worker["status"].as_str(), Some("ok" | "missing")),
        "{doctor}"
    );
    assert!(worker.get("ok").is_none(), "{doctor}");

    let focus = client.tool("atlas_focus", json!({}));
    assert!(focus["path"].is_string(), "{focus}");
    assert!(
        focus["current"].is_null() || focus["current"].is_object(),
        "{focus}"
    );

    // atlas_pipeline keeps the task behaviour of atlas_task.
    let request = json!({
        "schema": "atlas.agent_task_request/1",
        "id": "pipeline-only",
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
    let report = client.tool(
        "atlas_pipeline",
        json!({"action": "validate", "request": request}),
    );
    assert_eq!(report["valid"], false);
    assert!(report["issues"]
        .as_array()
        .unwrap()
        .iter()
        .any(|issue| issue["code"] == "missing_input"));
    let listed = client.tool("atlas_pipeline", json!({"action": "list"}));
    assert!(listed["tasks"].is_array(), "{listed}");

    // atlas_research refuses the program shape and points at atlas_pipeline.
    let refused = client.request(
        "tools/call",
        json!({"name": "atlas_research", "arguments": {"action": "research", "steps": []}}),
    );
    assert_eq!(refused["isError"], true, "{refused}");
    let message = refused["content"][0]["text"].as_str().unwrap();
    assert!(message.contains("atlas_pipeline"), "{message}");
    client.finish();
}

#[test]
fn every_atlas_task_action_is_still_callable() {
    let temp = FixtureDir(common::temp_dir("agent-mcp-actions"));
    let workspace = temp.0.join("isolated").join("home");
    fs::create_dir_all(&workspace).unwrap();
    let binary = surface_binary(&workspace);
    let mut client = Client::start(&binary, &workspace);

    // list needs no argument at all.
    let listed = client.tool("atlas_task", json!({"action": "list"}));
    assert!(listed["tasks"].is_array(), "{listed}");

    // Every other action is still recognized: the failure names the action, the
    // required fields, one legal example and the contract.
    for action in [
        "research", "evolve", "validate", "create", "queue", "run", "pause", "resume", "retry",
        "show", "result",
    ] {
        let message = client.tool_error("atlas_task", json!({"action": action}));
        assert!(
            message.contains(&format!("action={action}")),
            "{action}: {message}"
        );
        assert!(message.contains("必填字段"), "{action}: {message}");
        assert!(message.contains("最小合法样例"), "{action}: {message}");
        assert!(message.contains("atlas_schema"), "{action}: {message}");
    }
    client.finish();
}
