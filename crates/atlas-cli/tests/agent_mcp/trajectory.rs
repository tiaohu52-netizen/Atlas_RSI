//! 轨迹接力：原生编辑把测量过的模型交给下一位 agent，两段轨迹可对比。

use super::*;

#[test]
fn native_edit_trajectory_hands_a_measured_model_to_the_next_agent() {
    let temp = FixtureDir(common::temp_dir("model-program"));
    let workspace = temp.0.join("isolated").join("home");
    fs::create_dir_all(&workspace).unwrap();
    let binary = surface_binary(&workspace);
    let program: Value = serde_json::from_str(include_str!(
        "../../../../fixtures/model_program/bf16-task.json"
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
    let binary = surface_binary(&workspace);
    let program: Value = serde_json::from_str(include_str!(
        "../../../../fixtures/model_program/causal-task.json"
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
