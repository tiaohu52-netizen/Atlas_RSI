mod common;

use common::{atlas, combined, temp_dir};
use serde_json::Value;

#[test]
fn capability_graph_is_a_checked_artifact() {
    let dir = temp_dir("capability");
    let path = dir.join("graph.json");
    let path_arg = path.to_string_lossy().into_owned();
    let output = atlas(&["capability", "graph", "--json", "--out", &path_arg]);
    assert!(output.status.success(), "{}", combined(&output));
    let graph: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    assert_eq!(graph["schema"], "atlas.capability_graph/1");
    assert!(graph["nodes"].as_array().unwrap().len() > 50);
    assert!(graph["edges"].as_array().unwrap().len() > 50);
    assert!(graph["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .any(|node| node["id"] == "operation:envelope.assess"));
    assert!(graph["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .any(|node| node["id"] == "backend:region-stats"));
    for operation in [
        "operation:process.unit_evaluate",
        "operation:process.function_candidates",
        "operation:process.obligation_status",
    ] {
        assert!(graph["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .any(|node| node["id"] == operation));
    }
    assert!(graph["edges"]
        .as_array()
        .unwrap()
        .iter()
        .any(|edge| edge["from"] == "backend:region-stats"
            && edge["to"] == "quantity:tensor.region_stats"
            && edge["relation"] == "provides"));

    let check = atlas(&["check", &path_arg, "--json"]);
    assert!(check.status.success(), "{}", combined(&check));
    let report: Value = serde_json::from_slice(&check.stdout).unwrap();
    assert_eq!(report["ok"], true);
}

#[test]
fn capability_explain_route_and_impact_are_real_queries() {
    let explained = atlas(&[
        "capability",
        "explain",
        "schema:atlas.evidence_assessment/1",
        "--json",
    ]);
    assert!(explained.status.success(), "{}", combined(&explained));
    let explain: Value = serde_json::from_slice(&explained.stdout).unwrap();
    assert!(explain["incoming"]
        .as_array()
        .unwrap()
        .iter()
        .any(|edge| edge["from"] == "operation:envelope.assess"));

    let short = atlas(&["capability", "explain", "envelope.assess", "--json"]);
    assert!(short.status.success(), "{}", combined(&short));
    let short: Value = serde_json::from_slice(&short.stdout).unwrap();
    assert_eq!(short["node"]["id"], "operation:envelope.assess");

    let route = atlas(&[
        "capability",
        "route",
        "--from",
        "atlas.tokens.coverage_input/1",
        "--to",
        "atlas.tokens.coverage/1",
        "--json",
    ]);
    assert!(route.status.success(), "{}", combined(&route));
    let route: Value = serde_json::from_slice(&route.stdout).unwrap();
    assert_eq!(route["reachable"], true);
    assert!(route["routes"]
        .as_array()
        .unwrap()
        .iter()
        .any(|path| path.as_array().unwrap().iter().any(|op| op == "tokens.coverage")));

    let missing = atlas(&[
        "capability",
        "route",
        "--from",
        "atlas.tokens.coverage_input/1",
        "--to",
        "atlas.no_such_schema/1",
        "--json",
    ]);
    assert!(missing.status.success());
    let missing: Value = serde_json::from_slice(&missing.stdout).unwrap();
    assert_eq!(missing["reachable"], false);
    assert!(missing["missing"].as_str().unwrap().contains("没有"));

    let impact = atlas(&["capability", "impact", "--remove", "envelope", "--json"]);
    assert!(impact.status.success(), "{}", combined(&impact));
    let impact: Value = serde_json::from_slice(&impact.stdout).unwrap();
    let removed: Vec<&str> = impact["removed_operations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item.as_str().unwrap())
        .collect();
    assert!(removed.contains(&"envelope.assess"));
    assert!(impact["lost_output_schemas"]
        .as_array()
        .unwrap()
        .iter()
        .any(|schema| schema == "atlas.evidence_assessment/1"));
}

#[test]
fn capability_plan_cache_persists_and_hits() {
    let dir = temp_dir("plan_cache");
    let cache = dir.join("cache.json");
    let cache_arg = cache.to_string_lossy().into_owned();
    let first_out = dir.join("plan1.json");
    let first_arg = first_out.to_string_lossy().into_owned();
    let second_out = dir.join("plan2.json");
    let second_arg = second_out.to_string_lossy().into_owned();
    for out in [&first_arg, &second_arg] {
        let output = atlas(&[
            "capability",
            "plan",
            "--from",
            "atlas.value.json/1",
            "--to",
            "atlas.check_report/1",
            "--cache",
            &cache_arg,
            "--out",
            out,
        ]);
        assert!(output.status.success(), "{}", combined(&output));
    }
    let snapshot: Value = serde_json::from_slice(&std::fs::read(&cache).unwrap()).unwrap();
    assert_eq!(snapshot["schema"], "atlas.plan_cache/1");
    assert_eq!(snapshot["misses"], 1);
    assert_eq!(snapshot["hits"], 1);
    assert_eq!(snapshot["entries"].as_object().unwrap().len(), 1);
    let first: Value = serde_json::from_slice(&std::fs::read(&first_out).unwrap()).unwrap();
    let second: Value = serde_json::from_slice(&std::fs::read(&second_out).unwrap()).unwrap();
    assert_eq!(first, second);
}
