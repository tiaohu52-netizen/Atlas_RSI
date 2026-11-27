//! `atlas check` 对耦合产物的端到端闸：真实 `prescribe` 产物 + 手改证书。
//!
//! 这里不重算求解器，只证明三件事：
//! 1. `atlas prescribe coupling` / `coupling-route` 产出的 problem / solution /
//!    maps / route 都能被语义层复核并通过；
//! 2. 手改 solution 证书里的见证后，`atlas check` 退出 1 并报出规则名；
//! 3. 手改 route 证书后同样被拦下。

mod common;

use common::{atlas, combined, temp_dir, write_json};

use std::path::Path;

use serde_json::{json, Value};

fn problem() -> Value {
    json!({
        "schema": "atlas.coupling_problem/1",
        "created_at": "2026-10-23T00:00:00+08:00",
        "model": {
            "id": "joint:test",
            "small": "test-small",
            "big": "test-big",
            "skeleton": "zero_bridge",
            "small_hidden": 8,
            "big_hidden": 8
        },
        "corpus": {
            "id": "test-corpus",
            "split": "train",
            "positions": 128,
            "seq_len": 8,
            "batches": 2
        },
        "objectives": [
            {"id": "target", "label": "目标", "role": "objective"},
            {"id": "response", "label": "响应", "role": "diagnostic"}
        ],
        "constraints": [],
        "blocks": [
            {"id": "same", "lags": [0], "description": "同位置"}
        ],
        "ridge": {"lambda_rel": 0.01},
        "rank": {"budget": 2, "gain_rule": 1.0},
        "null": {"permutations": 8, "seed": 7},
        "sites": [{
            "small_layer": 0,
            "big_tap": 0,
            "blocks": [{
                "block": "same",
                "dim_b": 2,
                "dim_g": 2,
                "b_rms": 1.0,
                "h_rms": 1.0,
                "b_energy_frac": 1.0,
                "cov_bb": [[1.0, 0.0], [0.0, 1.0]],
                "objectives": [{
                    "id": "target",
                    "cov_bd": [[1.0, 0.0], [0.0, 0.5]],
                    "d_norm2": 1.25,
                    "d_energy_frac": 1.0,
                    "gain_measured": 1.25 / 1.01,
                    "null_gain": [0.0008, 0.0011, 0.0009, 0.0012, 0.0007, 0.0010, 0.0013, 0.0006]
                }],
                "constraints": [],
                "positions": 128
            }]
        }]
    })
}

fn prescribe(dir: &Path) -> (String, String) {
    let problem_path = dir.join("problem.json");
    let solution_path = dir.join("solution.json");
    let maps_path = dir.join("maps.json");
    write_json(&problem_path, &problem());
    let output = atlas(&[
        "prescribe",
        "coupling",
        "--problem",
        problem_path.to_str().unwrap(),
        "--out",
        solution_path.to_str().unwrap(),
        "--maps-out",
        maps_path.to_str().unwrap(),
    ]);
    assert!(output.status.success(), "{}", combined(&output));
    (
        solution_path.to_str().unwrap().to_string(),
        maps_path.to_str().unwrap().to_string(),
    )
}

fn stdout(output: &std::process::Output) -> String {
    String::from_utf8_lossy(&output.stdout).to_string()
}

#[test]
fn legal_coupling_artifacts_pass_atlas_check() {
    let dir = temp_dir("coupling-legal");
    let problem_path = dir.join("problem.json");
    write_json(&problem_path, &problem());
    for path in [problem_path.to_str().unwrap()] {
        let checked = atlas(&["check", path]);
        assert!(checked.status.success(), "{}", combined(&checked));
        let text = stdout(&checked);
        assert!(
            text.contains("lint:coupling.problem_semantic_contract"),
            "{text}"
        );
    }

    let (solution, maps) = prescribe(&dir);
    let checked = atlas(&["check", &solution]);
    assert!(checked.status.success(), "{}", combined(&checked));
    let text = stdout(&checked);
    assert!(text.contains("lint:coupling.semantic_contract"), "{text}");
    assert!(text.contains("产物种类 coupling_solution"), "{text}");

    let checked = atlas(&["check", &maps]);
    assert!(checked.status.success(), "{}", combined(&checked));
    assert!(stdout(&checked).contains("lint:coupling.maps_semantic_contract"));

    let route_path = dir.join("route.json");
    let routed = atlas(&[
        "prescribe",
        "coupling-route",
        "--solution",
        &solution,
        "--out",
        route_path.to_str().unwrap(),
    ]);
    assert!(routed.status.success(), "{}", combined(&routed));
    let checked = atlas(&["check", route_path.to_str().unwrap()]);
    assert!(checked.status.success(), "{}", combined(&checked));
    let text = stdout(&checked);
    assert!(
        text.contains("lint:coupling.route_semantic_contract"),
        "{text}"
    );
    assert!(text.contains("产物种类 coupling_route"), "{text}");
}

#[test]
fn hand_edited_solution_certificate_exits_one_with_the_rule_name() {
    let dir = temp_dir("coupling-bad-cert");
    let (solution, _) = prescribe(&dir);
    let mut artifact: Value =
        serde_json::from_str(&std::fs::read_to_string(&solution).unwrap()).unwrap();
    // 证书见证指向一个不存在的格点：schema 仍然合法，语义层必须发现。
    artifact["certificate"]["witness"] = json!({
        "small_layer": 99,
        "big_tap": 0,
        "block": "same"
    });
    let edited = dir.join("solution_edited.json");
    write_json(&edited, &artifact);

    let checked = atlas(&["check", edited.to_str().unwrap()]);
    assert_eq!(
        checked.status.code(),
        Some(1),
        "手改证书必须让闸失败：{}",
        combined(&checked)
    );
    let text = stdout(&checked);
    assert!(
        text.contains("lint:coupling.semantic_contract"),
        "必须报出规则名：{text}"
    );
    assert!(text.contains("witness"), "必须指出证书见证：{text}");
}

#[test]
fn hand_edited_route_certificate_exits_one_with_the_rule_name() {
    let dir = temp_dir("coupling-bad-route");
    let (solution, _) = prescribe(&dir);
    let route_path = dir.join("route.json");
    let routed = atlas(&[
        "prescribe",
        "coupling-route",
        "--solution",
        &solution,
        "--out",
        route_path.to_str().unwrap(),
    ]);
    assert!(routed.status.success(), "{}", combined(&routed));

    let mut artifact: Value =
        serde_json::from_str(&std::fs::read_to_string(&route_path).unwrap()).unwrap();
    // 主路有交换点，却把证书改成“没有 solved 格点”。
    artifact["certificate"]["kind"] = json!("no_solved_site");
    artifact["certificate"]["witness"] = Value::Null;
    let edited = dir.join("route_edited.json");
    write_json(&edited, &artifact);

    let checked = atlas(&["check", edited.to_str().unwrap()]);
    assert_eq!(
        checked.status.code(),
        Some(1),
        "手改 route 证书必须让闸失败：{}",
        combined(&checked)
    );
    let text = stdout(&checked);
    assert!(
        text.contains("lint:coupling.route_semantic_contract"),
        "必须报出规则名：{text}"
    );
    assert!(text.contains("no_solved_site"), "必须指出证书种类：{text}");
}
