//! 结构涌现的端到端实证：真实执行回执 → 闭包 → 结晶 → 用户注册 → 重新规划与执行。
//!
//! 这条链是 `DESIGN_CAPABILITY_ACTIVATION_20261109.md` 的 P2 验收项，本测试用唯一 `atlas`
//! 二进制跑完整回路，并断言：
//! 1. 支持度只能来自 `atlas.shared_plan_receipt/1`（真实执行），伪造回执被 `atlas check` 拒绝；
//! 2. 结晶提案带 typed_output，因此注册后才成为目标 schema 的生产者；
//! 3. 注册（`ATLAS_COMPOSITIONS`，用户裁定）后 planner 能选中该组合，闭包把它算进可达面，
//!    经组合执行的结果与原子路径逐值相等，且 step 收据仍在 provenance 里。

use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::Command;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        use std::time::{SystemTime, UNIX_EPOCH};
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("atlas-loop-{tag}-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("tempdir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn atlas_bin() -> PathBuf {
    if let Ok(path) = std::env::var("ATLAS_BIN") {
        return PathBuf::from(path);
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|path| path.parent())
        .expect("workspace root");
    root.join("target/debug/atlas")
}

/// Run one `atlas` command and return `(succeeded, stdout json)` without asserting.
/// A failing check is a legitimate answer, so negative cases use this directly.
fn atlas_status(dir: &Path, args: &[&str]) -> (bool, Value) {
    let output = Command::new(atlas_bin())
        .args(args)
        .current_dir(dir)
        .env_remove("ATLAS_COMPOSITIONS")
        .output()
        .expect("atlas");
    let text = String::from_utf8_lossy(&output.stdout).to_string();
    let value = serde_json::from_str(&text).unwrap_or(Value::Null);
    (output.status.success(), value)
}

/// Run one `atlas` command; stdout/stderr are surfaced on failure.
fn atlas(dir: &Path, args: &[&str], compositions: Option<&Path>) -> Value {
    let mut command = Command::new(atlas_bin());
    command.args(args).current_dir(dir);
    if let Some(path) = compositions {
        command.env("ATLAS_COMPOSITIONS", path);
    } else {
        command.env_remove("ATLAS_COMPOSITIONS");
    }
    let output = command.output().expect("atlas binary is built");
    assert!(
        output.status.success(),
        "atlas {args:?} failed:\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8_lossy(&output.stdout).to_string();
    if text.trim().is_empty() {
        return Value::Null;
    }
    serde_json::from_str(&text).unwrap_or(Value::Null)
}

fn read(path: &Path) -> Value {
    let text = std::fs::read_to_string(path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    serde_json::from_str(&text).expect("artifact is json")
}

fn write(path: &Path, value: &Value) {
    std::fs::write(path, serde_json::to_vec_pretty(value).expect("serializes")).expect("write");
}

/// The single concrete path this loop exercises: `atlas.value.json/1 → check.artifact → atlas.check_report/1`.
const INPUT: &str = "atlas.value.json/1";
const TARGET: &str = "atlas.check_report/1";

#[test]
fn receipts_crystallize_register_and_the_composition_reenters_the_planner() {
    let temp = TempDir::new("loop");
    let dir = temp.path();
    let defs = dir.join("defs");
    std::fs::create_dir_all(&defs).expect("defs dir");

    // 1. Two real executions of the same structural path, each recorded as a receipt.
    let plan = dir.join("plan.json");
    atlas(dir, &["capability", "plan", "--from", INPUT, "--to", TARGET, "--out", plan.to_str().unwrap()], None);
    let direct_nodes: Vec<String> = read(&plan)["nodes"]
        .as_array()
        .expect("plan nodes")
        .iter()
        .map(|node| node["operation"].as_str().expect("operation").to_string())
        .collect();
    assert_eq!(direct_nodes, vec!["check.artifact".to_string()]);

    let mut receipts = Vec::new();
    let mut direct_output = Value::Null;
    for (index, probe) in [("one", "first"), ("two", "second")] {
        let inputs = dir.join(format!("inputs-{index}.json"));
        write(&inputs, &json!({INPUT: {"probe": probe}}));
        let run = dir.join(format!("run-{index}.json"));
        let receipt = dir.join(format!("receipt-{index}.json"));
        atlas(
            dir,
            &[
                "capability", "run",
                "--plan", plan.to_str().unwrap(),
                "--inputs", inputs.to_str().unwrap(),
                "--conditions", &format!("probe={probe}"),
                "--receipt", receipt.to_str().unwrap(),
                "--out", run.to_str().unwrap(),
            ],
            None,
        );
        if index == "one" {
            direct_output = read(&run)["steps"]["n1"]["output"]["value"].clone();
        }
        assert_eq!(read(&receipt)["schema"], json!("atlas.shared_plan_receipt/1"));
        // Every receipt is its own checkable artifact.
        assert_eq!(
            atlas(dir, &["check", receipt.to_str().unwrap(), "--json"], None)["ok"],
            json!(true)
        );
        receipts.push(receipt);
    }

    // 2. Crystallize: support comes from the two recorded runs only.
    let receipt_list = receipts
        .iter()
        .map(|path| path.to_str().unwrap().to_string())
        .collect::<Vec<_>>()
        .join(",");
    let crystal = dir.join("crystal.json");
    atlas(
        dir,
        &[
            "capability", "crystallize",
            "--receipt", &receipt_list,
            "--threshold", "2",
            "--out", crystal.to_str().unwrap(),
        ],
        None,
    );
    let crystal_value = read(&crystal);
    let candidates = crystal_value["candidates"].as_array().expect("candidates");
    assert_eq!(candidates.len(), 1, "{crystal_value}");
    let candidate = &candidates[0];
    assert_eq!(candidate["count"], json!(2));
    assert_eq!(
        candidate["conditioned"].as_array().expect("conditioned").len(),
        1,
        "两次执行声明了不同 probe，必须条件化而不是被吸收"
    );
    let composition = candidate["composition"].clone();
    let composition_id = composition["id"].as_str().expect("id").to_string();
    assert_eq!(
        composition["typed_output"]["schema"],
        json!(TARGET),
        "结晶必须声明类型化输出，否则注册后 planner 看不见它"
    );
    assert_eq!(
        atlas(dir, &["check", crystal.to_str().unwrap(), "--json"], None)["ok"],
        json!(true)
    );

    // 3. User adjudication: the normalized definition is written into ATLAS_COMPOSITIONS.
    let raw_definition = dir.join("definition.json");
    write(&raw_definition, &composition);
    let registered = defs.join("crystal.json");
    atlas(
        dir,
        &[
            "component", "define", raw_definition.to_str().unwrap(),
            "--out", registered.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(read(&registered)["typed_output"]["schema"], json!(TARGET));

    // 4. The registered composition is now a producer the planner can select.
    let preferred = dir.join("plan-via-crystal.json");
    atlas(
        dir,
        &[
            "capability", "plan", "--from", INPUT, "--to", TARGET,
            "--prefer", &composition_id,
            "--out", preferred.to_str().unwrap(),
        ],
        Some(&defs),
    );
    let chosen: Vec<String> = read(&preferred)["nodes"]
        .as_array()
        .expect("nodes")
        .iter()
        .map(|node| node["operation"].as_str().expect("operation").to_string())
        .collect();
    assert_eq!(chosen, vec![composition_id.clone()], "planner 应经组合路径求解目标 schema");

    // 5. Closure sees the same surface, including the approved composition.
    let closure = dir.join("closure.json");
    atlas(
        dir,
        &[
            "capability", "closure", "--available", INPUT,
            "--depth", "3", "--max-nodes", "64",
            "--out", closure.to_str().unwrap(),
        ],
        Some(&defs),
    );
    let closure_value = read(&closure);
    assert_eq!(closure_value["request"]["operations"].as_array().expect("surface").len() > 0, true);
    assert_eq!(
        closure_value["meta"]["approved_compositions"],
        json!([composition_id.clone()]),
        "闭包产物必须记下用的是哪份已批准组合面"
    );
    let reachable: Vec<&str> = closure_value["reachable"]
        .as_array()
        .expect("reachable")
        .iter()
        .map(|entry| entry["schema"].as_str().expect("schema"))
        .collect();
    assert!(reachable.contains(&TARGET), "{reachable:?}");
    assert_eq!(
        atlas(dir, &["check", closure.to_str().unwrap(), "--json"], Some(&defs))["ok"],
        json!(true)
    );

    // 6. Executing through the composition yields the same value, receipts kept.
    let via_crystal = dir.join("run-via-crystal.json");
    let crystal_inputs = dir.join("inputs-crystal.json");
    write(&crystal_inputs, &json!({INPUT: {"probe": "first"}}));
    atlas(
        dir,
        &[
            "capability", "run",
            "--plan", preferred.to_str().unwrap(),
            "--inputs", crystal_inputs.to_str().unwrap(),
            "--out", via_crystal.to_str().unwrap(),
        ],
        Some(&defs),
    );
    let run_value = read(&via_crystal);
    assert_eq!(run_value["complete"], json!(true), "{run_value}");
    let step = &run_value["steps"]["n1"];
    assert_eq!(step["operation"], json!(composition_id));
    assert_eq!(step["status"], json!("ready"));
    assert_eq!(step["output"]["value"], direct_output, "组合路径必须与原子路径给出同一个值");
    assert!(
        step["provenance"]["steps"].is_array(),
        "类型化输出不能吞掉逐步收据"
    );
}

#[test]
fn a_forged_receipt_is_refused_by_check_and_gives_no_support() {
    let temp = TempDir::new("forged");
    let dir = temp.path();
    let plan = dir.join("plan.json");
    atlas(dir, &["capability", "plan", "--from", INPUT, "--to", TARGET, "--out", plan.to_str().unwrap()], None);
    let inputs = dir.join("inputs.json");
    write(&inputs, &json!({INPUT: {"probe": "x"}}));
    let run = dir.join("run.json");
    let receipt = dir.join("receipt.json");
    atlas(
        dir,
        &[
            "capability", "run",
            "--plan", plan.to_str().unwrap(),
            "--inputs", inputs.to_str().unwrap(),
            "--receipt", receipt.to_str().unwrap(),
            "--out", run.to_str().unwrap(),
        ],
        None,
    );

    // Hand-edit the receipt: drop the cell the run actually produced.
    let mut forged = read(&receipt);
    forged["result"]["steps"]
        .as_object_mut()
        .expect("steps")
        .remove("n1");
    let forged_path = dir.join("forged.json");
    write(&forged_path, &forged);
    let (ok, report) = atlas_status(dir, &["check", forged_path.to_str().unwrap(), "--json"]);
    assert_eq!(report["ok"], json!(false), "回执丢了 cell 必须被闸拒绝");
    assert!(!ok, "闸不通过时命令必须非零退出");
    let details = serde_json::to_string(&report["checks"]).expect("checks");
    assert!(details.contains("没有记录节点 `n1`"), "{details}");

    // Two receipts, one of them a copy claiming a different contract: no support, named in meta.
    let mut alien = read(&receipt);
    alien["schema"] = json!("atlas.shared_plan_receipt/0");
    let alien_path = dir.join("alien.json");
    write(&alien_path, &alien);
    let crystal = dir.join("crystal.json");
    let list = format!("{},{}", receipt.display(), alien_path.display());
    atlas(
        dir,
        &[
            "capability", "crystallize", "--receipt", &list,
            "--threshold", "2",
            "--out", crystal.to_str().unwrap(),
        ],
        None,
    );
    let crystal_value = read(&crystal);
    assert!(
        crystal_value["candidates"].as_array().expect("candidates").is_empty(),
        "非法回执不得计入支持度"
    );
    assert_eq!(
        crystal_value["meta"]["rejected_receipts"]
            .as_array()
            .expect("rejected")
            .len(),
        1
    );
}

#[test]
fn closure_reports_its_budget_instead_of_pretending_completeness() {
    let temp = TempDir::new("budget");
    let dir = temp.path();
    let closure = dir.join("closure.json");
    atlas(
        dir,
        &[
            "capability", "closure", "--available", INPUT,
            "--depth", "1", "--max-nodes", "1",
            "--out", closure.to_str().unwrap(),
        ],
        None,
    );
    let value = read(&closure);
    assert_eq!(value["truncated"], json!(true));
    assert!(
        !value["frontier"].as_array().expect("frontier").is_empty(),
        "截断必须留下具名 frontier，而不是静默少算"
    );
    assert_eq!(
        atlas(dir, &["check", closure.to_str().unwrap(), "--json"], None)["ok"],
        json!(true)
    );
}

#[test]
fn basis_names_the_taps_it_cannot_cover() {
    let temp = TempDir::new("basis");
    let dir = temp.path();
    let basis = dir.join("basis.json");
    atlas(
        dir,
        &[
            "capability", "basis",
            "--candidates", INPUT,
            "--targets", TARGET,
            "--exact-limit", "8",
            "--out", basis.to_str().unwrap(),
        ],
        None,
    );
    let value = read(&basis);
    assert_eq!(value["schema"], json!("atlas.measurement_basis/1"));
    assert_eq!(value["required_l1"].as_array().expect("l1").contains(&json!(INPUT)), true);
    assert_eq!(value["covered_q"].as_array().expect("covered").contains(&json!(TARGET)), true);
    assert!(value["complete"].as_bool().expect("complete"));
    assert_eq!(
        atlas(dir, &["check", basis.to_str().unwrap(), "--json"], None)["ok"],
        json!(true)
    );

    // An unmeasurable want stays a named gap, not a silent zero.
    let impossible = dir.join("basis-gap.json");
    let output = Command::new(atlas_bin())
        .args([
            "capability", "basis",
            "--candidates", INPUT,
            "--targets", "atlas.does_not_exist/1",
            "--exact-limit", "8",
            "--out", impossible.to_str().unwrap(),
        ])
        .current_dir(dir)
        .env_remove("ATLAS_COMPOSITIONS")
        .output()
        .expect("atlas");
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let gap = read(&impossible);
    assert_eq!(gap["complete"], json!(false));
    assert_eq!(gap["uncovered_q"][0]["schema"], json!("atlas.does_not_exist/1"));
    assert!(gap["uncovered_q"][0]["reason"].as_str().expect("reason").len() > 0);
}
