//! `atlas rsi` CLI 第一功能的集成测试：接线、复算自检、零加载、novelty、债务解决路径。

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::Value;

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "atlas-rsi-cli-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn atlas(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_atlas"))
            .current_dir(&self.0)
            .env_remove("ATLAS_COMPOSITIONS")
            .args(args)
            .output()
            .unwrap()
    }

    fn write(&self, name: &str, value: &Value) -> PathBuf {
        let path = self.0.join(name);
        fs::write(&path, serde_json::to_vec(value).unwrap()).unwrap();
        path
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn success(output: Output) -> Value {
    assert!(
        output.status.success(),
        "exit={:?}\n{}",
        output.status.code(),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn rsi_is_the_first_function_in_help() {
    let scratch = Scratch::new();
    let out = scratch.atlas(&["--help"]);
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    let rsi = text.find("atlas rsi").expect("帮助里应有 atlas rsi");
    let schema = text.find("atlas schema").expect("帮助里应有 atlas schema");
    assert!(rsi < schema, "RSI 必须是 CLI 第一功能（排在 schema 之前）");
}

#[test]
fn run_produces_a_report_that_replays_clean() {
    let scratch = Scratch::new();
    let report = success(scratch.atlas(&[
        "rsi", "run", "--seed", "7", "--difficulty", "3", "--rounds", "2", "--candidates", "4",
        "--train", "12", "--dev", "16", "--sealed", "16",
    ]));
    assert_eq!(report["schema"], "atlas.rsi_report/1");
    assert!(report["c1"]["established"].is_boolean());
    assert!(report["c4"]["established"].is_boolean());
    assert!(report["c5"]["compounded"].is_boolean());
    assert!(report["main"]["sealed_best"].is_number());

    let path = scratch.write("report.json", &report);
    let verdict = success(scratch.atlas(&["rsi", "report", path.to_str().unwrap()]));
    assert_eq!(verdict["ok"], true);
    assert_eq!(verdict["violations"].as_array().unwrap().len(), 0);
}

#[test]
fn report_rejects_a_tampered_report() {
    let scratch = Scratch::new();
    let mut report = success(scratch.atlas(&[
        "rsi", "run", "--seed", "7", "--difficulty", "3", "--rounds", "2", "--candidates", "4",
        "--train", "12", "--dev", "16", "--sealed", "16",
    ]));
    let sealed = report["main"]["sealed_best"].as_f64().unwrap();
    report["main"]["sealed_best"] = serde_json::json!(sealed + 0.5);
    let path = scratch.write("tampered.json", &report);
    let out = scratch.atlas(&["rsi", "report", path.to_str().unwrap()]);
    assert!(!out.status.success(), "篡改的报告必须被复算自检拒绝");
    let verdict: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(verdict["ok"], false);
    assert!(!verdict["violations"].as_array().unwrap().is_empty());
}

#[test]
fn exhaustive_is_zero_load_and_conserves_evaluations() {
    let scratch = Scratch::new();
    let report = success(scratch.atlas(&[
        "rsi", "exhaustive", "--seed", "7", "--difficulty", "2", "--train", "6", "--dev", "6",
        "--sealed", "6",
    ]));
    assert_eq!(report["schema"], "atlas.rsi_exhaustive/1");
    let programs = report["programs"].as_u64().unwrap();
    let tasks = report["tasks_total"].as_u64().unwrap();
    let evaluations = report["evaluations"].as_u64().unwrap();
    assert_eq!(evaluations, programs * tasks);
    assert_eq!(report["receipt"]["model_loads"], 0);
    assert_eq!(report["receipt"]["evaluations"].as_u64().unwrap(), evaluations);
    let solvable = report["solvable"].as_array().unwrap().len() as u64;
    let unsolvable = report["unsolvable"].as_array().unwrap().len() as u64;
    assert_eq!(solvable + unsolvable, tasks);
}

#[test]
fn discovery_finds_a_novel_formula_outside_program_space() {
    let scratch = Scratch::new();
    let report = success(scratch.atlas(&[
        "rsi", "discovery", "--seed", "7", "--difficulty", "3", "--dev", "16", "--sealed", "16",
    ]));
    assert_eq!(report["schema"], "atlas.rsi_discovery/1");
    assert_eq!(report["baseline_program_solved"], 0);
    let enumerated = report["candidates_enumerated"].as_u64().unwrap();
    let compiled = report["candidates_compiled"].as_u64().unwrap();
    let rejected = report["candidates_rejected"].as_u64().unwrap();
    assert_eq!(enumerated, compiled + rejected);
    let discovered = report["discovered"].as_array().unwrap();
    assert!(!discovered.is_empty(), "应发现至少一条新公式");
    for formula in discovered {
        assert!(formula["wilson_low"].as_f64().unwrap() > 0.0);
        assert!(formula["sealed_solved"].as_u64().unwrap() > 0);
    }
}

#[test]
fn jump_burns_task_debt_with_c6() {
    let scratch = Scratch::new();
    let report = success(scratch.atlas(&[
        "rsi", "jump", "--seed", "7", "--difficulty", "3", "--dev", "24", "--sealed", "40",
    ]));
    assert_eq!(report["schema"], "atlas.rsi_jump/1");
    assert!(report["baseline_unsolvable"].as_u64().unwrap() > 0);
    assert!(report["debt_burned"].as_u64().unwrap() > 0);
    assert!(report["c6"]["established"].as_bool().unwrap());
    let before = report["sealed_before"].as_f64().unwrap();
    let after = report["sealed_after"].as_f64().unwrap();
    assert!(after > before);
    assert!(!report["new_programs"].as_array().unwrap().is_empty());
}

#[test]
fn curriculum_carries_champion_across_rising_difficulty() {
    let scratch = Scratch::new();
    let report = success(scratch.atlas(&[
        "rsi", "curriculum", "--seed", "7", "--difficulties", "1,2,3", "--rounds", "2",
        "--candidates", "4", "--train", "12", "--dev", "16", "--sealed", "16",
    ]));
    assert_eq!(report["schema"], "atlas.rsi_curriculum/1");
    assert_eq!(report["monotone_difficulty"], true);
    let stages = report["stages"].as_array().unwrap();
    assert_eq!(stages.len(), 3);
    for (index, stage) in stages.iter().enumerate() {
        assert_eq!(stage["stage"].as_u64().unwrap(), (index + 1) as u64);
        assert_eq!(stage["report"]["schema"], "atlas.rsi_report/1");
    }
    assert!(report["transfer_established"].is_boolean());
}

#[test]
fn proposals_rank_the_full_catalog_as_proposals_not_executions() {
    let scratch = Scratch::new();
    let report = success(scratch.atlas(&["rsi", "proposals"]));
    assert_eq!(report["schema"], "atlas.rsi_proposals/1");
    let proposals = report["proposals"].as_array().unwrap();
    assert!(!proposals.is_empty());
    assert_eq!(
        proposals.len(),
        report["ledger"]["tickets"].as_array().unwrap().len()
    );
    for (index, proposal) in proposals.iter().enumerate() {
        assert_eq!(proposal["rank"].as_u64().unwrap(), (index + 1) as u64);
        assert_eq!(proposal["authority"], "proposal");
        assert!(!proposal["registry_handler"].as_str().unwrap().is_empty());
    }
    for pair in proposals.windows(2) {
        assert!(pair[0]["unlocks"].as_u64().unwrap() >= pair[1]["unlocks"].as_u64().unwrap());
    }
}

#[test]
fn loop_events_are_written_as_replayable_ndjson() {
    let scratch = Scratch::new();
    let events_path = scratch.0.join("events.ndjson");
    let report = success(scratch.atlas(&[
        "rsi", "loop", "--rounds", "1", "--seed", "7",
        "--events-out", events_path.to_str().unwrap(),
    ]));
    assert_eq!(report["schema"], "atlas.rsi_closed_loop/1");
    let text = fs::read_to_string(events_path).unwrap();
    let events: Vec<Value> = text.lines().map(|line| serde_json::from_str(line).unwrap()).collect();
    assert_eq!(events.first().unwrap()["kind"], "debts_inventoried");
    assert_eq!(events.last().unwrap()["kind"], "loop_completed");
    assert!(events.iter().all(|event| event["authority"] == "proposal"));
}

#[test]
fn architecture_imports_topology_and_certifies_fictional_params() {
    let scratch = Scratch::new();
    let config = serde_json::json!({
        "hidden_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2,
        "num_hidden_layers": 2, "intermediate_size": 172, "hidden_act": "silu",
        "vocab_size": 256, "max_position_embeddings": 512, "tie_word_embeddings": false,
        "rope_theta": 10000.0, "rms_norm_eps": 1e-6
    });
    let path = scratch.write("config.json", &config);
    let report = success(scratch.atlas(&[
        "rsi", "architecture", path.to_str().unwrap(), "--source", "synthetic-test",
    ]));
    assert_eq!(report["schema"], "atlas.topology_real/1");
    assert_eq!(report["certificate"]["params_mode"], "fictional_planted");
    assert_eq!(report["certificate"]["loss_relevance"], "none");
    let readouts = report["readouts"].as_array().unwrap();
    let find = |q: &str| {
        readouts
            .iter()
            .find(|r| r["quantity"] == q)
            .unwrap_or_else(|| panic!("缺读数 {q}"))["value"]
            .as_f64()
            .unwrap()
    };
    assert_eq!(find("gqa_group_size"), 2.0);
    assert_eq!(find("kv_compression_ratio"), 0.5);
    assert_eq!(find("total_params"), 123712.0);
    assert!(!report["planted_weights"].as_array().unwrap().is_empty());
}

/// `--weights` 给真实 safetensors：Atlas 自己读头部 → 精确 total_params，参数假墙清空。
#[test]
fn architecture_with_weights_computes_exact_params_from_real_safetensors() {
    let scratch = Scratch::new();
    let config = serde_json::json!({
        "hidden_size": 32, "num_attention_heads": 4, "num_key_value_heads": 2,
        "num_hidden_layers": 1, "intermediate_size": 64, "hidden_act": "silu",
        "vocab_size": 64, "tie_word_embeddings": false, "rms_norm_eps": 1e-6
    });
    let path = scratch.write("config.json", &config);
    let weights = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/foundry/artifacts/causal_head/model.safetensors"
    );
    let report = success(scratch.atlas(&[
        "rsi", "architecture", path.to_str().unwrap(), "--weights", weights,
    ]));
    let readouts = report["readouts"].as_array().unwrap();
    let total = readouts
        .iter()
        .find(|r| r["quantity"] == "total_params")
        .expect("形状路径应给精确 total_params")["value"]
        .as_f64()
        .unwrap();
    assert_eq!(total, 24_736.0, "真实文件 Σ∏shape = 24736");
    assert_eq!(report["undetermined"].as_array().unwrap().len(), 0, "参数假墙应清空");
}

/// `--weights` 给模型**目录**（含单个 model.safetensors，无分片索引）也应精确。
#[test]
fn architecture_weights_accepts_model_directory() {
    let scratch = Scratch::new();
    let config = serde_json::json!({
        "hidden_size": 32, "num_attention_heads": 4, "num_key_value_heads": 2,
        "num_hidden_layers": 1, "intermediate_size": 64, "hidden_act": "silu",
        "vocab_size": 64, "tie_word_embeddings": false, "rms_norm_eps": 1e-6
    });
    let path = scratch.write("config.json", &config);
    let model_dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/foundry/artifacts/causal_head");
    let report = success(scratch.atlas(&[
        "rsi", "architecture", path.to_str().unwrap(), "--weights", model_dir,
    ]));
    let total = report["readouts"].as_array().unwrap().iter()
        .find(|r| r["quantity"] == "total_params")
        .expect("目录输入也应给精确 total_params")["value"].as_f64().unwrap();
    assert_eq!(total, 24_736.0, "目录内 model.safetensors Σ∏shape");
}

/// 纯结构模式：只给 `--weights`（无 config）→ 输出 `atlas.weight_structure/1`，n_params 精确。
#[test]
fn architecture_structure_only_from_weights_without_config() {
    let scratch = Scratch::new();
    let weights = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/foundry/artifacts/causal_head/model.safetensors"
    );
    let out = success(scratch.atlas(&["rsi", "architecture", "--weights", weights]));
    assert_eq!(out["schema"], "atlas.weight_structure/1");
    assert_eq!(out["n_params"].as_i64().unwrap(), 24_736, "真实文件 Σ∏shape，零 config 依赖");
}

/// 纯结构模式读真实 GGUF 容器（仓库夹具）：kind=gguf、结构非空、MoE 正确。
#[test]
fn architecture_structure_only_reads_real_gguf() {
    let scratch = Scratch::new();
    let gguf = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../atlas_runtime/fixtures/moe_mixtral.gguf"
    );
    let out = success(scratch.atlas(&["rsi", "architecture", "--weights", gguf]));
    assert_eq!(out["schema"], "atlas.weight_structure/1");
    assert_eq!(out["kind"], "gguf", "走 GGUF 读取器");
    assert!(out["n_params"].as_i64().unwrap() > 0, "GGUF 参数量 > 0");
    assert_eq!(out["is_moe"], true, "moe_mixtral.gguf 应判为 MoE");
    // 元数据保留：arch / width / heads / vocab 来自 GGUF 头，不被抹掉
    assert_eq!(out["architecture"], "mixtral", "GGUF arch 元数据保留");
    assert_eq!(out["width"].as_i64().unwrap(), 512, "embedding_length 元数据");
    assert_eq!(out["heads"].as_i64().unwrap(), 4, "head_count 元数据");
    assert_eq!(out["vocab_size"].as_i64().unwrap(), 128, "vocab 元数据");
}

#[test]
fn train_measures_gradient_dynamics_on_real_topology() {
    let scratch = Scratch::new();
    let config = serde_json::json!({
        "hidden_size": 8, "num_attention_heads": 2, "num_key_value_heads": 2,
        "num_hidden_layers": 3, "intermediate_size": 12, "hidden_act": "silu",
        "vocab_size": 16, "max_position_embeddings": 32, "tie_word_embeddings": false,
        "rms_norm_eps": 1e-6
    });
    let path = scratch.write("config.json", &config);
    let report = success(scratch.atlas(&[
        "rsi", "train", path.to_str().unwrap(), "--source", "synthetic-test",
        "--classes", "4", "--lr", "0.5", "--steps", "2",
    ]));
    assert_eq!(report["schema"], "atlas.topology_train/1");
    assert_eq!(report["certificate"]["loss_relevance"], "none");
    assert_eq!(report["certificate"]["params_mode"], "fictional_planted");
    assert_eq!(report["layers"], 3);
    let dynamics = report["dynamics"].as_array().unwrap();
    assert_eq!(dynamics.len(), 3);
    for layer in dynamics {
        assert!(layer["grad_norm"].as_f64().unwrap() > 0.0);
        assert!(layer["weight_gram_top_eigen"].as_f64().unwrap() >= 0.0);
    }
}

#[test]
fn debts_from_live_catalog_carry_resolution_paths() {
    let scratch = Scratch::new();
    let ledger = success(scratch.atlas(&["rsi", "debts"]));
    assert_eq!(ledger["schema"], "atlas.debt_ledger/1");
    let total = ledger["counts"]["total"].as_u64().unwrap();
    assert!(total > 0, "活体 catalog 应盘出债务工单");
    let tickets = ledger["tickets"].as_array().unwrap();
    assert_eq!(tickets.len() as u64, total);
    for ticket in tickets {
        let resolution = &ticket["resolution"];
        assert!(
            !resolution["remedy_action"].as_str().unwrap().is_empty(),
            "工单 {} 缺解决动作",
            ticket["id"]
        );
        assert!(
            !resolution["reachable_after"].as_str().unwrap().is_empty(),
            "工单 {} 缺解决后可达声明",
            ticket["id"]
        );
    }
}

/// 回归守门：靶子必须落在现有程序空间之外。
///
/// 同一条断言已经在 `discovery_finds_a_novel_formula_outside_program_space` 里覆盖了
/// 一组分族大小；这里再钉一族更大的靶子族——族越大，撞上种植格点恒等式的机会越多，
/// 所以「基线必须为 0」必须对分族大小成立，而不是只对某一组成立。
#[test]
fn discovery_baseline_stays_zero_on_a_larger_target_family() {
    let scratch = Scratch::new();
    let report = success(scratch.atlas(&[
        "rsi", "discovery", "--seed", "7", "--difficulty", "3", "--dev", "24", "--sealed", "24",
    ]));
    assert_eq!(report["schema"], "atlas.rsi_discovery/1");
    assert_eq!(report["baseline_program_solved"], 0);
    assert!(!report["discovered"].as_array().unwrap().is_empty());
}
