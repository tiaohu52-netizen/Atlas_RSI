//! 模式是数据：随二进制分发的三个模式来自 workspace 根的 `patterns/*.json`，
//! 这里钉住「嵌进来的一份」与「磁盘上的那份」是同一份东西（不能有第二份定义）。

mod common;

use atlas_structure::{
    pattern::{shipped_ids, shipped_patterns, shipped_raw, PatternSet},
    compute, SCHEMA_PATTERN_SET,
};
use std::path::PathBuf;

fn patterns_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("CARGO_MANIFEST_DIR 应在 <root>/crates/atlas-structure")
        .join("patterns")
}

#[test]
fn embedded_copy_equals_the_shipped_file() {
    let mut checked = 0usize;
    for id in shipped_ids() {
        let file = patterns_dir().join(format!("{id}.json"));
        let on_disk = std::fs::read_to_string(&file)
            .unwrap_or_else(|error| panic!("读 {} 失败：{error}", file.display()));
        let embedded = shipped_raw(id).unwrap_or_else(|| panic!("没有分发模式 {id}"));
        assert_eq!(
            on_disk, embedded,
            "{id}：磁盘上的模式文件与嵌进二进制的副本不一致"
        );
        checked += 1;
    }
    assert_eq!(checked, 3, "随数据分发三个模式");
}

#[test]
fn shipped_files_are_loadable_as_ordinary_pattern_sets() {
    // 用户完全可以自己读一个模式文件进来当 `patterns` 端口用：格式没有特权。
    for id in shipped_ids() {
        let file = patterns_dir().join(format!("{id}.json"));
        let text = std::fs::read_to_string(&file).expect("模式文件应存在");
        let set: PatternSet = serde_json::from_str(&text)
            .unwrap_or_else(|error| panic!("{} 不是合法的 {SCHEMA_PATTERN_SET}：{error}", file.display()));
        assert_eq!(set.schema, SCHEMA_PATTERN_SET);
        let patterns = set.resolve().expect("模式自身应合法");
        assert_eq!(patterns.len(), 1);
        assert_eq!(patterns[0].id, id);
        // 模式里没有任何架构词汇：只谈原语类别与位置。
        for node in &patterns[0].nodes {
            for name in &node.kinds {
                assert!(
                    !name.contains('.') && !name.contains('/'),
                    "{} 的 kind {name} 不像数据流原语",
                    patterns[0].id
                );
            }
        }
    }
}

#[test]
fn patterns_shipped_by_id_and_patterns_passed_in_agree() {
    // 同一份模式，走 `shipped`（按 id 取）与走 `patterns`（随请求带）必须给同一个结果。
    let graph: atlas_structure::ModelGraph = serde_json::from_value(serde_json::json!({
        "schema": atlas_structure::SCHEMA_MODEL_GRAPH,
        "model_digest": "sha256:fixture",
        "nodes": [
            { "id": "n0", "kind": "constant", "inputs": [] },
            { "id": "n1", "kind": "normalize", "inputs": ["n0"], "shape": [{"axis": "d", "length": 4}], "attrs": {"op": "root_mean_square"} }
        ]
    }))
    .unwrap();
    let by_id = compute(&atlas_structure::PatternRequest {
        graph: graph.clone(),
        patterns: Vec::new(),
        shipped: vec!["norm_like".to_string()],
        options: Default::default(),
        repeats: Default::default(),
    })
    .unwrap();
    let carried = shipped_patterns()
        .unwrap()
        .into_iter()
        .filter(|pattern| pattern.id == "norm_like")
        .collect::<Vec<_>>();
    let by_data = compute(&atlas_structure::PatternRequest {
        graph: graph.clone(),
        patterns: carried,
        shipped: Vec::new(),
        options: Default::default(),
        repeats: Default::default(),
    })
    .unwrap();
    assert_eq!(by_id.annotations, by_data.annotations);
    common::assert_every_node_is_addressable(&graph, &by_id);
    assert_eq!(common::role_objects(&by_id, "norm_like"), vec!["n1".to_string()]);
}
