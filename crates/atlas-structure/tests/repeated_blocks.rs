//! 层身份来自结构重复，不来自 `layers.N` 这类名字（设计 §2.5）。

mod common;

use atlas_structure::{
    compute, r#match::MatchKind, PatternRequest, ROLE_REPEATED_BLOCK, SCHEMA_MODEL_GRAPH,
};
use common::{node, role_objects};
use serde_json::{json, Value};

/// 四段完全同形的处理块，纯顺序连接；id 是 `n0..`，没有任何命名规律。
fn chained(blocks: usize) -> Value {
    let mut nodes: Vec<Value> = vec![node("n0", "constant", &[])];
    let mut previous = "n0".to_string();
    let mut counter = 1usize;
    for _ in 0..blocks {
        let weight = format!("n{counter}");
        counter += 1;
        nodes.push(node(&weight, "parameter", &[]));
        let mixed = format!("n{counter}");
        counter += 1;
        nodes.push(node(&mixed, "contract", &[previous.as_str(), weight.as_str()]));
        let bent = format!("n{counter}");
        counter += 1;
        nodes.push(node(&bent, "activation", &[mixed.as_str()]));
        let projected = format!("n{counter}");
        counter += 1;
        nodes.push(node(&projected, "parameter", &[]));
        let out = format!("n{counter}");
        counter += 1;
        nodes.push(node(&out, "contract", &[bent.as_str(), projected.as_str()]));
        previous = out;
    }
    Value::Array(nodes)
}

fn document(nodes: &Value) -> atlas_structure::RoleAnnotationDocument {
    let input: PatternRequest = serde_json::from_value(json!({
        "graph": {
            "schema": SCHEMA_MODEL_GRAPH,
            "model_digest": "sha256:fixture",
            "nodes": nodes,
        },
        "shipped": ["attention_like"],
    }))
    .unwrap();
    compute(&input).expect("重复结构不该是错误")
}

#[test]
fn four_isomorphic_blocks_are_found_without_any_layer_name() {
    let nodes = chained(4);
    let document = document(&nodes);
    assert_eq!(
        role_objects(&document, ROLE_REPEATED_BLOCK).len(),
        4,
        "四个同构块应当各自成为一个层对象：{:?}",
        document.repeats
    );
    assert_eq!(document.repeats.len(), 1, "应当只有一组重复（最细的那一切法）");
    let group = &document.repeats[0];
    assert!(!group.declared, "组是结构推出来的，不是谁声明的");
    assert!(group.signature.contains("contract"), "签名文本就是判据：{}", group.signature);
    // 成员两两不相交：同一个节点不会同时属于两个层。
    let mut seen: Vec<&str> = Vec::new();
    let by_id: std::collections::BTreeMap<String, Vec<String>> = nodes
        .as_array()
        .unwrap()
        .iter()
        .map(|item| {
            (
                item["id"].as_str().unwrap().to_string(),
                item["inputs"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|input| input.as_str().unwrap().to_string())
                    .collect(),
            )
        })
        .collect();
    for block in &group.blocks {
        for member in &block.nodes {
            assert!(!seen.contains(&member.as_str()), "{member} 属于两个块");
            seen.push(member);
        }
        // 入口必须落在块内，并且真的从块外收数据流（「共享入口位置」的可复核形式）。
        assert!(block.nodes.contains(&block.entry), "入口不在块内：{block:?}");
        let inside: Vec<&String> = block.nodes.iter().collect();
        assert!(
            by_id[&block.entry]
                .iter()
                .any(|input| !inside.contains(&input)),
            "入口 {} 没有从块外接收输入：{block:?}",
            block.entry
        );
        assert_ne!(block.entry, block.object_id, "入口不该等于出口");
    }
    assert_eq!(group.blocks.len(), 4);
}

#[test]
fn block_count_follows_the_graph_not_a_counter() {
    // 同样构造，只把段数改成 3 / 6：块数跟着结构走，没有 12-block 模板。
    for count in [3usize, 6usize] {
        let document = document(&chained(count));
        assert_eq!(
            role_objects(&document, ROLE_REPEATED_BLOCK).len(),
            count,
            "{count} 段同构链应当报出 {count} 个块"
        );
    }
}

#[test]
fn a_single_block_is_not_a_repetition() {
    let document = document(&chained(1));
    assert!(
        document.repeats.is_empty(),
        "一段没什么可重复的：{:?}",
        document.repeats
    );
    assert!(role_objects(&document, ROLE_REPEATED_BLOCK).is_empty());
    // 但它仍然处处可寻址。
    for node in document
        .annotations
        .iter()
        .flat_map(|item| item.members.clone())
    {
        assert!(node.starts_with('n'));
    }
}

#[test]
fn declared_repeats_are_verified_not_trusted() {
    // 前端声明了一个「重复组」，但两个块结构不同形：记 missing，不默认采信。
    let input: PatternRequest = serde_json::from_value(json!({
        "graph": {
            "schema": SCHEMA_MODEL_GRAPH,
            "model_digest": "sha256:fixture",
            "nodes": [
                node("n0", "constant", &[]),
                node("n1", "contract", &["n0"]),
                node("n2", "reduce", &["n1"]),
            ],
            "repeats": [{
                "id": "claimed",
                "signature": "whatever",
                "blocks": [
                    { "object_id": "n1", "entry": "n0", "nodes": ["n0", "n1"] },
                    { "object_id": "n2", "entry": "n1", "nodes": ["n1", "n2"] }
                ]
            }]
        },
        "shipped": []
    }))
    .unwrap();
    let document = compute(&input).expect("声明不成立也不是错误");
    assert!(document
        .missing
        .iter()
        .any(|entry| entry.what.contains("claimed") && entry.found.contains("签名不同")),
        "声明的重复组必须被逐点核实：{:?}",
        document.missing);
    assert!(document
        .repeats
        .iter()
        .all(|group| !group.declared || group.id != "claimed"));
}

#[test]
fn repeat_annotations_are_exact_because_isomorphism_is_checked_point_by_point() {
    let document = document(&chained(3));
    for item in document
        .annotations
        .iter()
        .filter(|item| item.role == ROLE_REPEATED_BLOCK)
    {
        assert_eq!(item.confidence, MatchKind::Exact);
        assert!(item.pattern_id.is_none(), "层对象不是模式命中，没有 pattern_id");
    }
}
