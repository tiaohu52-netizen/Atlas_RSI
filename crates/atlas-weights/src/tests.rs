//! atlas-weights 的单测：数据完整性 + 四家族期望 + 真实容器命名边界。
//!
//! 期望值来源：
//! - 4 个夹具家族：`atlas_runtime/weights_families.py:608-632 FIXTURE_SPECS` 的构建意图
//!   （自洽性检查，与 E7 一致率矩阵同源）；
//! - Clover 命名：`models/Clover-35B-A3B-Preview/config.json` 的注意力轴 + 索引实测的
//!   熔合专家张量命名（E7 记录的容器事实）；
//! - SmolLM2 命名：HF safetensors 命名（`models/SmolLM2-135M` 索引实测）。
//!
//! 全部用例只构造**索引级 JSON**（张量名 + 形状 + 元数据），不读任何文件、不加载模型。

use serde_json::json;

use crate::{active_params, params_by_role, read_gguf_index, read_gguf_tensor_types, read_safetensors_index, read_sharded_safetensors, resolve_weight_structure, rule_set, rules_json, WeightIndex};

fn index(tensors: serde_json::Value, metadata: serde_json::Value, kind: &str) -> WeightIndex {
    serde_json::from_value(json!({
        "schema": "atlas.weight_index/1",
        "origin": "test",
        "kind": kind,
        "metadata": metadata,
        "tensors": tensors,
    }))
    .expect("测试索引必须是合法 atlas.weight_index/1")
}

/// llama 风格逐层张量（对齐 weights_families.py:392-417 的构建器）；
/// `with_ffn=false` 时只给注意力 + 双 norm（moe 层用：专家替换稠密 ffn，
/// 对齐 weights_families.py:466-475 的 if/else 分支）。
fn llama_layer(prefix: &str, w: i64, kv: i64, ffn: i64, with_ffn: bool) -> Vec<(String, Vec<i64>)> {
    let mut items = vec![
        (format!("{prefix}attn_norm.weight"), vec![w]),
        (format!("{prefix}post_attention_norm.weight"), vec![w]),
        (format!("{prefix}attn_q.weight"), vec![w, w]),
        (format!("{prefix}attn_k.weight"), vec![w, kv]),
        (format!("{prefix}attn_v.weight"), vec![w, kv]),
        (format!("{prefix}attn_output.weight"), vec![w, w]),
    ];
    if with_ffn {
        items.extend(vec![
            (format!("{prefix}ffn_gate.weight"), vec![w, ffn]),
            (format!("{prefix}ffn_up.weight"), vec![w, ffn]),
            (format!("{prefix}ffn_down.weight"), vec![ffn, w]),
        ]);
    }
    items
}

fn to_map(items: Vec<(String, Vec<i64>)>) -> serde_json::Value {
    let mut m = serde_json::Map::new();
    for (n, d) in items {
        m.insert(n, json!(d));
    }
    serde_json::Value::Object(m)
}

// ---------------------------------------------------------------------------
// 数据完整性
// ---------------------------------------------------------------------------

#[test]
fn rules_json_is_self_describing_and_embedded_copy_matches_disk() {
    let disk = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/data/weight_structure_rules.json"
    ))
    .expect("数据文件必须在盘");
    assert_eq!(rules_json(), disk, "嵌入二进制的那份必须与磁盘逐字节一致（不存在第二份定义）");
    let doc: serde_json::Value = serde_json::from_str(rules_json()).expect("合法 JSON");
    assert_eq!(doc["schema"], "atlas.weight_structure_rules/1");
}

#[test]
fn every_pattern_regex_compiles_and_ids_are_unique() {
    let rs = rule_set();
    let mut ids = std::collections::BTreeSet::new();
    for p in &rs.name_patterns {
        assert!(ids.insert(p.id.clone()), "模式 id 重复：{}", p.id);
        regex::Regex::new(&p.regex).unwrap_or_else(|e| panic!("模式 {} 正则不可编译：{e}", p.id));
    }
    for r in &rs.merge_rules {
        assert!(ids.insert(r.id.clone()), "规则 id 重复：{}", r.id);
        // 规则里的 sub_matches 正则必须可编译（谓词在解析时已保证键名合法）。
        for p in &r.when {
            collect_regexes(p, &mut |rx| {
                regex::Regex::new(rx).unwrap_or_else(|e| panic!("规则 {} 正则不可编译：{e}", r.id));
            });
        }
    }
    assert!(rs.name_patterns.len() >= 90, "模式表应含 weights + weights_families 两份来源");
    assert!(!rs.merge_rules.is_empty(), "归并规则不能为空");
    for field in ["layers", "width", "heads", "kv_heads", "ctx", "experts", "vocab"] {
        assert!(rs.field_keys.contains_key(field), "字段 {field} 必须有候选键");
    }
}

fn collect_regexes(p: &crate::Predicate, out: &mut dyn FnMut(&str)) {
    use crate::Predicate::*;
    match p {
        SubMatches { sub_matches } => out(sub_matches),
        Any { any } => any.iter().for_each(|q| collect_regexes(q, out)),
        Not { not } => collect_regexes(not, out),
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// 家族 1：dense_llama（llama 命名，12 层全注意力）
// ---------------------------------------------------------------------------

#[test]
fn dense_llama_family_layers_and_metadata() {
    let mut items = vec![("token_embd.weight".to_string(), vec![512, 128]),
                         ("output_norm.weight".to_string(), vec![512]),
                         ("output.weight".to_string(), vec![512, 128])];
    for i in 0..12 {
        items.extend(llama_layer(&format!("blk.{i}."), 512, 128, 128, true));
    }
    let idx = index(
        to_map(items),
        json!({"general.architecture": "llama", "llama.block_count": 12,
               "llama.embedding_length": 512, "llama.attention.head_count": 4,
               "llama.attention.head_count_kv": 1, "llama.context_length": 256,
               "tokenizer.ggml.tokens.length": 128}),
        "gguf",
    );
    let st = resolve_weight_structure(&idx);
    assert_eq!(st.architecture, "llama");
    assert_eq!(st.n_layers, 12);
    assert_eq!(st.n_unmapped, 0);
    assert_eq!(st.layer_kinds, json!({"attention-like+mlp-like+norm-like": 12}).as_object().unwrap()
        .iter().map(|(k, v)| (k.clone(), v.as_i64().unwrap())).collect());
    assert_eq!(st.width, 512);
    assert_eq!(st.heads, Some(4));
    assert_eq!(st.kv_heads, Some(1));
    assert_eq!(st.context_length, Some(256));
    assert_eq!(st.vocab_size, 128);
    assert!(!st.is_moe);
    assert_eq!(st.n_experts, 0);
    assert_eq!(st.root_blocks.get("embed-like").copied(), Some(512 * 128));
    assert_eq!(st.root_blocks.get("lm_head").copied(), Some(512 * 128));
    assert_eq!(st.root_blocks.get("norm-like").copied(), Some(512));
}

// ---------------------------------------------------------------------------
// 家族 2：moe_mixtral（8 层，后 4 层 4 专家）
// ---------------------------------------------------------------------------

#[test]
fn moe_mixtral_family_expert_blocks_and_router() {
    let mut items = vec![("token_embd.weight".to_string(), vec![512, 128]),
                         ("output_norm.weight".to_string(), vec![512]),
                         ("output.weight".to_string(), vec![512, 128])];
    for i in 0..8 {
        items.extend(llama_layer(&format!("blk.{i}."), 512, 128, 128, i < 4));
        if i >= 4 {
            items.push((format!("blk.{i}.ffn_gate_inp.weight"), vec![512, 4]));
            for e in 0..4 {
                let ep = format!("blk.{i}.ffn_gate_exps{e}.exps.{e}.");
                items.push((format!("{ep}w1.weight"), vec![512, 128]));
                items.push((format!("{ep}w2.weight"), vec![128, 512]));
                items.push((format!("{ep}w3.weight"), vec![512, 128]));
            }
        }
    }
    let idx = index(
        to_map(items),
        json!({"general.architecture": "mixtral", "mixtral.block_count": 8,
               "mixtral.embedding_length": 512, "mixtral.expert_count": 4,
               "mixtral.expert_used_count": 2, "tokenizer.ggml.tokens.length": 128}),
        "gguf",
    );
    let st = resolve_weight_structure(&idx);
    assert_eq!(st.n_layers, 8);
    assert_eq!(st.layer_kinds["attention-like+mlp-like+norm-like"], 4);
    assert_eq!(st.layer_kinds["attention-like+moe-expert+moe-router+norm-like"], 4);
    assert!(st.is_moe);
    assert_eq!(st.n_experts, 4, "专家数来自编号专家块（每个 moe 层 4 个）");
    let moe_layer = st.layers.iter().find(|l| l.index == 5).expect("第 5 层");
    let expert_keys: Vec<&String> = moe_layer.blocks.keys()
        .filter(|k| k.starts_with("moe-expert#")).collect();
    assert_eq!(expert_keys.len(), 4, "4 个专家必须是 4 个独立块");
    assert!(moe_layer.blocks.contains_key("moe-router"), "router 必须是独立块");
    assert!(!moe_layer.blocks.contains_key("mlp-like"), "moe 层没有稠密 mlp");
    // 行为保持（Python 现状）：专家块 1 个归并组含 3 个张量名 ⇒ n_tensors=1、tensors 3 个。
    let expert = &moe_layer.blocks["moe-expert#0"];
    assert_eq!(expert.n_tensors, 1, "n_tensors 按归并组计数（Python 行为保持）");
    assert_eq!(expert.tensors.len(), 3, "tensors 列表含该组全部张量名");
}

/// 通用 active 参数：直接吃解析后的**结构**，按 `moe-expert` 块与 top_k 折算，零模型名、零 per-vendor 分支。
/// 复用 Mixtral 夹具（8 层，后 4 层各 4 专家 ×3 矩阵，meta expert_used_count=2）。
#[test]
fn active_params_from_resolved_structure_is_general() {
    let mut items = vec![("token_embd.weight".to_string(), vec![512, 128]),
                         ("output_norm.weight".to_string(), vec![512]),
                         ("output.weight".to_string(), vec![512, 128])];
    for i in 0..8 {
        items.extend(llama_layer(&format!("blk.{i}."), 512, 128, 128, i < 4));
        if i >= 4 {
            items.push((format!("blk.{i}.ffn_gate_inp.weight"), vec![512, 4]));
            for e in 0..4 {
                let ep = format!("blk.{i}.ffn_gate_exps{e}.exps.{e}.");
                items.push((format!("{ep}w1.weight"), vec![512, 128]));
                items.push((format!("{ep}w2.weight"), vec![128, 512]));
                items.push((format!("{ep}w3.weight"), vec![512, 128]));
            }
        }
    }
    let idx = index(
        to_map(items),
        json!({"general.architecture": "mixtral", "mixtral.block_count": 8,
               "mixtral.embedding_length": 512, "mixtral.expert_count": 4,
               "mixtral.expert_used_count": 2, "tokenizer.ggml.tokens.length": 128}),
        "gguf",
    );
    let st = resolve_weight_structure(&idx);
    let routed: i64 = st.layers.iter().flat_map(|l| l.blocks.values())
        .filter(|b| b.role == "moe-expert").map(|b| b.params).sum();
    assert_eq!(routed, 4 * 4 * 3 * 512 * 128, "路由专家参数 = 4层×4专家×3矩阵");
    assert_eq!(active_params(&st, 2), st.n_params - routed + routed * 2 / 4, "top_k2/4 折算");
    assert_eq!(active_params(&st, 4), st.n_params, "top_k=专家数 ⇒ 全激活 = 总量");
    assert_eq!(active_params(&st, 0), st.n_params, "无 top_k 事实 ⇒ 不猜，按总量");
}

/// 通用按角色分解：从结构块聚合 role→参数量，`moe-expert` 编号统一归并，零模型名。
#[test]
fn params_by_role_aggregates_structure_blocks() {
    let mut items = vec![("token_embd.weight".to_string(), vec![512, 128]),
                         ("output_norm.weight".to_string(), vec![512]),
                         ("output.weight".to_string(), vec![512, 128])];
    for i in 0..8 {
        items.extend(llama_layer(&format!("blk.{i}."), 512, 128, 128, i < 4));
        if i >= 4 {
            items.push((format!("blk.{i}.ffn_gate_inp.weight"), vec![512, 4]));
            for e in 0..4 {
                let ep = format!("blk.{i}.ffn_gate_exps{e}.exps.{e}.");
                items.push((format!("{ep}w1.weight"), vec![512, 128]));
                items.push((format!("{ep}w2.weight"), vec![128, 512]));
                items.push((format!("{ep}w3.weight"), vec![512, 128]));
            }
        }
    }
    let idx = index(
        to_map(items),
        json!({"general.architecture": "mixtral", "mixtral.block_count": 8,
               "mixtral.embedding_length": 512, "mixtral.expert_count": 4,
               "mixtral.expert_used_count": 2, "tokenizer.ggml.tokens.length": 128}),
        "gguf",
    );
    let st = resolve_weight_structure(&idx);
    let by_role = params_by_role(&st);
    assert_eq!(by_role.get("moe-expert").copied().unwrap_or(0), 4 * 4 * 3 * 512 * 128,
               "moe-expert 角色聚合 4层×4专家×3矩阵");
    let total: i64 = by_role.values().sum();
    if st.n_unmapped == 0 {
        assert_eq!(total, st.n_params, "无未认领时各角色之和 = 总参数");
    } else {
        assert!(total <= st.n_params, "有未认领时角色之和 < 总量（差额=未认领）");
    }
}

/// 真实模型文件能力：Atlas 自己读 safetensors **头部**（无载荷）→ 结构 → 精确参数量。
/// 此前该读取依赖 Python 侧；本测试直接读仓库里真实的 `model.safetensors`。
#[test]
fn reads_real_safetensors_file_and_computes_exact_params() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/foundry/artifacts/causal_head/model.safetensors"
    );
    let idx = read_safetensors_index(path).expect("读取真实 safetensors 头部");
    assert_eq!(idx.kind, "safetensors");
    assert_eq!(idx.tensors.len(), 21, "真实头部张量数");
    let st = resolve_weight_structure(&idx);
    assert_eq!(st.n_params, 24_736, "Σ∏shape over 真实头部 = 24736（不读 payload）");
}

/// 写一个最小合法 safetensors 头（8B LE 头长 + JSON；data_offsets 占位，读头方不碰载荷）。
fn write_safetensors(path: &std::path::Path, tensors: &[(&str, Vec<i64>)]) {
    let mut header = serde_json::Map::new();
    for (name, shape) in tensors {
        header.insert((*name).to_string(), json!({"dtype": "F32", "shape": shape, "data_offsets": [0, 0]}));
    }
    let hdr = serde_json::Value::Object(header).to_string();
    let mut bytes = (hdr.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(hdr.as_bytes());
    std::fs::write(path, bytes).unwrap();
}

/// 分片模型能力：读 `model.safetensors.index.json` + 各分片头，合并成完整结构（跨分片 Σ∏shape）。
#[test]
fn reads_sharded_index_and_merges_shard_headers() {
    let dir = std::env::temp_dir().join(format!("atlas_shard_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    write_safetensors(&dir.join("model-00001.safetensors"),
                      &[("a.weight", vec![2, 3]), ("common.norm", vec![3])]);
    write_safetensors(&dir.join("model-00002.safetensors"), &[("b.weight", vec![4, 2])]);
    std::fs::write(dir.join("model.safetensors.index.json"), json!({"weight_map": {
        "a.weight": "model-00001.safetensors",
        "common.norm": "model-00001.safetensors",
        "b.weight": "model-00002.safetensors"
    }}).to_string()).unwrap();

    let idx = read_sharded_safetensors(&dir).expect("读取分片模型");
    assert_eq!(idx.tensors.len(), 3, "合并两个分片的张量");
    let st = resolve_weight_structure(&idx);
    assert_eq!(st.n_params, 2 * 3 + 3 + 4 * 2, "Σ∏shape 跨分片 = 17");
    let _ = std::fs::remove_dir_all(&dir);
}

/// 量化标度不是参数：FP8 `*scale_inv` 不计入 n_params（权威 total_parameters 口径）。
#[test]
fn quantization_scales_are_not_counted_as_parameters() {
    let idx = index(
        to_map(vec![
            ("model.embed_tokens.weight".to_string(), vec![100, 64]),
            ("model.layers.0.mlp.down_proj.weight".to_string(), vec![64, 128]),
            ("model.layers.0.mlp.down_proj.weight_scale_inv".to_string(), vec![64, 1]),
        ]),
        json!({}),
        "safetensors",
    );
    let st = resolve_weight_structure(&idx);
    assert_eq!(st.n_params, 100 * 64 + 64 * 128, "scale_inv 是去量化元数据，非参数");
    assert!(!st.unmapped.iter().any(|n| n.ends_with("scale_inv")), "标度也不应进未认领");
}

/// 通用 HF MoE 命名（`model.layers.N.moe.*` 打包专家 + `share_expert.*` + router）应被规则覆盖：
/// 这是真实 Step-5（n_experts=352）需要的命名族，之前全成 unmapped、专家检不出。
#[test]
fn hf_moe_naming_is_classified_packed_experts_and_shared() {
    let idx = index(
        to_map(vec![
            ("model.embed_tokens.weight".to_string(), vec![100, 32]),
            ("model.layers.0.self_attn.q_proj.weight".to_string(), vec![32, 32]),
            ("model.layers.0.moe.gate_proj.weight".to_string(), vec![4, 16, 32]),
            ("model.layers.0.moe.up_proj.weight".to_string(), vec![4, 16, 32]),
            ("model.layers.0.moe.down_proj.weight".to_string(), vec![4, 32, 16]),
            ("model.layers.0.moe.gate.weight".to_string(), vec![4, 32]),
            ("model.layers.0.share_expert.gate_proj.weight".to_string(), vec![16, 32]),
            ("model.norm.weight".to_string(), vec![32]),
        ]),
        json!({}),
        "safetensors",
    );
    let st = resolve_weight_structure(&idx);
    assert_eq!(st.n_unmapped, 0, "HF moe./share_expert 命名应全被规则覆盖");
    assert!(st.is_moe);
    assert_eq!(st.n_experts, 4, "打包专家首维 = 专家数");
    assert!(st.layer_kinds.keys().any(|k| k.contains("moe-expert")), "应有 moe-expert 块");
    let l0 = st.layers.iter().find(|l| l.index == 0).expect("第 0 层");
    assert!(l0.blocks.keys().any(|k| k == "mlp-like"), "share_expert → mlp-like（恒激活，不落 other）");
}

/// 多族混合命名回归：dense + 打包专家 + 非打包专家 + 路由 + 共享专家 + 量化标度 同一清单。
/// 断言：n_params 精确（排标度）、unmapped=0、**各角色之和 == n_params（无 other 残差）**、is_moe。
#[test]
fn mixed_family_structure_is_fully_mapped_and_roles_close_exactly() {
    let idx = index(
        to_map(vec![
            ("model.embed_tokens.weight".to_string(), vec![100, 32]),
            ("model.norm.weight".to_string(), vec![32]),
            ("model.layers.0.self_attn.q_proj.weight".to_string(), vec![32, 32]),
            ("model.layers.0.mlp.gate_proj.weight".to_string(), vec![64, 32]),
            ("model.layers.0.mlp.up_proj.weight".to_string(), vec![64, 32]),
            ("model.layers.0.mlp.down_proj.weight".to_string(), vec![32, 64]),
            ("model.layers.1.moe.gate_proj.weight".to_string(), vec![4, 16, 32]),
            ("model.layers.1.moe.up_proj.weight".to_string(), vec![4, 16, 32]),
            ("model.layers.1.moe.down_proj.weight".to_string(), vec![4, 32, 16]),
            ("model.layers.1.moe.gate_proj.weight_scale_inv".to_string(), vec![4, 1]),
            ("model.layers.1.share_expert.down_proj.weight".to_string(), vec![16, 32]),
            ("model.layers.2.mlp.experts.0.gate_proj.weight".to_string(), vec![16, 32]),
            ("model.layers.2.mlp.gate.weight".to_string(), vec![4, 32]),
            ("model.layers.2.mlp.shared_experts.down_proj.weight".to_string(), vec![32, 16]),
        ]),
        json!({}),
        "safetensors",
    );
    let st = resolve_weight_structure(&idx);
    assert_eq!(st.n_unmapped, 0, "混合族命名应全被覆盖");
    assert!(st.is_moe);
    // Σ非标度张量 = 18208（scale_inv [4,1] 排除）
    assert_eq!(st.n_params, 18_208, "Σ∏shape 排除量化标度");
    let role_sum: i64 = params_by_role(&st).values().sum();
    assert_eq!(role_sum, st.n_params, "各角色之和 == n_params（无 other 残差）");
    assert!(st.layer_kinds.keys().any(|k| k.contains("moe-expert") && k.contains("moe-router")),
            "应有专家+路由层型");
}

/// DeepSeek/GLM HF 命名（`model.layers.N.mlp.experts.N.*` + `mlp.gate.` 路由 + `mlp.shared_experts.`）应被覆盖：
/// 不再落到泛 `mlp.` → mlp-like；路由器识别为 moe-router、专家归 moe-expert、共享专家恒激活。
#[test]
fn hf_mlp_experts_and_router_naming_is_covered() {
    let idx = index(
        to_map(vec![
            ("model.embed_tokens.weight".to_string(), vec![100, 32]),
            ("model.layers.0.mlp.gate.weight".to_string(), vec![8, 32]),
            ("model.layers.0.mlp.experts.0.gate_proj.weight".to_string(), vec![16, 32]),
            ("model.layers.0.mlp.shared_experts.down_proj.weight".to_string(), vec![32, 16]),
            ("model.norm.weight".to_string(), vec![32]),
        ]),
        json!({}),
        "safetensors",
    );
    let st = resolve_weight_structure(&idx);
    assert_eq!(st.n_unmapped, 0, "DeepSeek/GLM HF MoE 命名应全被覆盖");
    let layer = st.layers.iter().find(|l| l.index == 0).expect("第 0 层");
    assert!(layer.blocks.contains_key("moe-router"), "mlp.gate → 路由");
    assert!(layer.blocks.keys().any(|k| k == "moe-expert" || k.starts_with("moe-expert#")),
            "mlp.experts → moe-expert 块");
}

// ---------------------------------------------------------------------------
// 家族 3：mixed_qwen35（16 层，interval=2 ⇒ 奇数层 full attention，偶数层 GDN）
// ---------------------------------------------------------------------------

#[test]
fn mixed_qwen35_family_hybrid_layers() {
    let mut items = vec![("token_embd.weight".to_string(), vec![512, 128]),
                         ("output_norm.weight".to_string(), vec![512]),
                         ("output.weight".to_string(), vec![512, 128])];
    for i in 0..16 {
        let pre = format!("blk.{i}.");
        if (i + 1) % 2 == 0 {
            items.extend(llama_layer(&pre, 512, 128, 128, true));
        } else {
            // GDN 层：融合 QKV + gate + ssm_*（weights_families.py:446-459 的构建器布局）
            items.extend(vec![
                (format!("{pre}attn_qkv.weight"), vec![512, 1536]),
                (format!("{pre}attn_gate.weight"), vec![512, 256]),
                (format!("{pre}attn_norm.weight"), vec![512]),
                (format!("{pre}post_attention_norm.weight"), vec![512]),
                (format!("{pre}ssm_a"), vec![48]),
                (format!("{pre}ssm_alpha.weight"), vec![512, 48]),
                (format!("{pre}ssm_beta.weight"), vec![512, 48]),
                (format!("{pre}ssm_conv1d.weight"), vec![4, 1536]),
                (format!("{pre}ssm_dt.bias"), vec![48]),
                (format!("{pre}ssm_norm.weight"), vec![128]),
                (format!("{pre}ssm_out.weight"), vec![256, 512]),
                (format!("{pre}ffn_gate.weight"), vec![512, 128]),
                (format!("{pre}ffn_up.weight"), vec![512, 128]),
                (format!("{pre}ffn_down.weight"), vec![128, 512]),
            ]);
        }
    }
    let idx = index(
        to_map(items),
        json!({"general.architecture": "qwen35", "qwen35.block_count": 16,
               "qwen35.embedding_length": 512, "qwen35.full_attention_interval": 2,
               "tokenizer.ggml.tokens.length": 128}),
        "gguf",
    );
    let st = resolve_weight_structure(&idx);
    assert_eq!(st.n_layers, 16);
    assert_eq!(st.layer_kinds["mlp-like+norm-like+ssm-like"], 8, "偶数层 GDN");
    assert_eq!(st.layer_kinds["attention-like+mlp-like+norm-like"], 8, "奇数层 full attention");
    // attn_gate 的角色由同层有无融合 QKV 决定（数据里的上下文规则）。
    let gdn = st.layers.iter().find(|l| l.index == 0).expect("第 0 层");
    assert!(gdn.blocks.contains_key("ssm-like"), "attn_qkv/attn_gate/ssm_* 都归 ssm-like");
}

// ---------------------------------------------------------------------------
// 家族 4：gpt2_style（Conv1D 命名，不写宽度元数据 ⇒ 宽度只能由形状推）
// ---------------------------------------------------------------------------

#[test]
fn gpt2_style_family_width_from_shapes_only() {
    let mut items = vec![("wte.weight".to_string(), vec![128, 100]),
                         ("wpe.weight".to_string(), vec![128, 64]),
                         ("ln_f.weight".to_string(), vec![128])];
    for i in 0..6 {
        let pre = format!("h.{i}.");
        items.extend(vec![
            (format!("{pre}attn_c_attn.weight"), vec![128, 384]),
            (format!("{pre}attn_c_proj.weight"), vec![128, 128]),
            (format!("{pre}ffn_c_fc.weight"), vec![128, 64]),
            (format!("{pre}ffn_c_proj.weight"), vec![64, 128]),
            (format!("{pre}ln_1_norm.weight"), vec![128]),
            (format!("{pre}ln_2_norm.weight"), vec![128]),
        ]);
    }
    // 元数据刻意不含 embedding_length（FIXTURE_SPECS write_width_meta=False）。
    let idx = index(
        to_map(items),
        json!({"general.architecture": "gpt2", "gpt2.block_count": 6,
               "gpt2.attention.head_count": 4, "gpt2.context_length": 64}),
        "gguf",
    );
    let st = resolve_weight_structure(&idx);
    assert_eq!(st.n_layers, 6);
    assert_eq!(st.layer_kinds["attention-like+mlp-like+norm-like"], 6);
    assert_eq!(st.width, 128, "宽度由形状推断：全部 2-D 张量 dims[-2] 的最大值");
    assert_eq!(st.heads, Some(4), "头数仍从元数据来");
}

// ---------------------------------------------------------------------------
// 真实容器命名：Clover（熔合专家 3D 张量 ⇒ tail 规则给 mlp-like，专家数退回元数据）
// ---------------------------------------------------------------------------

#[test]
fn clover_style_fused_expert_tensors_and_axis() {
    let mut items = vec![("token_embd.weight".to_string(), vec![2048, 248320]),
                         ("output_norm.weight".to_string(), vec![2048]),
                         ("output.weight".to_string(), vec![2048, 248320])];
    // 40 层：索引 3,7,11,...,39 为 full attention（config.layer_types），其余 GDN；
    // 每层都有 MoE（config: num_experts=256，无逐层开关）+ shared expert。
    for i in 0..40 {
        let pre = format!("blk.{i}.");
        if (i + 1) % 4 == 0 {
            items.extend(llama_layer(&pre, 2048, 512, 512, false));
        } else {
            items.extend(vec![
                (format!("{pre}attn_qkv.weight"), vec![2048, 6144]),
                (format!("{pre}attn_gate.weight"), vec![2048, 1024]),
                (format!("{pre}attn_norm.weight"), vec![2048]),
                (format!("{pre}post_attention_norm.weight"), vec![2048]),
                (format!("{pre}ssm_a"), vec![48]),
                (format!("{pre}ssm_alpha.weight"), vec![2048, 48]),
                (format!("{pre}ssm_dt.bias"), vec![48]),
                (format!("{pre}ssm_norm.weight"), vec![128]),
                (format!("{pre}ssm_out.weight"), vec![1024, 2048]),
            ]);
        }
        items.extend(vec![
            (format!("{pre}ffn_gate_inp.weight"), vec![2048, 256]),
            (format!("{pre}ffn_gate_exps.weight"), vec![512, 2048, 256]),
            (format!("{pre}ffn_up_exps.weight"), vec![512, 2048, 256]),
            (format!("{pre}ffn_down_exps.weight"), vec![512, 2048, 256]),
            (format!("{pre}ffn_gate_shexp.weight"), vec![2048, 512]),
            (format!("{pre}ffn_up_shexp.weight"), vec![2048, 512]),
            (format!("{pre}ffn_down_shexp.weight"), vec![512, 2048]),
        ]);
    }
    let idx = index(
        to_map(items),
        json!({"general.architecture": "clover_moe", "clover_moe.block_count": 40,
               "clover_moe.embedding_length": 2048, "clover_moe.attention.head_count": 16,
               "clover_moe.attention.head_count_kv": 2, "clover_moe.context_length": 131072,
               "clover_moe.expert_count": 256, "tokenizer.ggml.tokens.length": 248320}),
        "gguf",
    );
    let st = resolve_weight_structure(&idx);
    assert_eq!(st.n_layers, 40);
    assert_eq!(st.layer_kinds["mlp-like+moe-expert+moe-router+norm-like+ssm-like"], 30);
    assert_eq!(st.layer_kinds["attention-like+mlp-like+moe-expert+moe-router+norm-like"], 10);
    // 专家数来自**形状**（rank-3 张量共享的专家轴），不再依赖 `clover_moe.expert_count`。
    assert_eq!(st.n_experts, 256, "专家轴 = 3-D 张量共享的 256 维");
    assert!(st.is_moe);
    assert_eq!(st.n_unmapped, 0);
    // 熔合专家 3D 张量由形状判为 moe-expert（判据一优先于旧的「tail 规则容器事实」）。
    let gdn = st.layers.iter().find(|l| l.index == 0).expect("第 0 层");
    assert!(gdn.blocks.contains_key("moe-expert"),
            "ffn_*_exps 是 [ffn, hidden, experts] 的融合专家张量 ⇒ 由形状判 moe-expert");
    assert!(gdn.blocks.contains_key("moe-router"));
}

#[test]
fn fused_experts_are_recognized_by_shape_without_family_metadata() {
    // **反证**：完全不给 `general.architecture`，也不给 `*.expert_count`。
    // 旧实现这里既判不出 is_moe、也判不出专家数（它依赖家族私有 metadata 键前缀）。
    // 判据只剩形状：3-D 张量共享的那条专家轴。
    let items = vec![
        ("blk.0.attn_norm.weight".to_string(), vec![2048]),
        ("blk.0.attn_q.weight".to_string(), vec![2048, 2048]),
        ("blk.0.ffn_gate_inp.weight".to_string(), vec![2048, 256]),
        ("blk.0.ffn_gate_exps.weight".to_string(), vec![512, 2048, 256]),
        ("blk.0.ffn_up_exps.weight".to_string(), vec![512, 2048, 256]),
        ("blk.0.ffn_down_exps.weight".to_string(), vec![512, 2048, 256]),
        ("blk.0.ffn_norm.weight".to_string(), vec![2048]),
    ];
    let idx = index(to_map(items), json!({}), "safetensors");
    let st = resolve_weight_structure(&idx);
    assert!(st.is_moe, "融合专家结构必须由形状判出 is_moe（不靠家族名/元数据）");
    assert_eq!(st.n_experts, 256, "专家轴由 rank-3 张量共享的那一维给出");
    let layer = st.layers.iter().find(|l| l.index == 0).expect("第 0 层");
    assert!(layer.blocks.contains_key("moe-expert"),
            "含专家轴的 3-D 张量 ⇒ moe-expert");
    assert!(layer.blocks.contains_key("moe-router"),
            "输出维等于专家数的 2-D 张量 ⇒ moe-router");
    assert!(!layer.blocks.keys().any(|k| k.starts_with("moe-expert#")),
            "名中无专家编号 ⇒ 不产生 moe-expert#N 块");
}

// ---------------------------------------------------------------------------
// 真实容器命名：SmolLM2（HF safetensors；宽度形状推断的已知边界）
// ---------------------------------------------------------------------------

#[test]
fn smollm2_style_safetensors_width_boundary_is_pinned() {
    let mut items = vec![("model.embed_tokens.weight".to_string(), vec![49152, 576]),
                         ("model.norm.weight".to_string(), vec![576])];
    for i in 0..30 {
        let pre = format!("model.layers.{i}.");
        items.extend(vec![
            (format!("{pre}self_attn.q_proj.weight"), vec![576, 576]),
            (format!("{pre}self_attn.k_proj.weight"), vec![192, 576]),
            (format!("{pre}self_attn.v_proj.weight"), vec![192, 576]),
            (format!("{pre}self_attn.o_proj.weight"), vec![576, 576]),
            (format!("{pre}mlp.gate_proj.weight"), vec![1536, 576]),
            (format!("{pre}mlp.up_proj.weight"), vec![1536, 576]),
            (format!("{pre}mlp.down_proj.weight"), vec![576, 1536]),
            (format!("{pre}input_layernorm.weight"), vec![576]),
            (format!("{pre}post_attention_layernorm.weight"), vec![576]),
        ]);
    }
    // safetensors 容器没有 arch 元数据（E7 分歧个案的载体）。
    let idx = index(to_map(items), json!({}), "safetensors");
    let st = resolve_weight_structure(&idx);
    assert_eq!(st.n_layers, 30);
    assert_eq!(st.layer_kinds["attention-like+mlp-like+norm-like"], 30);
    assert_eq!(st.n_unmapped, 0);
    assert_eq!(st.architecture, "?", "容器无 architecture 元数据");
    assert_eq!(st.vocab_size, 49152, "safetensors 词表回退取 dims[0]");
    // 已知边界（E7 双列记载、未裁定）：宽度推断取全部 2-D 张量 dims[-2] 最大值，
    // HF [out,in] 命名下 embed_tokens [49152,576] 胜出 ⇒ 49152。移植保持行为不变。
    assert_eq!(st.width, 49152, "宽度边界：embed_tokens 的 dims[-2] 成为最大值（已知边界）");
    assert_eq!(st.heads, None, "无 arch 元数据 ⇒ 头数缺失（null = 缺失，不是错值）");
}

// ---------------------------------------------------------------------------
// 归并规则边界
// ---------------------------------------------------------------------------

#[test]
fn merge_rule_edges_are_data_driven() {
    // attn_gate 的角色由同层有无融合 QKV 决定（数据里的上下文规则，两个分支都测）。
    let build = |with_qkv: bool| {
        let mut items = vec![("token_embd.weight".to_string(), vec![64, 32])];
        items.push(("blk.0.attn_gate.weight".to_string(), vec![64, 32]));
        if with_qkv {
            items.push(("blk.0.attn_qkv.weight".to_string(), vec![64, 192]));
        }
        items.push(("blk.0.attn_norm.weight".to_string(), vec![64]));
        index(to_map(items), json!({"general.architecture": "llama"}), "gguf")
    };
    let with = resolve_weight_structure(&build(true));
    assert!(with.layers[0].blocks.contains_key("ssm-like"),
            "同层有 attn_qkv ⇒ attn_gate 归 ssm-like");
    let without = resolve_weight_structure(&build(false));
    assert!(without.layers[0].blocks.contains_key("attention-like"),
            "同层无 attn_qkv ⇒ attn_gate 归 attention-like");

    // norm 优先于 attn_ 前缀：attn_q_norm 含 "norm" ⇒ norm-like。
    let idx = index(
        to_map(vec![("token_embd.weight".to_string(), vec![64, 32]),
                    ("blk.0.attn_q_norm.weight".to_string(), vec![64]),
                    ("blk.0.attn_q.weight".to_string(), vec![64, 64])]),
        json!({"general.architecture": "llama"}),
        "gguf",
    );
    let st = resolve_weight_structure(&idx);
    assert!(st.layers[0].blocks.contains_key("norm-like"));
    assert!(st.layers[0].blocks.contains_key("attention-like"));

    // 未认领张量：进 unmapped，但参数量仍计入（与 Python 一致）。
    let idx = index(
        to_map(vec![("token_embd.weight".to_string(), vec![64, 32]),
                    ("mystery_tensor".to_string(), vec![7, 7])]),
        json!({"general.architecture": "llama"}),
        "gguf",
    );
    let st = resolve_weight_structure(&idx);
    assert_eq!(st.n_unmapped, 1);
    assert_eq!(st.unmapped, vec!["mystery_tensor".to_string()]);
    assert_eq!(st.n_params, 64 * 32 + 49, "n_params 含未认领张量");
}

/// 真实 GGUF 容器能力：Atlas 直接读仓库里真实 GGUF 夹具的**头部**（不读载荷）→ 结构。
#[test]
fn reads_real_gguf_header_and_computes_structure() {
    let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../atlas_runtime/fixtures/");
    let mixtral = read_gguf_index(format!("{base}moe_mixtral.gguf")).expect("读 moe_mixtral.gguf 头");
    assert_eq!(mixtral.kind, "gguf");
    assert!(!mixtral.tensors.is_empty(), "应解析出张量");
    let st = resolve_weight_structure(&mixtral);
    assert!(st.n_params > 0, "参数量 > 0");
    assert!(st.is_moe, "moe_mixtral 应判为 MoE");

    let llama = read_gguf_index(format!("{base}dense_llama.gguf")).expect("读 dense_llama.gguf 头");
    let dl = resolve_weight_structure(&llama);
    assert!(dl.n_params > 0 && !dl.is_moe, "dense_llama 应为非 MoE 且参数量 > 0");
}

/// 所有提交的真实 GGUF 夹具都应被规则**完全分类**（unmapped=0）且 MoE 判定正确。
#[test]
fn all_committed_gguf_fixtures_classify_completely() {
    let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../atlas_runtime/fixtures/");
    for (name, expect_moe) in [
        ("dense_llama", false),
        ("gpt2_style", false),
        ("mixed_qwen35", false),
        ("moe_mixtral", true),
    ] {
        let idx = read_gguf_index(format!("{base}{name}.gguf")).unwrap_or_else(|e| panic!("{name}: {e}"));
        let st = resolve_weight_structure(&idx);
        assert_eq!(st.n_unmapped, 0, "{name}: 真实 GGUF 命名应全被规则覆盖");
        assert_eq!(st.is_moe, expect_moe, "{name}: MoE 判定");
        assert!(st.n_params > 0, "{name}: 参数量 > 0");
        let role_sum: i64 = params_by_role(&st).values().sum();
        assert_eq!(role_sum, st.n_params, "{name}: 各角色之和 == n_params（无 other 残差）");
    }
}

// ---------------------------------------------------------------------------
// GGUF 张量的 ggml 类型号
// ---------------------------------------------------------------------------

/// 造一个最小 GGUF 头部：若干张量，带 ggml 类型号与形状。
fn gguf_header_bytes(tensors: &[(u32, u64)]) -> Vec<u8> {
    let mut bytes: Vec<u8> = Vec::new();
    bytes.extend_from_slice(b"GGUF");
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    for (index, (kind, dims)) in tensors.iter().enumerate() {
        let name = format!("blk.{index}.weight");
        bytes.extend_from_slice(&(name.len() as u64).to_le_bytes());
        bytes.extend_from_slice(name.as_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&dims.to_le_bytes());
        bytes.extend_from_slice(&kind.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
    }
    bytes
}

#[test]
fn gguf_tensor_types_are_reported() {
    let path = std::env::temp_dir().join(format!("atlas-weights-gguf-types-{}.gguf", std::process::id()));
    std::fs::write(&path, gguf_header_bytes(&[(2, 32), (15, 256)])).expect("写临时 GGUF 头部");
    let types = read_gguf_tensor_types(&path).expect("读 GGUF 张量类型号");
    let index = read_gguf_index(&path).expect("读 GGUF 索引");
    let _ = std::fs::remove_file(&path);
    assert_eq!(types.get("blk.0.weight"), Some(&2));
    assert_eq!(types.get("blk.1.weight"), Some(&15));
    assert_eq!(index.tensors.get("blk.1.weight"), Some(&vec![256]));
}

/// 元数据缺失的三字段必须表达为 null（不是 0）：0 个注意力头 / 0 个 KV 头 /
/// 上下文长度 0 都不是合法语义 ⇒ 缺失只能是 None（序列化为 null）。
/// 同一份索引同时证明 n_experts=0 与 is_moe=false 出自同一批证据，是自洽的
/// 非 MoE 声明，因此 n_experts 保留整数形态。
#[test]
fn missing_attention_metadata_is_null_not_zero() {
    let idx = index(
        to_map(vec![
            ("model.embed_tokens.weight".to_string(), vec![128, 64]),
            ("model.layers.0.self_attn.q_proj.weight".to_string(), vec![64, 64]),
            ("model.layers.0.self_attn.k_proj.weight".to_string(), vec![64, 64]),
            ("model.layers.0.self_attn.v_proj.weight".to_string(), vec![64, 64]),
            ("model.layers.0.self_attn.o_proj.weight".to_string(), vec![64, 64]),
            ("model.layers.0.mlp.gate_proj.weight".to_string(), vec![128, 64]),
            ("model.layers.0.mlp.up_proj.weight".to_string(), vec![128, 64]),
            ("model.layers.0.mlp.down_proj.weight".to_string(), vec![64, 128]),
            ("model.norm.weight".to_string(), vec![64]),
        ]),
        json!({"general.architecture": "probe"}),
        "safetensors",
    );
    let st = resolve_weight_structure(&idx);
    assert_eq!(st.heads, None, "缺 attention.head_count ⇒ null（不折成 0）");
    assert_eq!(st.kv_heads, None, "缺 attention.head_count_kv ⇒ null（不折成 0）");
    assert_eq!(st.context_length, None, "缺 context_length ⇒ null（不折成 0）");
    let doc = serde_json::to_value(&st).expect("结构必须可序列化");
    assert!(doc["heads"].is_null(), "线级形态：heads 必须是 null");
    assert!(doc["kv_heads"].is_null(), "线级形态：kv_heads 必须是 null");
    assert!(doc["context_length"].is_null(), "线级形态：context_length 必须是 null");
    assert!(!st.is_moe, "无专家证据 ⇒ is_moe=false");
    assert_eq!(st.n_experts, 0, "无专家证据 ⇒ n_experts=0（自洽的非 MoE 声明，不是折叠）");
}
