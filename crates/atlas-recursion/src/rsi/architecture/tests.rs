//! 拓扑真实测试：结构读数闭式精确、虚构种植构造真值独立重算、证书边界、复算。

use serde_json::{json, Map, Value};

use super::*;
use crate::rsi::tasks::Rng;

fn config() -> Map<String, Value> {
    json!({
        "hidden_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_hidden_layers": 2,
        "intermediate_size": 172,
        "hidden_act": "silu",
        "vocab_size": 256,
        "max_position_embeddings": 512,
        "tie_word_embeddings": false,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6
    })
    .as_object()
    .unwrap()
    .clone()
}

fn request() -> TopologyRealRequest {
    TopologyRealRequest {
        source: "synthetic-test-config（合成夹具，非真实模型）".into(),
        config: config(),
        seed: 7,
        bytes_per_element: 2,
    }
}

fn readout<'a>(report: &'a TopologyReal, quantity: &str) -> &'a ArchReadout {
    report
        .readouts
        .iter()
        .find(|r| r.quantity == quantity)
        .unwrap_or_else(|| panic!("缺读数 {quantity}"))
}

#[test]
fn structural_readouts_are_closed_form_exact() {
    let report = run_topology_real(&request()).unwrap();
    assert_eq!(report.meta.head_dim, 16);
    assert_eq!(readout(&report, "gqa_group_size").value, 2.0);
    assert_eq!(readout(&report, "kv_compression_ratio").value, 0.5);
    assert_eq!(readout(&report, "kv_cache_bytes_per_token_layer").value, 128.0);
    assert_eq!(readout(&report, "mha_cache_bytes_per_token_layer").value, 256.0);
    assert_eq!(readout(&report, "attention_params_per_block").value, 12288.0);
    assert_eq!(readout(&report, "ffn_params_per_block_total").value, 33024.0);
    assert_eq!(readout(&report, "embedding_params").value, 16384.0);
    assert_eq!(readout(&report, "total_params").value, 123712.0);
    assert_eq!(readout(&report, "rope_theta").value, 10000.0);
}

#[test]
fn moe_active_fraction_is_exact() {
    let mut req = request();
    req.config.insert("num_local_experts".into(), json!(8));
    req.config.insert("num_experts_per_tok".into(), json!(2));
    let report = run_topology_real(&req).unwrap();
    assert_eq!(readout(&report, "moe_active_fraction").value, 0.25);
    assert_eq!(readout(&report, "ffn_params_per_block_total").value, 8.0 * 33024.0);
    assert_eq!(readout(&report, "ffn_params_per_block_active").value, 2.0 * 33024.0);
    assert_eq!(report.architecture.blocks[0].kind, "moe");
}

/// 真实 Mixtral-8x7B-v0.1 架构对账：config 取自 HF transformers 文档与 Mixtral 论文表 1，
/// 总参独立复算应等于 HF 检查点张量总数 46,702,792,704（LLM Internals §13.3 逐位核对）。
#[test]
fn real_mixtral_config_matches_authoritative_param_count() {
    let config: Map<String, Value> = json!({
        "hidden_size": 4096,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "num_hidden_layers": 32,
        "intermediate_size": 14336,
        "hidden_act": "silu",
        "vocab_size": 32000,
        "max_position_embeddings": 32768,
        "tie_word_embeddings": false,
        "rope_theta": 1000000.0,
        "rms_norm_eps": 1e-5,
        "num_local_experts": 8,
        "num_experts_per_tok": 2
    })
    .as_object()
    .unwrap()
    .clone();
    let req = TopologyRealRequest {
        source: "mistralai/Mixtral-8x7B-v0.1（HF config，权威源）".into(),
        config,
        seed: 7,
        bytes_per_element: 2,
    };
    let report = run_topology_real(&req).unwrap();
    assert_eq!(readout(&report, "attention_params_per_block").value, 41_943_040.0);
    assert_eq!(readout(&report, "moe_router_params_per_block").value, 32_768.0);
    assert_eq!(readout(&report, "moe_active_fraction").value, 0.25);
    assert_eq!(readout(&report, "kv_compression_ratio").value, 0.25);
    assert_eq!(readout(&report, "gqa_group_size").value, 4.0);
    // 权威检查点总参（含路由器 / 双嵌入 / 末端 norm）。
    assert_eq!(readout(&report, "total_params").value, 46_702_792_704.0);
    assert!(topology_real_violations(&report).is_empty());
}

/// 真实 DeepSeek-V3 架构对账：MLA 潜压缩 + 256 路由专家（moe_intermediate_size=2048）
/// + 1 共享专家 + 前 3 dense 层 + noaux_tc 路由偏置。总参独立复算 = 671,026,419,200
/// （HF deepseek-ai/DeepSeek-V3 检查点张量总数，权威源）。
#[test]
fn real_deepseek_v3_mla_moe_matches_authoritative_param_count() {
    let config: Map<String, Value> = json!({
        "hidden_size": 7168, "num_attention_heads": 128, "num_key_value_heads": 128,
        "num_hidden_layers": 61, "intermediate_size": 18432, "moe_intermediate_size": 2048,
        "n_routed_experts": 256, "num_experts_per_tok": 8, "n_shared_experts": 1,
        "first_k_dense_replace": 3, "hidden_act": "silu", "vocab_size": 129280,
        "kv_lora_rank": 512, "q_lora_rank": 1536, "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64, "v_head_dim": 128, "scoring_func": "sigmoid",
        "topk_method": "noaux_tc", "tie_word_embeddings": false, "rms_norm_eps": 1e-6
    }).as_object().unwrap().clone();
    let req = TopologyRealRequest {
        source: "deepseek-ai/DeepSeek-V3（HF config，权威源）".into(),
        config, seed: 7, bytes_per_element: 2,
    };
    let report = run_topology_real(&req).unwrap();
    assert_eq!(report.architecture.blocks[0].attention_kind, "mla");
    assert_eq!(readout(&report, "dense_layers").value, 3.0);
    assert_eq!(readout(&report, "moe_layers").value, 58.0);
    // MLA KV cache = (kv_lora_rank 512 + qk_rope 64) * 2 = 1152 字节/token/层（潜压缩）。
    assert_eq!(readout(&report, "kv_cache_bytes_per_token_layer").value, 1152.0);
    assert_eq!(readout(&report, "total_params").value, 671_026_419_200.0);
    // 激活参数 ≈ 37.55B（top_k 8 + 1 共享 + 3 dense + 双嵌入）。
    assert_eq!(readout(&report, "active_params").value, 37_552_297_472.0);
    assert!(topology_real_violations(&report).is_empty());
}

/// 真实 DeepSeek-V3.2-Exp：V3 骨架（671,026,419,200 已验证）+ DSA 稀疏注意力索引器（全 61 层）。
/// 索引器权威 shard 头部形状：wq_b[8192,1536]+wk[128,7168]+weights_proj[64,7168]+k_norm(128*2)
/// = 13,959,424/层（FP8 weight_scale_inv 非参数不计）。total = 671,026,419,200 + 61*13,959,424
/// = 671,877,944,064；active = 37,552,297,472 + 851,524,864（索引器恒激活）= 38,403,822,336。
#[test]
fn real_deepseek_v32_dsa_indexer_matches_authoritative_shapes() {
    let config: Map<String, Value> = serde_json::from_str(include_str!("../../../fixtures/architectures/deepseek_v32_exp.json")).unwrap();
    let req = TopologyRealRequest { source: "deepseek-ai/DeepSeek-V3.2-Exp（HF config + shard 头部，权威源）".into(), config, seed: 7, bytes_per_element: 2 };
    let report = run_topology_real(&req).unwrap_or_else(|e| panic!("v32 导入失败：{}", e.reason()));
    assert!(report.undetermined.is_empty(), "V3.2 DSA 索引器应已建模，无 undetermined");
    assert_eq!(readout(&report, "sparse_indexer_params_per_block").value, 13_959_424.0, "DSA 索引器层0 权威形状");
    assert_eq!(readout(&report, "sparse_indexer_n_heads").value, 64.0);
    assert_eq!(readout(&report, "sparse_indexer_head_dim").value, 128.0);
    assert_eq!(readout(&report, "total_params").value, 671_877_944_064.0, "V3.2 = V3 骨架 + 61 层索引器");
    assert_eq!(readout(&report, "active_params").value, 38_403_822_336.0, "V3.2 激活（索引器恒激活）");
    assert!(topology_real_violations(&report).is_empty(), "V3.2 复算违例");
}

/// 真实 GLM-5（glm_moe_dsa）：MLA + MoE + DSA 索引器（与 DeepSeek-V3.2 同构，权威 shard 头部
/// 证实 wq_b[4096,2048]/wk[128,6144]/weights_proj[32,6144]/k_norm，索引器层0=9,371,904，全 78 层）。
/// 全 BF16（无 FP8）；LM total 权威对账 = total_size/2 − 76 个 F32 bias[256] 的 /2 高估 − MTP(层78,
/// 9,952,920,576，index 791 张量×已验证形状) = 743,911,218,432。
#[test]
fn real_glm5_dsa_indexer_matches_authoritative_total() {
    // glm5 与 glm51 拓扑逐字段同构（仅 transformers_version 异）→ 同权威 LM total。
    for (name, raw) in [
        ("glm5", include_str!("../../../fixtures/architectures/glm5.json")),
        ("glm51", include_str!("../../../fixtures/architectures/glm51.json")),
    ] {
        let config: Map<String, Value> = serde_json::from_str(raw).unwrap();
        let req = TopologyRealRequest { source: format!("zai-org/{name}（HF config + shard 头部，权威源）"), config, seed: 7, bytes_per_element: 2 };
        let report = run_topology_real(&req).unwrap_or_else(|e| panic!("{name} 导入失败：{}", e.reason()));
        assert!(report.undetermined.is_empty(), "{name} DSA 索引器应已建模消债，无 undetermined");
        assert_eq!(readout(&report, "sparse_indexer_params_per_block").value, 9_371_904.0, "{name} 索引器层0 权威形状");
        assert_eq!(readout(&report, "full_attention_layers").value, 78.0, "{name} 索引器作用全 78 层");
        assert_eq!(readout(&report, "total_params").value, 743_911_218_432.0, "{name} LM total 权威对账");
        assert!(topology_real_violations(&report).is_empty(), "{name} 复算违例");
    }
}

/// 真实 NVIDIA Nemotron-H-4B-Base（nemotron_h）：Mamba-2 mixer 块混合架构——
/// hybrid_override_pattern 52 层 = 24 Mamba('M') + 4 attention('*') + 24 MLP('-')，每层 1 norm。
/// 权威 shard 形状验证：Mamba 层0=72,749,392（in_proj 16496×3072+conv1d[9216,1,4]+A_log/D/dt_bias 112
/// +norm 7168+out_proj）、attention 层7 q/k/v/o=31,457,280、MLP 层5 relu2 两矩阵=75,497,472。
/// LM total = 24×mamba + 4×attn + 24×mlp + 52×hidden + final_norm + 2×embed = 4,489,223,040 = total_size/2。
#[test]
fn real_nemotron_h_mamba2_hybrid_matches_authoritative_total() {
    let config: Map<String, Value> = serde_json::from_str(include_str!("../../../fixtures/architectures/nemotron_h_4b.json")).unwrap();
    let req = TopologyRealRequest { source: "nvidia/Nemotron-H-4B-Base（HF config + shard 头部，权威源）".into(), config, seed: 7, bytes_per_element: 2 };
    let report = run_topology_real(&req).unwrap_or_else(|e| panic!("nemotron_h 导入失败：{}", e.reason()));
    assert!(report.undetermined.is_empty(), "Nemotron-H Mamba-2 应已建模消债，无 undetermined");
    assert_eq!(readout(&report, "mamba_layers").value, 24.0);
    assert_eq!(readout(&report, "hybrid_attention_layers").value, 4.0);
    assert_eq!(readout(&report, "hybrid_mlp_layers").value, 24.0);
    assert_eq!(readout(&report, "mamba_params_per_block").value, 72_749_392.0, "Mamba-2 层0 权威形状");
    assert_eq!(readout(&report, "attention_params_per_block").value, 31_457_280.0, "attention 层7 权威形状");
    assert_eq!(readout(&report, "total_params").value, 4_489_223_040.0, "Nemotron-H LM total = total_size/2");
    assert!(topology_real_violations(&report).is_empty(), "Nemotron-H 复算违例");
}

/// 真实 DeepSeek-V2-Lite：q_lora_rank=null 变体（q_proj 直投，无 q_a/q_b），2 共享专家，
/// softmax/greedy 路由（无偏置）。总参 = 15,706,484,224（权威源）。
#[test]
fn real_deepseek_v2_lite_null_q_lora_matches_authoritative() {
    let config: Map<String, Value> = json!({
        "hidden_size": 2048, "num_attention_heads": 16, "num_key_value_heads": 16,
        "num_hidden_layers": 27, "intermediate_size": 10944, "moe_intermediate_size": 1408,
        "n_routed_experts": 64, "num_experts_per_tok": 6, "n_shared_experts": 2,
        "first_k_dense_replace": 1, "hidden_act": "silu", "vocab_size": 102400,
        "kv_lora_rank": 512, "q_lora_rank": null, "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64, "v_head_dim": 128, "scoring_func": "softmax",
        "topk_method": "greedy", "tie_word_embeddings": false, "rms_norm_eps": 1e-6
    }).as_object().unwrap().clone();
    let req = TopologyRealRequest {
        source: "deepseek-ai/DeepSeek-V2-Lite（HF config，权威源）".into(),
        config, seed: 7, bytes_per_element: 2,
    };
    let report = run_topology_real(&req).unwrap();
    assert_eq!(readout(&report, "q_lora_rank").value, 0.0);
    assert_eq!(readout(&report, "total_params").value, 15_706_484_224.0);
    assert!(topology_real_violations(&report).is_empty());
}

/// 真实 Qwen3-30B-A3B：专家宽 moe_intermediate_size=768 ≠ intermediate_size=6144，
/// 无共享专家、无 dense 层（全 48 层 MoE）。总参 = 30,532,110,336（权威源）。
/// 回归缺口：旧导入器误用 intermediate_size 会膨胀到 ~233B。
#[test]
fn real_qwen3_30b_a3b_uses_moe_intermediate_size() {
    let config: Map<String, Value> = json!({
        "hidden_size": 2048, "num_attention_heads": 32, "num_key_value_heads": 4,
        "head_dim": 128, "num_hidden_layers": 48, "intermediate_size": 6144,
        "moe_intermediate_size": 768, "num_experts": 128, "num_experts_per_tok": 8,
        "hidden_act": "silu", "vocab_size": 151936, "tie_word_embeddings": false,
        "rms_norm_eps": 1e-6
    }).as_object().unwrap().clone();
    let req = TopologyRealRequest {
        source: "Qwen/Qwen3-30B-A3B（HF config，权威源）".into(),
        config, seed: 7, bytes_per_element: 2,
    };
    let report = run_topology_real(&req).unwrap();
    assert_eq!(readout(&report, "expert_intermediate_size").value, 768.0);
    assert_eq!(readout(&report, "dense_layers").value, 0.0);
    assert_eq!(readout(&report, "total_params").value, 30_532_110_336.0);
    assert!(topology_real_violations(&report).is_empty());
}

/// 真实 Kimi-K2：MLA + 384 路由专家 + 1 共享 + 前 1 dense 层。总参 = 1,026,408,232,448（≈1T，权威源）。
#[test]
fn real_kimi_k2_matches_authoritative_param_count() {
    let config: Map<String, Value> = json!({
        "hidden_size": 7168, "num_attention_heads": 64, "num_key_value_heads": 64,
        "num_hidden_layers": 61, "intermediate_size": 18432, "moe_intermediate_size": 2048,
        "n_routed_experts": 384, "num_experts_per_tok": 8, "n_shared_experts": 1,
        "first_k_dense_replace": 1, "hidden_act": "silu", "vocab_size": 163840,
        "kv_lora_rank": 512, "q_lora_rank": 1536, "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64, "v_head_dim": 128, "scoring_func": "sigmoid",
        "topk_method": "noaux_tc", "tie_word_embeddings": false, "rms_norm_eps": 1e-6
    }).as_object().unwrap().clone();
    let req = TopologyRealRequest {
        source: "moonshotai/Kimi-K2-Instruct（HF config，权威源）".into(),
        config, seed: 7, bytes_per_element: 2,
    };
    let report = run_topology_real(&req).unwrap();
    assert_eq!(readout(&report, "total_params").value, 1_026_408_232_448.0);
    assert!(topology_real_violations(&report).is_empty());
}

/// 真实 GLM-4.5：显式 head_dim=128 而 hidden=5120 不被 heads=96 整除——旧校验会误拒。
/// 导入须成功；config 权威总参 = 352,796,472,320（名义≈355B 为约数）。
#[test]
fn real_glm45_explicit_head_dim_imports_despite_non_divisible() {
    let config: Map<String, Value> = json!({
        "hidden_size": 5120, "num_attention_heads": 96, "num_key_value_heads": 8,
        "head_dim": 128, "num_hidden_layers": 92, "intermediate_size": 12288,
        "moe_intermediate_size": 1536, "n_routed_experts": 160, "num_experts_per_tok": 8,
        "n_shared_experts": 1, "first_k_dense_replace": 3, "hidden_act": "silu",
        "vocab_size": 151552, "tie_word_embeddings": false, "rms_norm_eps": 1e-5,
        "use_qk_norm": true
    }).as_object().unwrap().clone();
    let req = TopologyRealRequest {
        source: "zai-org/GLM-4.5（HF config，权威源）".into(),
        config, seed: 7, bytes_per_element: 2,
    };
    let report = run_topology_real(&req).unwrap();
    assert_eq!(report.meta.head_dim, 128);
    assert_eq!(readout(&report, "total_params").value, 352_796_495_872.0);
    assert!(topology_real_violations(&report).is_empty());
}

#[test]
fn planted_mean_abs_truth_recomputes_independently() {
    let report = run_topology_real(&request()).unwrap();
    let q = &report.planted_weights[0];
    assert_eq!(q.name, "model.layers.0.self_attn.q_proj.weight");
    assert_eq!((q.rows, q.cols), (64, 64));
    // 独立路径：从种植数据逐元素绝对值求和 / 元素数，对照构造真值（行幅度均值）。
    let mut rng = Rng::new(7);
    let (data, _) = plant_row_magnitude(q.rows, q.cols, &mut rng);
    let independent = data.iter().map(|x| x.abs()).sum::<f64>() / data.len() as f64;
    assert!(
        (independent - q.mean_abs_truth).abs() <= 1e-9 * (1.0 + q.mean_abs_truth),
        "独立重算 {independent} != 构造真值 {}",
        q.mean_abs_truth
    );
    // embedding 不取：种植张量里没有 embed_tokens。
    assert!(!report
        .planted_weights
        .iter()
        .any(|w| w.name.contains("embed_tokens")));
}

#[test]
fn certificate_bounds_claims_and_loss_is_irrelevant() {
    let report = run_topology_real(&request()).unwrap();
    let cert = &report.certificate;
    assert_eq!(cert.params_mode, PARAMS_FICTIONAL);
    assert_eq!(cert.loss_relevance, LOSS_RELEVANCE_NONE);
    assert!(cert.real_axes.contains(&"hidden_size".to_string()));
    assert_eq!(cert.fictional_axes, vec!["weight_values".to_string()]);
    assert!(cert
        .excluded_claims
        .contains(&"behavioral_performance".to_string()));
    assert!(cert
        .valid_claims
        .contains(&"architecture_structural_readouts".to_string()));
}

#[test]
fn tampered_readout_or_certificate_is_caught() {
    let report = run_topology_real(&request()).unwrap();
    let mut tampered = report.clone();
    tampered.readouts[0].value += 1.0;
    assert!(!topology_real_violations(&tampered).is_empty());
    let mut tampered = report.clone();
    tampered.certificate.loss_relevance = "performance".into();
    assert!(topology_real_violations(&tampered)
        .iter()
        .any(|v| v.contains("loss_relevance")));
    let mut tampered = report.clone();
    tampered.certificate.params_mode = "real_weights".into();
    assert!(topology_real_violations(&tampered)
        .iter()
        .any(|v| v.contains("params_mode")));
}

#[test]
fn import_refuses_missing_core_axis() {
    let mut req = request();
    req.config.remove("hidden_size");
    assert!(run_topology_real(&req).is_err());
    let mut req = request();
    req.config.insert("num_key_value_heads".into(), json!(3)); // 4 不能被 3 整除
    assert!(run_topology_real(&req).is_err());
}

#[test]
fn topology_real_is_replayable() {
    let report = run_topology_real(&request()).unwrap();
    assert!(
        topology_real_violations(&report).is_empty(),
        "{:?}",
        topology_real_violations(&report)
    );
}

/// 批量跨模型对账：15 个真实新开源模型 config（2025–2026，hf-mirror 下载，固化于
/// fixtures/architectures/）。总参/激活参数闭式复算锚点由独立官方计数验证
/// （DeepSeek-V3=671B、V2-Lite=15.7B、Kimi-K2=1T、Qwen3-30B=30.5B/235B=235B 见上方专项测试），
/// 本测试把整批锁成回归基线：任一公式漂移即捕获。覆盖 dense GQA / GPT-OSS MoE /
/// Qwen3-MoE（独立专家宽）/ GLM（显式 head_dim + 共享专家）/ MLA 潜压缩（DeepSeek/Kimi）。
#[test]
fn real_new_model_batch_cross_checks_authoritative_totals() {
    // (config 文件, 权威总参, 激活参数)
    let cases: &[(&str, u64, u64)] = &[
        ("deepseek_v3", 671_026_419_200, 37_552_297_472),
        ("deepseek_r1", 671_026_419_200, 37_552_297_472),
        ("deepseek_v2_lite", 15_706_484_224, 2_661_150_208),
        ("kimi_k2", 1_026_408_232_448, 32_861_500_928),
        ("glm45", 352_796_495_872, 33_630_932_992),
        ("glm45_air", 106_851_586_048, 13_423_464_448),
        ("gpt_oss_120b", 116_789_048_640, 5_710_443_840),
        ("gpt_oss_20b", 20_907_927_360, 4_186_416_960),
        ("qwen3_235b_a22b", 235_093_610_496, 22_190_739_456),
        ("qwen3_30b_a3b", 30_532_110_336, 3_353_020_416),
        ("qwen3_32b", 32_762_106_880, 32_762_106_880),
        ("qwen3_8b", 8_190_726_144, 8_190_726_144),
        ("qwen3_4b", 4_022_458_880, 4_022_458_880),
        ("phi4", 14_659_507_200, 14_659_507_200),
        ("qwen25_05b", 494_005_120, 494_005_120),
    ];
    let raws: &[(&str, &str)] = &[
        ("deepseek_v3", include_str!("../../../fixtures/architectures/deepseek_v3.json")),
        ("deepseek_r1", include_str!("../../../fixtures/architectures/deepseek_r1.json")),
        ("deepseek_v2_lite", include_str!("../../../fixtures/architectures/deepseek_v2_lite.json")),
        ("kimi_k2", include_str!("../../../fixtures/architectures/kimi_k2.json")),
        ("glm45", include_str!("../../../fixtures/architectures/glm45.json")),
        ("glm45_air", include_str!("../../../fixtures/architectures/glm45_air.json")),
        ("gpt_oss_120b", include_str!("../../../fixtures/architectures/gpt_oss_120b.json")),
        ("gpt_oss_20b", include_str!("../../../fixtures/architectures/gpt_oss_20b.json")),
        ("qwen3_235b_a22b", include_str!("../../../fixtures/architectures/qwen3_235b_a22b.json")),
        ("qwen3_30b_a3b", include_str!("../../../fixtures/architectures/qwen3_30b_a3b.json")),
        ("qwen3_32b", include_str!("../../../fixtures/architectures/qwen3_32b.json")),
        ("qwen3_8b", include_str!("../../../fixtures/architectures/qwen3_8b.json")),
        ("qwen3_4b", include_str!("../../../fixtures/architectures/qwen3_4b.json")),
        ("phi4", include_str!("../../../fixtures/architectures/phi4.json")),
        ("qwen25_05b", include_str!("../../../fixtures/architectures/qwen25_05b.json")),
    ];
    assert_eq!(cases.len(), raws.len());
    for ((name, total, active), (raw_name, raw)) in cases.iter().zip(raws) {
        assert_eq!(name, raw_name);
        let config: Map<String, Value> = serde_json::from_str(raw).unwrap();
        let req = TopologyRealRequest {
            source: format!("{name}（真实 HF config fixture）"),
            config,
            seed: 7,
            bytes_per_element: 2,
        };
        let report = run_topology_real(&req).unwrap_or_else(|e| panic!("{name} 导入失败：{}", e.reason()));
        assert_eq!(readout(&report, "total_params").value, *total as f64, "{name} 总参漂移");
        assert_eq!(readout(&report, "active_params").value, *active as f64, "{name} 激活参数漂移");
        assert!(topology_real_violations(&report).is_empty(), "{name} 复算违例");
    }
}

/// 2026 混合线性注意力世代批量对账（hf-mirror 下载，固化于 fixtures/architectures/）。
/// 纯 softmax（Kimi-K2.5 MLA / Step-3.5/3.7/5 滑窗+全注意力 GQA MoE）总参闭式精确；
/// 混合线性（Qwen3.5/3.6/3.8 Gated DeltaNet、Kimi-K3/Kimi-Linear KDA）线性层参数未建模 →
/// total_params 标 undetermined（三态纪律），只给可算子集 + 全注意力/线性层计数（结构事实）。
/// 公式正确性由 2025 官方计数专项测试独立验证；本测试锁 2026 批次的回归基线与诚实缺口标注。
#[test]
fn real_2026_hybrid_generation_batch_is_sound_and_honest() {
    // 纯 softmax / 已建模混合：精确总参锚点（独立权威验证）。
    // Kimi-K2.5=K2 架构（MLA，官方 1T）；Qwen3.8-27B 语言模型由 safetensors 逐张量形状独立验证。
    let exact: &[(&str, &str, u64)] = &[
        ("kimi_k25", include_str!("../../../fixtures/architectures/kimi_k25.json"), 1_026_408_232_448),
        ("qwen38_27b", include_str!("../../../fixtures/architectures/qwen38_27b.json"), 26_895_998_464),
    ];
    for (name, raw, total) in exact {
        let config: Map<String, Value> = serde_json::from_str(raw).unwrap();
        let req = TopologyRealRequest { source: (*name).into(), config, seed: 7, bytes_per_element: 2 };
        let report = run_topology_real(&req).unwrap_or_else(|e| panic!("{name} 导入失败：{}", e.reason()));
        assert_eq!(readout(&report, "total_params").value, *total as f64, "{name} 总参漂移");
        assert!(report.undetermined.is_empty(), "{name} 不应有 undetermined");
        assert!(topology_real_violations(&report).is_empty(), "{name} 复算违例");
    }
    // Qwen3.8-27B 混合结构核对：48 Gated DeltaNet 线性层 + 16 门控 GQA 全注意力层。
    let qwen38 = run_topology_real(&TopologyRealRequest {
        source: "qwen38_27b".into(),
        config: serde_json::from_str(include_str!("../../../fixtures/architectures/qwen38_27b.json")).unwrap(),
        seed: 7, bytes_per_element: 2,
    }).unwrap();
    assert_eq!(readout(&qwen38, "linear_attention_layers").value, 48.0);
    assert_eq!(readout(&qwen38, "full_attention_layers").value, 16.0);
    assert_eq!(readout(&qwen38, "linear_attention_params_per_block").value, 115_876_064.0);
    assert_eq!(readout(&qwen38, "attention_params_per_block").value, 104_858_112.0);

    // Gated DeltaNet 同族（Qwen3.5-4B/9B、Qwen3.6-35B）：线性层已建模 → total 定值、层计数核对。
    let deltanet: &[(&str, &str, u64, u64)] = &[
        ("qwen35_4b", include_str!("../../../fixtures/architectures/qwen35_4b.json"), 8, 24),
        ("qwen35_9b", include_str!("../../../fixtures/architectures/qwen35_9b.json"), 8, 24),
        ("qwen36_35b_a3b", include_str!("../../../fixtures/architectures/qwen36_35b_a3b.json"), 10, 30),
    ];
    for (name, raw, n_full, n_linear) in deltanet {
        let config: Map<String, Value> = serde_json::from_str(raw).unwrap();
        let req = TopologyRealRequest { source: (*name).into(), config, seed: 7, bytes_per_element: 2 };
        let report = run_topology_real(&req).unwrap_or_else(|e| panic!("{name} 导入失败：{}", e.reason()));
        assert!(report.undetermined.is_empty(), "{name} Gated DeltaNet 应已建模");
        assert!(report.readouts.iter().any(|r| r.quantity == "total_params"), "{name} 应有 total 定值");
        assert_eq!(readout(&report, "full_attention_layers").value, *n_full as f64, "{name} 全注意力层");
        assert_eq!(readout(&report, "linear_attention_layers").value, *n_linear as f64, "{name} 线性层");
        assert!(readout(&report, "linear_attention_params_per_block").value > 0.0, "{name} 线性层参数");
        assert!(topology_real_violations(&report).is_empty(), "{name} 复算违例");
    }

    // MiniMax-M2/M2.5/M2.7：纯 softmax GQA MoE（qk_norm 已建模，无索引器/线性）→ 可算。
    for (name, raw) in [
        ("minimax_m2", include_str!("../../../fixtures/architectures/minimax_m2.json")),
        ("minimax_m25", include_str!("../../../fixtures/architectures/minimax_m25.json")),
        ("minimax_m27", include_str!("../../../fixtures/architectures/minimax_m27.json")),
    ] {
        let config: Map<String, Value> = serde_json::from_str(raw).unwrap();
        let req = TopologyRealRequest { source: name.into(), config, seed: 7, bytes_per_element: 2 };
        let report = run_topology_real(&req).unwrap_or_else(|e| panic!("{name} 导入失败：{}", e.reason()));
        assert!(report.undetermined.is_empty(), "{name} 纯 softmax 应可算");
        assert_eq!(readout(&report, "moe_experts").value, 256.0, "{name} 专家数");
        assert!(topology_real_violations(&report).is_empty(), "{name} 复算违例");
    }

    // KDA 低秩门（Kimi-Linear-48B）：线性层已由权威 safetensors 形状逐位验证可建模 → total 精确。
    // 权威 total_parameters=49,122,681,728（层0 KDA=39,514,272）；active≈3B（A3B）。
    {
        let config: Map<String, Value> = serde_json::from_str(include_str!("../../../fixtures/architectures/kimi_linear_48b.json")).unwrap();
        let req = TopologyRealRequest { source: "kimi_linear_48b".into(), config, seed: 7, bytes_per_element: 2 };
        let report = run_topology_real(&req).unwrap_or_else(|e| panic!("kimi_linear 导入失败：{}", e.reason()));
        assert!(report.undetermined.is_empty(), "kimi_linear KDA 低秩门应已建模，无 undetermined");
        assert_eq!(readout(&report, "total_params").value, 49_122_681_728.0, "kimi_linear 权威 total 逐位匹配");
        assert_eq!(readout(&report, "active_params").value, 3_484_459_904.0, "kimi_linear 激活参数（A3B）");
        assert_eq!(readout(&report, "linear_attention_params_per_block").value, 39_514_272.0, "kimi_linear KDA 层0");
        assert_eq!(readout(&report, "full_attention_layers").value, 7.0, "kimi_linear 全注意力层");
        assert_eq!(readout(&report, "linear_attention_layers").value, 20.0, "kimi_linear 线性层");
        assert_eq!(readout(&report, "moe_layers").value, 26.0, "kimi_linear MoE 层");
        assert!(topology_real_violations(&report).is_empty(), "kimi_linear 复算违例");
    }

    // KDA 全秩门（Kimi-K3/K3.1，use_full_rank_gate=true，门投影结构不同）：线性层仍未建模 →
    // total undetermined + 可算子集 + 层计数（三态纪律，不拿低秩公式冒充全秩）。
    let kda: &[(&str, &str, u64, u64, u64, u64)] = &[
        ("kimi_k3", include_str!("../../../fixtures/architectures/kimi_k3.json"), 3_645_308_827_136, 24, 69, 92),
        ("kimi_k31_pro", include_str!("../../../fixtures/architectures/kimi_k31_pro.json"), 3_645_308_827_136, 24, 69, 92),
    ];
    for (name, raw, computable, n_full, n_linear, n_moe) in kda {
        let config: Map<String, Value> = serde_json::from_str(raw).unwrap();
        let req = TopologyRealRequest { source: (*name).into(), config, seed: 7, bytes_per_element: 2 };
        let report = run_topology_real(&req).unwrap_or_else(|e| panic!("{name} 导入失败：{}", e.reason()));
        assert!(report.undetermined.iter().any(|q| q == "total_params"), "{name} KDA 须标 total undetermined");
        assert!(!report.readouts.iter().any(|r| r.quantity == "total_params"), "{name} 不得给 total 定值冒充");
        assert_eq!(readout(&report, "computable_params_subset").value, *computable as f64, "{name} 可算子集漂移");
        assert_eq!(readout(&report, "full_attention_layers").value, *n_full as f64, "{name} 全注意力层");
        assert_eq!(readout(&report, "linear_attention_layers").value, *n_linear as f64, "{name} 线性层");
        assert_eq!(readout(&report, "moe_layers").value, *n_moe as f64, "{name} MoE 层");
        assert!(topology_real_violations(&report).is_empty(), "{name} 复算违例");
    }

    // 稀疏索引器前沿（DSA/QSA：DeepSeek-V4/V4.1、GLM-5/5.1/5.3/5.3-Flash、Qwen3.8-Flash-Next）：
    // 导入成功，异构索引器未建模 → total undetermined，索引器结构读数存在。
    // （glm5/glm51 已 DSA 同构建模精确，见 real_glm5_dsa_indexer 测试；glm53/glm53_flash 为
    // indexer_types 共享 + 融合 indexers_proj 异构实现，DSA 公式不适用，仍诚实标 undetermined。）
    for (name, raw) in [
        ("deepseek_v41_flash", include_str!("../../../fixtures/architectures/deepseek_v41_flash.json")),
        ("deepseek_v4_flash", include_str!("../../../fixtures/architectures/deepseek_v4_flash.json")),
        ("glm53", include_str!("../../../fixtures/architectures/glm53.json")),
        ("glm53_flash", include_str!("../../../fixtures/architectures/glm53_flash.json")),
        ("qwen38_flash_next", include_str!("../../../fixtures/architectures/qwen38_flash_next.json")),
    ] {
        let config: Map<String, Value> = serde_json::from_str(raw).unwrap();
        let req = TopologyRealRequest { source: name.into(), config, seed: 7, bytes_per_element: 2 };
        let report = run_topology_real(&req).unwrap_or_else(|e| panic!("{name} 导入失败：{}", e.reason()));
        assert!(report.undetermined.iter().any(|q| q == "total_params"), "{name} 索引器未建模须标 undetermined");
        assert!(report.readouts.iter().any(|r| r.quantity == "sparse_indexer_n_heads"), "{name} 应有索引器读数");
        assert!(topology_real_violations(&report).is_empty(), "{name} 复算违例");
    }

    // Step-3.5-Flash：头级门(g_proj=heads×hidden)+异构滑窗头(full=64/sliding=96)+quick_gelu 门控
    // +kv=num_attention_groups+packed MoE 全部权威形状接地。LM total（不含 MTP 3 模块）逐位对账：
    // LM 196,956,130,368 + MTP 3×809,390,336 + F32 router_bias 的 /2 高估 42×288=12,096
    // = total_size/2 = 199,384,313,472。full 层=12（heads64），sliding=33（heads96）。
    {
        let config: Map<String, Value> = serde_json::from_str(include_str!("../../../fixtures/architectures/step35_flash.json")).unwrap();
        let req = TopologyRealRequest { source: "stepfun-ai/Step-3.5-Flash（HF config + shard 头部，权威源）".into(), config, seed: 7, bytes_per_element: 2 };
        let report = run_topology_real(&req).unwrap_or_else(|e| panic!("step35 导入失败：{}", e.reason()));
        assert!(report.undetermined.is_empty(), "Step-3.5 头级门+异构滑窗应已建模，无 undetermined");
        assert_eq!(readout(&report, "full_attention_layers").value, 12.0, "Step-3.5 full 层");
        assert_eq!(readout(&report, "sliding_attention_layers").value, 33.0, "Step-3.5 sliding 层");
        assert_eq!(readout(&report, "sliding_attention_heads").value, 96.0, "Step-3.5 滑窗异构头数");
        assert_eq!(readout(&report, "attention_params_per_block").value, 75_759_872.0, "full 层注意力（heads64）");
        assert_eq!(readout(&report, "sliding_attention_params_per_block").value, 109_445_376.0, "sliding 层注意力（heads96）");
        assert_eq!(readout(&report, "total_params").value, 196_956_130_368.0, "Step-3.5 LM total 逐位对账");
        assert_eq!(readout(&report, "active_params").value, 11_987_323_968.0, "Step-3.5 激活参数");
        assert!(topology_real_violations(&report).is_empty(), "Step-3.5 复算违例");
    }

    // Step-3.7-Flash：text 骨架与 Step-3.5 逐字段同构（model_type step3p5），q_norm/k_norm 张量
    // 证实 use_qk_norm=true（config 漏声明，已按权威形状补接地）→ LM total 同 Step-3.5。
    {
        let config: Map<String, Value> = serde_json::from_str(include_str!("../../../fixtures/architectures/step37_flash.json")).unwrap();
        let req = TopologyRealRequest { source: "stepfun-ai/Step-3.7-Flash".into(), config, seed: 7, bytes_per_element: 2 };
        let report = run_topology_real(&req).unwrap_or_else(|e| panic!("step37 导入失败：{}", e.reason()));
        assert!(report.undetermined.is_empty(), "Step-3.7 应已建模，无 undetermined");
        assert_eq!(readout(&report, "total_params").value, 196_956_130_368.0, "Step-3.7 LM total 同 Step-3.5");
        assert!(topology_real_violations(&report).is_empty(), "Step-3.7 复算违例");
    }

    // Step-5-Preview：sparse_gqa 索引器（sparse_config，权威形状 18,940,736/层×23）+ 头级门
    // + kv=num_attention_groups=4 + head_dim192 + qk_norm + FP8 packed MoE 全部接地 → 消债精确。
    {
        let config: Map<String, Value> = serde_json::from_str(include_str!("../../../fixtures/architectures/step5_preview.json")).unwrap();
        let req = TopologyRealRequest { source: "stepfun-ai/Step-5-Preview".into(), config, seed: 7, bytes_per_element: 2 };
        let report = run_topology_real(&req).unwrap_or_else(|e| panic!("step5 导入失败：{}", e.reason()));
        assert!(report.undetermined.is_empty(), "Step-5 sparse_gqa 索引器应已建模消债，无 undetermined");
        assert_eq!(readout(&report, "sparse_indexer_params_per_block").value, 18_940_736.0, "Step-5 索引器层3 权威形状");
        assert_eq!(readout(&report, "sparse_indexer_n_heads").value, 16.0);
        assert_eq!(readout(&report, "kv_heads").value, 4.0, "Step-5 kv=num_attention_groups=4");
        assert_eq!(readout(&report, "full_attention_layers").value, 23.0, "Step-5 full 层（索引器作用层）");
        assert_eq!(readout(&report, "sliding_attention_layers").value, 69.0, "Step-5 sliding 层");
        // 权威验证：24 个 shard 头部逐张量汇总 LM 参数（层0-91+embed+norm+lm_head，排除 FP8
        // weight_scale_inv 与 vision/MTP 独立模块）= 598,476,053,952，与 Atlas 闭式输出逐位一致。
        assert_eq!(readout(&report, "total_params").value, 598_476_053_952.0, "Step-5 LM total 权威 shard 逐位对账");
        assert_eq!(readout(&report, "active_params").value, 27_111_185_856.0, "Step-5 激活参数");
        assert!(topology_real_violations(&report).is_empty(), "Step-5 复算违例");
    }
}

/// Step-3 config 未声明激活函数（无 hidden_act / swiglu_limits）→ 诚实拒绝（缺事实，不猜）。
#[test]
fn step3_without_activation_declaration_is_refused() {
    let raw = include_str!("../../../fixtures/architectures/step3.json");
    let config: Map<String, Value> = serde_json::from_str(raw).unwrap();
    let req = TopologyRealRequest { source: "step3".into(), config, seed: 7, bytes_per_element: 2 };
    let err = run_topology_real(&req).unwrap_err();
    assert!(err.reason().contains("hidden_act"), "应因缺激活声明拒绝：{}", err.reason());
}

/// 国外 + 国内其他开源模型广覆盖批量导入（hf-mirror 官方仓库，固化于 fixtures/architectures/）。
/// 全部须导入成功且复算自洽；含未建模机制（Mamba/CLA/索引器/线性）的诚实标 undetermined。
/// Spark-X2.6-4B 总参由 safetensors 逐张量形状独立验证 = 4,112,079,360（融合 q_k_v_proj + 每头门 + GeGLU）。
#[test]
fn broad_foreign_domestic_batch_imports_soundly() {
    let models: &[(&str, &str)] = &[
        ("spark_x26_4b", include_str!("../../../fixtures/architectures/spark_x26_4b.json")),
        ("spark_x26_17b", include_str!("../../../fixtures/architectures/spark_x26_17b.json")),
        ("gemma4_31b", include_str!("../../../fixtures/architectures/gemma4_31b.json")),
        ("mistral_small32", include_str!("../../../fixtures/architectures/mistral_small32.json")),
        ("nemotron3_nano4b", include_str!("../../../fixtures/architectures/nemotron3_nano4b.json")),
        ("nemotron3_nano30b", include_str!("../../../fixtures/architectures/nemotron3_nano30b.json")),
        ("nemotron3_ultra550b", include_str!("../../../fixtures/architectures/nemotron3_ultra550b.json")),
        ("nemotron35_lightning", include_str!("../../../fixtures/architectures/nemotron35_lightning.json")),
        ("phi4_mini", include_str!("../../../fixtures/architectures/phi4_mini.json")),
        ("jamba_reasoning3b", include_str!("../../../fixtures/architectures/jamba_reasoning3b.json")),
        ("olmo2_1b", include_str!("../../../fixtures/architectures/olmo2_1b.json")),
        ("granite41_3b", include_str!("../../../fixtures/architectures/granite41_3b.json")),
        ("command_a_plus", include_str!("../../../fixtures/architectures/command_a_plus.json")),
        ("hunyuan_a13b", include_str!("../../../fixtures/architectures/hunyuan_a13b.json")),
        ("baichuan_m2_32b", include_str!("../../../fixtures/architectures/baichuan_m2_32b.json")),
        ("internlm3_8b", include_str!("../../../fixtures/architectures/internlm3_8b.json")),
        ("minicpm5_2b", include_str!("../../../fixtures/architectures/minicpm5_2b.json")),
        ("minicpm_v47_35b", include_str!("../../../fixtures/architectures/minicpm_v47_35b.json")),
        ("ernie45_21b", include_str!("../../../fixtures/architectures/ernie45_21b.json")),
        ("yi15_9b", include_str!("../../../fixtures/architectures/yi15_9b.json")),
    ];
    for (name, raw) in models {
        let config: Map<String, Value> = serde_json::from_str(raw).unwrap();
        let req = TopologyRealRequest { source: (*name).into(), config, seed: 7, bytes_per_element: 2 };
        let report = run_topology_real(&req).unwrap_or_else(|e| panic!("{name} 导入失败：{}", e.reason()));
        assert!(topology_real_violations(&report).is_empty(), "{name} 复算违例：{:?}", topology_real_violations(&report));
    }
    // Spark-X2.6-4B 权威锚点（safetensors 验证）：dense GQA + 每头 sigmoid 门 + GeGLU，tie 嵌入。
    let spark = run_topology_real(&TopologyRealRequest {
        source: "spark_x26_4b".into(),
        config: serde_json::from_str(include_str!("../../../fixtures/architectures/spark_x26_4b.json")).unwrap(),
        seed: 7, bytes_per_element: 2,
    }).unwrap();
    assert_eq!(readout(&spark, "total_params").value, 4_112_079_360.0);
    assert!(spark.undetermined.is_empty(), "Spark 应可精确计算");
    // Mamba 混合（Nemotron-H / Jamba）：SSM 层未建模 → total undetermined。
    for name in ["nemotron3_nano30b", "jamba_reasoning3b"] {
        let raw = models.iter().find(|(n, _)| *n == name).unwrap().1;
        let config: Map<String, Value> = serde_json::from_str(raw).unwrap();
        let report = run_topology_real(&TopologyRealRequest { source: name.into(), config, seed: 7, bytes_per_element: 2 }).unwrap();
        assert!(report.undetermined.iter().any(|q| q == "mamba_ssm_layer_params"), "{name} 应标 Mamba 缺口");
    }
    // Hunyuan-A13B：跨层注意力共享（CLA）未建模 → total undetermined。
    let hunyuan = run_topology_real(&TopologyRealRequest {
        source: "hunyuan_a13b".into(),
        config: serde_json::from_str(include_str!("../../../fixtures/architectures/hunyuan_a13b.json")).unwrap(),
        seed: 7, bytes_per_element: 2,
    }).unwrap();
    assert!(hunyuan.undetermined.iter().any(|q| q == "cross_layer_attention_sharing"), "Hunyuan 应标 CLA 缺口");
}

/// 形状驱动精确拓扑：给定实际张量形状，用通用引擎算精确 total/active，覆盖 config 估计，
/// 并把「未建模机制」这类**参数假墙**清空（形状已给权威值，不是补 0）。total = Σ∏shape。
#[test]
fn weight_driven_topology_is_exact_and_clears_param_fake_walls() {
    let req = TopologyRealRequest {
        source: "shape-driven".into(),
        config: config(),
        seed: 7, bytes_per_element: 2,
    };
    let mut t: std::collections::BTreeMap<String, Vec<i64>> = std::collections::BTreeMap::new();
    t.insert("token_embd.weight".into(), vec![1000, 64]);
    t.insert("output_norm.weight".into(), vec![64]);
    t.insert("output.weight".into(), vec![1000, 64]);
    t.insert("blk.0.attn_q.weight".into(), vec![64, 64]);
    t.insert("blk.0.attn_k.weight".into(), vec![32, 64]);
    t.insert("blk.0.attn_v.weight".into(), vec![32, 64]);
    t.insert("blk.0.attn_output.weight".into(), vec![64, 64]);
    t.insert("blk.0.ffn_gate.weight".into(), vec![128, 64]);
    t.insert("blk.0.ffn_up.weight".into(), vec![128, 64]);
    t.insert("blk.0.ffn_down.weight".into(), vec![64, 128]);
    let expected_total: f64 = t.values().map(|d| d.iter().product::<i64>() as f64).sum();

    let report = run_topology_real_with_weights(&req, &t, 0).unwrap();
    assert!(report.undetermined.is_empty(), "形状已给精确值，参数假墙应清空");
    assert_eq!(readout(&report, "total_params").value, expected_total, "total = Σ张量形状（权威源，非 config 估计）");
    assert_eq!(readout(&report, "active_params").value, expected_total, "非 MoE：active = total");
    let v = topology_real_weight_violations(&report, &t, 0);
    assert!(v.is_empty(), "形状路径自洽复算: {v:?}");
}

/// 端到端真实文件能力：Atlas 自己读真实 `model.safetensors` 头部 → 精确拓扑参数。
/// 无 config 公式、无 model_type、无 Python 读取、无 undetermined 兜底。
#[test]
fn end_to_end_real_safetensors_to_exact_topology_params() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/foundry/artifacts/causal_head/model.safetensors"
    );
    let idx = atlas_weights::read_safetensors_index(path).expect("读取真实 safetensors 头部");
    let req = TopologyRealRequest { source: "real-file".into(), config: config(), seed: 7, bytes_per_element: 4 };
    let report = run_topology_real_with_weights(&req, &idx.tensors, 0).unwrap();
    assert!(report.undetermined.is_empty(), "真实形状给出精确值，无参数假墙");
    assert_eq!(readout(&report, "total_params").value, 24_736.0, "真实文件 Σ∏shape = 24736");
    assert!(topology_real_weight_violations(&report, &idx.tensors, 0).is_empty(), "端到端自洽");
}

/// Hyper-Connections（`hc_eps`）是真未建模参数：应标缺口，不得假装精确。
#[test]
fn hyper_connections_are_flagged_not_faked() {
    let mut cfg = config();
    cfg.insert("hc_eps".into(), json!(1e-6));
    let req = TopologyRealRequest { source: "hc".into(), config: cfg, seed: 7, bytes_per_element: 2 };
    let report = run_topology_real(&req).unwrap();
    assert!(report.undetermined.iter().any(|q| q == "hyper_connection_params"), "Hyper-Connections 应标结构缺口");
    assert!(!report.readouts.iter().any(|r| r.quantity == "total_params"), "有缺口时不得给 total 定值");
    assert!(topology_real_violations(&report).is_empty(), "标缺口报告仍自洽");
}

/// 形状路径证书一致性：缺口模块已由真实形状计入 → undetermined 清空且证书 excluded_claims 不再列它。
#[test]
fn weight_driven_topology_certificate_drops_resolved_gaps() {
    let mut cfg = config();
    cfg.insert("hc_eps".into(), json!(1e-6));
    let req = TopologyRealRequest { source: "hc-shape".into(), config: cfg, seed: 7, bytes_per_element: 2 };
    // 无形状：确实标 HC 缺口 + 证书列为排除项
    let plain = run_topology_real(&req).unwrap();
    assert!(plain.undetermined.iter().any(|q| q == "hyper_connection_params"));
    assert!(plain.certificate.excluded_claims.iter().any(|c| c == "hyper_connection_params"));

    let mut t: std::collections::BTreeMap<String, Vec<i64>> = std::collections::BTreeMap::new();
    t.insert("model.embed_tokens.weight".into(), vec![100, 32]);
    t.insert("model.norm.weight".into(), vec![32]);
    let report = run_topology_real_with_weights(&req, &t, 0).unwrap();
    assert!(report.undetermined.is_empty(), "形状给精确值，undetermined 清空");
    assert!(!report.certificate.excluded_claims.iter().any(|c| c == "hyper_connection_params"),
            "已计入的缺口不得再列为排除项（证书自洽）");
    assert!(report.readouts.iter().any(|r| r.quantity == "total_params"));
}

/// 形状驱动拓扑 + MoE + 量化标度：total 排除标度、active 按打包专家 top_k 折算（结构口径贯通）。
#[test]
fn weight_driven_topology_moe_with_scales_is_exact() {
    let req = TopologyRealRequest { source: "moe-shape".into(), config: config(), seed: 7, bytes_per_element: 2 };
    let mut t: std::collections::BTreeMap<String, Vec<i64>> = std::collections::BTreeMap::new();
    t.insert("model.embed_tokens.weight".into(), vec![100, 32]);
    t.insert("model.norm.weight".into(), vec![32]);
    t.insert("model.layers.0.moe.gate_proj.weight".into(), vec![4, 16, 32]);
    t.insert("model.layers.0.moe.up_proj.weight".into(), vec![4, 16, 32]);
    t.insert("model.layers.0.moe.down_proj.weight".into(), vec![4, 32, 16]);
    t.insert("model.layers.0.moe.gate.weight".into(), vec![4, 32]);
    t.insert("model.layers.0.share_expert.gate_proj.weight".into(), vec![16, 32]);
    t.insert("model.layers.0.moe.gate_proj.weight_scale_inv".into(), vec![4, 1]);
    let report = run_topology_real_with_weights(&req, &t, 2).unwrap();
    assert!(report.undetermined.is_empty(), "形状给精确值，无假墙");
    // total = 100*32 + 32 + 3*(4*16*32) + 4*32 + 16*32 = 10016（scale_inv [4,1] 排除）
    assert_eq!(readout(&report, "total_params").value, 10_016.0, "Σ∏shape 排除量化标度");
    // routed = 3*2048 = 6144；active = 10016 - 6144 + 6144*2/4 = 6944
    assert_eq!(readout(&report, "active_params").value, 6_944.0, "路由专家按 top_k2/4 折算");
    assert!(topology_real_weight_violations(&report, &t, 2).is_empty(), "自洽");
}