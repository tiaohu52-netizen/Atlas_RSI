use atlas_foundry::{Architecture, TruthRow};

use crate::contract::{canonical, sha256_text};
use crate::rsi::tasks::Rng;

use super::contract::{
    PlantedWeight, TopologyRealCertificate, TopologyRealRequest, LOSS_RELEVANCE_NONE,
    MAX_PLANT_ENTRIES, PARAMS_FICTIONAL,
};
use super::topology_meta::{unmodeled_gaps, TopologyMeta};

/// 行幅度种植：每行一个幅度，行内交替 ±幅度；`mean_abs` = 行幅度均值（构造真值）。
pub(crate) fn plant_row_magnitude(rows: usize, cols: usize, rng: &mut Rng) -> (Vec<f64>, f64) {
    let mut data = Vec::with_capacity(rows * cols);
    let mut total = 0.0;
    for row in 0..rows {
        let magnitude = 0.5 + 0.5 * rng.below(5) as f64;
        total += magnitude;
        for column in 0..cols {
            let sign = if (row + column) % 2 == 0 { 1.0 } else { -1.0 };
            data.push(sign * magnitude);
        }
    }
    (data, total / rows as f64)
}

/// 在真实拓扑上种植 layer-0 注意力 / FFN 的虚构权重（embedding 不取），给构造真值。
/// MLA 用潜投影张量名（q_a/q_b/kv_a/kv_b/o）；layer-0 为 dense 层时用 intermediate宽，
/// 为 MoE 层时用专家宽（experts.0）。单张量超 [`MAX_PLANT_ENTRIES`] 跳过（内存界）。
pub(super) fn plant_layer0(
    architecture: &Architecture,
    meta: &TopologyMeta,
    seed: u64,
) -> (Vec<PlantedWeight>, Vec<TruthRow>, usize) {
    let first = &architecture.blocks[0];
    let hidden = first.d_model as usize;
    let heads = first.heads as usize;
    let kv_heads = first.kv_heads.unwrap_or(first.heads) as usize;
    let head_dim = meta.head_dim as usize;
    let mut rng = Rng::new(seed);
    let mut shapes: Vec<(String, usize, usize)> = Vec::new();
    let attn = "model.layers.0.self_attn";
    if first.attention_kind == "linear" {
        // 线性注意力层（DeltaNet/KDA）参数结构未建模：不种虚构 q/k/v/o 冒充，仅种 FFN。
    } else if let Some(kv_lora) = meta.kv_lora_rank {
        let kv_lora = kv_lora as usize;
        let qk_nope = match meta.qk_nope_head_dim { Some(v) => v as usize, None => 0 };
        let qk_rope = match meta.qk_rope_head_dim { Some(v) => v as usize, None => 0 };
        let v_head = match meta.v_head_dim { Some(v) => v as usize, None => 0 };
        let q_dim = heads * (qk_nope + qk_rope);
        if let Some(q_lora) = meta.q_lora_rank {
            let q_lora = q_lora as usize;
            shapes.push((format!("{attn}.q_a_proj.weight"), q_lora, hidden));
            shapes.push((format!("{attn}.q_b_proj.weight"), q_dim, q_lora));
        } else {
            shapes.push((format!("{attn}.q_proj.weight"), q_dim, hidden));
        }
        shapes.push((format!("{attn}.kv_a_proj_with_mqa.weight"), kv_lora + qk_rope, hidden));
        shapes.push((format!("{attn}.kv_b_proj.weight"), heads * (qk_nope + v_head), kv_lora));
        shapes.push((format!("{attn}.o_proj.weight"), hidden, heads * v_head));
    } else {
        shapes.push((format!("{attn}.q_proj.weight"), heads * head_dim, hidden));
        shapes.push((format!("{attn}.k_proj.weight"), kv_heads * head_dim, hidden));
        shapes.push((format!("{attn}.v_proj.weight"), kv_heads * head_dim, hidden));
        shapes.push((format!("{attn}.o_proj.weight"), hidden, heads * head_dim));
    }
    // layer-0 FFN：dense 层（first_k_dense_replace>0 或无 MoE）用 intermediate；MoE 层用专家宽。
    let layer0_is_moe = first.moe.is_some();
    let ffn_width = if layer0_is_moe {
        meta.moe_intermediate_size.unwrap_or(meta.intermediate_size) as usize
    } else {
        meta.intermediate_size as usize
    };
    let mlp = if layer0_is_moe {
        "model.layers.0.mlp.experts.0"
    } else {
        "model.layers.0.mlp"
    };
    shapes.push((format!("{mlp}.gate_proj.weight"), ffn_width, hidden));
    shapes.push((format!("{mlp}.up_proj.weight"), ffn_width, hidden));
    shapes.push((format!("{mlp}.down_proj.weight"), hidden, ffn_width));
    let total_shapes = shapes.len();
    let mut weights = Vec::new();
    let mut truth_rows = Vec::new();
    for (name, rows, cols) in shapes {
        if rows * cols > MAX_PLANT_ENTRIES {
            continue;
        }
        let (data, mean_abs) = plant_row_magnitude(rows, cols, &mut rng);
        let digest = sha256_text(&canonical(&data));
        weights.push(PlantedWeight {
            name: name.clone(),
            rows,
            cols,
            mean_abs_truth: mean_abs,
            data_digest: digest,
        });
        truth_rows.push(TruthRow {
            quantity: "mean_abs".into(),
            location: name,
            expected_value: mean_abs,
            tolerance: 1e-9 * (1.0 + mean_abs.abs()),
            tolerance_source: "f64_mean_accumulation".into(),
            derivation: Some("行幅度种植：mean_abs = 行幅度均值（构造即真值）".into()),
        });
    }
    (weights, truth_rows, total_shapes)
}

pub(super) fn certificate(
    request: &TopologyRealRequest,
    architecture: &Architecture,
    meta: &TopologyMeta,
) -> TopologyRealCertificate {
    let topology_digest = sha256_text(&canonical(&(architecture, meta)));
    TopologyRealCertificate {
        schema: "atlas.topology_real_certificate/1".into(),
        topology_source: request.source.clone(),
        topology_digest,
        params_mode: PARAMS_FICTIONAL.into(),
        real_axes: vec![
            "hidden_size".into(),
            "num_attention_heads".into(),
            "num_key_value_heads".into(),
            "num_hidden_layers".into(),
            "intermediate_size".into(),
            "moe_intermediate_size".into(),
            "first_k_dense_replace".into(),
            "n_shared_experts".into(),
            "n_routed_experts".into(),
            "kv_lora_rank".into(),
            "layer_types".into(),
            "linear_attn_config".into(),
            "sliding_window".into(),
            "activation".into(),
            "norm_kind".into(),
            "norm_placement".into(),
            "vocab_size".into(),
            "tie_embeddings".into(),
            "moe".into(),
            "rope_theta".into(),
        ],
        fictional_axes: vec!["weight_values".into()],
        valid_claims: vec![
            "architecture_structural_readouts".into(),
            "weight_level_constructed_truth".into(),
        ],
        excluded_claims: {
            let mut excluded = vec![
                "behavioral_performance".into(),
                "activation_through_full_model".into(),
                "learned_functional_specialization".into(),
            ];
            for gap in unmodeled_gaps(meta) {
                excluded.push(gap);
            }
            if !unmodeled_gaps(meta).is_empty() {
                excluded.push("total_params_with_unmodeled_modules".into());
            }
            excluded
        },
        loss_relevance: LOSS_RELEVANCE_NONE.into(),
    }
}
