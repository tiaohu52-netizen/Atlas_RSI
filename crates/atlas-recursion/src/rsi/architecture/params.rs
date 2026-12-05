use super::topology_meta::TopologyMeta;

/// MLA（多头潜注意力）每层注意力参数：q_a/q_b（或直投 q）+ kv_a/kv_b + o + 两个潜向量 norm。
pub(super) fn mla_attention_params(hidden: u64, heads: u64, meta: &TopologyMeta) -> u64 {
    // 显式结构默认（discipline 裁定）：特征未在 config 声明 ⇒ 维度记 0（无此特征），参数量按无此特征计。
    let qk_nope = match meta.qk_nope_head_dim { Some(v) => v, None => 0 };
    let qk_rope = match meta.qk_rope_head_dim { Some(v) => v, None => 0 };
    let v_head = match meta.v_head_dim { Some(v) => v, None => 0 };
    let kv_lora = match meta.kv_lora_rank { Some(v) => v, None => 0 };
    let q_dim = heads * (qk_nope + qk_rope);
    let (q_params, q_norm) = match meta.q_lora_rank {
        Some(q_lora) => (hidden * q_lora + q_lora * q_dim, q_lora),
        None => (hidden * q_dim, 0),
    };
    let kv_a = hidden * (kv_lora + qk_rope);
    let kv_b = kv_lora * heads * (qk_nope + v_head);
    let o = heads * v_head * hidden;
    q_params + kv_a + kv_b + o + q_norm + kv_lora
}

/// Gated DeltaNet 线性注意力层参数（Qwen3.5/3.6/3.8，权威 safetensors 形状验证）：
/// in_proj_qkv(2*key_dim+value_dim) + in_proj_z(value_dim) + in_proj_a/b(nv) + conv1d(qkv_dim*kernel)
/// + out_proj(value_dim) + norm(value_head_dim) + A_log/dt_bias(nv)。
pub(super) fn gated_deltanet_params(hidden: u64, meta: &TopologyMeta) -> u64 {
    let key_dim = (match meta.linear_num_key_heads { Some(v) => v, None => 0 }) * (match meta.linear_key_head_dim { Some(v) => v, None => 0 });
    let value_dim = (match meta.linear_num_value_heads { Some(v) => v, None => 0 }) * (match meta.linear_value_head_dim { Some(v) => v, None => 0 });
    let nv = match meta.linear_num_value_heads { Some(v) => v, None => 0 };
    let kernel = match meta.linear_conv_kernel_dim { Some(v) => v, None => 0 };
    let qkv_dim = 2 * key_dim + value_dim;
    qkv_dim * hidden
        + value_dim * hidden
        + nv * hidden
        + nv * hidden
        + qkv_dim * kernel
        + value_dim * hidden
        + match meta.linear_value_head_dim { Some(v) => v, None => 0 }
        + nv
        + nv
}

/// 门控 GQA 全注意力层参数（Qwen3.5 attn_output_gate：q_proj 含 q+gate 双份 + QK-norm）。
pub(super) fn gated_gqa_params(hidden: u64, heads: u64, kv_heads: u64, head_dim: u64) -> u64 {
    let q = 2 * heads * head_dim * hidden;
    let k = kv_heads * head_dim * hidden;
    let v = kv_heads * head_dim * hidden;
    let o = heads * head_dim * hidden;
    q + k + v + o + 2 * head_dim
}

/// KDA 低秩门线性注意力层参数（Kimi-Linear，权威 safetensors 形状逐位验证：层0=39,514,272）。
/// q/k/v 各 nh*hd 投影 + conv1d(3*qkvd*kernel) + 低秩门(r=hd)：f_a/f_b 各 qkvd*r、
/// g_a/g_b 各 r*hidden + out_proj(hidden*qkvd) + norm(hd) + A_log/dt_bias(nh) + beta(qkvd)。
/// 全秩门变体（Kimi-K3 use_full_rank_gate）结构不同 → 不在此建模（undetermined）。
pub(super) fn kda_params(hidden: u64, meta: &TopologyMeta) -> u64 {
    // 显式结构默认（discipline 裁定）：特征未在 config 声明 ⇒ 维度记 0（无此特征），参数量按无此特征计。
    let nh = match meta.kda_num_heads { Some(v) => v, None => 0 };
    let hd = match meta.kda_head_dim { Some(v) => v, None => 0 };
    let kernel = match meta.linear_conv_kernel_dim { Some(v) => v, None => 0 };
    let qkvd = nh * hd;
    let r = hd;
    3 * qkvd * hidden
        + 3 * qkvd * kernel
        + nh * hidden
        + r * hidden
        + qkvd * r
        + r * hidden
        + qkvd * r
        + hidden * qkvd
        + hd
        + nh
        + qkvd
}

/// DSA 稀疏注意力索引器每层参数（DeepSeek-V3.2，权威 shard 头部形状逐位验证：层0=13,959,424）：
/// wq_b(index_n_heads*index_head_dim × q_lora_rank，从 MLA q 潜向量) + wk(index_head_dim × hidden)
/// + weights_proj(index_n_heads × hidden) + k_norm(weight+bias，2*index_head_dim)。
/// FP8 weight_scale_inv 是量化标度非模型参数，不计入（与 V3 骨架计数口径一致）。
pub(super) fn dsa_indexer_params(hidden: u64, meta: &TopologyMeta) -> u64 {
    // 显式结构默认（discipline 裁定）：特征未在 config 声明 ⇒ 维度记 0（无此特征），参数量按无此特征计。
    let nh = match meta.index_n_heads { Some(v) => v, None => 0 };
    let hd = match meta.index_head_dim { Some(v) => v, None => 0 };
    let q_lora = match meta.q_lora_rank { Some(v) => v, None => 0 };
    nh * hd * q_lora + hd * hidden + nh * hidden + 2 * hd
}

/// Step-5 sparse_gqa 索引器每层参数（权威 shard 头部形状逐位验证：层3=18,940,736）：
/// q(nh*proxy×hidden) + k(proxy×hidden) + z(proxy×hidden) + w(nh×hidden)
/// + q_norm(proxy) + k_norm(weight+bias，2*proxy) + ssmax_s(nh*provider_groups)。
pub(super) fn sparse_gqa_indexer_params(hidden: u64, meta: &TopologyMeta) -> u64 {
    let nh = match meta.index_n_heads { Some(v) => v, None => 0 };
    let proxy = match meta.index_head_dim { Some(v) => v, None => 0 };
    let groups = match meta.indexer_provider_groups { Some(v) => v, None => 0 };
    nh * proxy * hidden + 2 * proxy * hidden + nh * hidden + 3 * proxy + nh * groups
}

/// Nemotron-H Mamba-2 mixer 层参数（权威 shard 形状逐位验证：层0=72,749,392）：
/// in_proj(in_proj_dim×hidden) + conv1d(conv_dim×d_conv + conv_dim bias)
/// + A_log/D/dt_bias(各 nheads) + norm(d_inner) + out_proj(hidden×d_inner)。
/// d_inner=nheads*head_dim；conv_dim=d_inner+2*ngroups*d_state；in_proj_dim=2*d_inner+2*ngroups*d_state+nheads。
pub(super) fn mamba_layer_params(hidden: u64, meta: &TopologyMeta) -> u64 {
    let nh = match meta.mamba_num_heads { Some(v) => v, None => 0 };
    let hd = match meta.mamba_head_dim { Some(v) => v, None => 0 };
    let d_state = match meta.mamba_d_state { Some(v) => v, None => 0 };
    let ngroups = match meta.mamba_n_groups { Some(v) => v, None => 0 };
    let d_conv = match meta.mamba_d_conv { Some(v) => v, None => 4 };
    let d_inner = nh * hd;
    let conv_dim = d_inner + 2 * ngroups * d_state;
    let in_proj_dim = 2 * d_inner + 2 * ngroups * d_state + nh;
    in_proj_dim * hidden + conv_dim * d_conv + conv_dim + nh + nh + nh + d_inner + hidden * d_inner
}

/// 通用参数代数（Atlas 通用演算核心，不按模型名分支）：模型的参数结构 = 一组「参数块」。
/// 每块是 `per_block（= ∏维度）× multiplicity（块数）× 激活比例（active_num/active_den）`。
/// dense / MoE 路由 / attention / SSM / linear / indexer 在计数层完全同构，仅块的维度与选择不同；
/// role 只是分桶标签，不参与算术。加新机制 = 加不同的块数据，不改本循环。
#[derive(Debug, Clone)]
pub struct ParamBlock {
    /// 机制类别标签（`attn_full` / `ffn_routed` / `norm` 等），只作分桶标识，不参与 total / active 的算术。
    pub role: &'static str,
    /// 单个块的参数量：一个机制实例（一层注意力、一个专家、一个 norm 等）的维度乘积，单位参数个数。
    pub per_block: i128,
    /// 该块的副本数：层数、层数×专家数或 1，与 `per_block` 相乘得到该块的总参数。
    pub multiplicity: i128,
    /// 激活比例的分子：每前向实际激活的块内份额，取值域 0..=active_den；dense 块取 1。
    pub active_num: i128,
    /// 激活比例的分母：必须为正，`evaluate_params` 用它做整数除法；MoE 路由块取专家数。
    pub active_den: i128,
}

/// `evaluate_params` 的求值结果：两个 i128 计数，单位均为参数个数；计数范围是参与求值的参数块，embedding / lm_head 由调用方另行相加。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParamAggregate {
    /// 全量参数计数：对各块 `per_block × multiplicity` 求和，不做激活比例折算，单位参数个数。
    pub total: i128,
    /// 激活参数计数：对各块 `per_block × multiplicity × active_num / active_den` 求和，单位参数个数；每块先乘后除、向零截断。
    pub active: i128,
}

/// 一个求值循环处理全部机制：total = Σ per_block·mult；active = Σ per_block·mult·active_num/active_den。
pub fn evaluate_params(blocks: &[ParamBlock]) -> ParamAggregate {
    let mut total = 0i128;
    let mut active = 0i128;
    for b in blocks {
        let t = b.per_block * b.multiplicity;
        total += t;
        active += t * b.active_num / b.active_den;
    }
    ParamAggregate { total, active }
}
