//! 权重容器的索引级事实与结构对象的类型定义。
//!
//! 输入是 `atlas.weight_index/1`（张量名 + 形状 + 扁平元数据，**不含张量载荷**）；
//! 输出是 `atlas.weight_structure/1`（层 / 每层模块 / 角色 / 层类型分布 / 宽度 /
//! 专家数 / 参数量）。规则集的数据形态也在此（与 `data/weight_structure_rules.json` 同形）。

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;
// ---------------------------------------------------------------------------
// 数据类型
// ---------------------------------------------------------------------------

/// 输入：容器索引（`atlas.weight_index/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct WeightIndex {
    /// 固定为 [`crate::schema::SCHEMA_WEIGHT_INDEX`]。
    pub schema: String,
    /// 工件来源（路径 / 目录）。
    #[serde(default)]
    pub origin: String,
    /// 容器类型：`gguf` / `safetensors`（只影响词表形状回退时取哪个维度）。
    #[serde(default)]
    pub kind: String,
    /// 扁平元数据（GGUF KV / safetensors 的 `__metadata__`）。
    #[serde(default)]
    pub metadata: BTreeMap<String, Value>,
    /// 张量名 → 形状（ggml ne 维度或 HF [out, in] 维度，原样）。
    #[serde(default)]
    pub tensors: BTreeMap<String, Vec<i64>>,
}

/// 输出：结构声明（`atlas.weight_structure/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct WeightStructure {
    /// 固定为 [`crate::schema::SCHEMA_WEIGHT_STRUCTURE`]。
    pub schema: String,
    /// 来源（原样回传）。
    pub origin: String,
    /// 容器类型（原样回传）。
    pub kind: String,
    /// 架构名（元数据 `general.architecture` / `architecture`，缺 = `?`）。
    pub architecture: String,
    /// 层数（最大层号 + 1；无层 = 0）。
    pub n_layers: usize,
    /// 参数量（**全部**张量，含未认领的）。
    pub n_params: i64,
    /// 宽度（元数据优先，否则形状推断）。
    pub width: i64,
    /// 注意力头数（元数据事实；元数据缺该键 ⇒ null）。
    pub heads: Option<i64>,
    /// KV 头数（元数据事实；元数据缺该键 ⇒ null）。
    pub kv_heads: Option<i64>,
    /// 上下文长度（元数据事实；元数据缺该键 ⇒ null）。
    pub context_length: Option<i64>,
    /// 词表大小（元数据优先，否则从 embedding/head 张量形状推）。
    pub vocab_size: i64,
    /// 是否 MoE（有编号专家块或元数据自报专家数）。
    pub is_moe: bool,
    /// 专家数（编号专家块的最大值优先，否则元数据）。
    pub n_experts: i64,
    /// 层类型分布：角色组合 → 层数。
    pub layer_kinds: BTreeMap<String, i64>,
    /// 逐层结构（按层号升序）。
    pub layers: Vec<StructureLayer>,
    /// 根级块（embed/lm_head/norm 等无层号张量按角色聚合）。
    pub root_blocks: BTreeMap<String, i64>,
    /// 未认领张量名（截断到 64 条，与 Python 一致）。
    pub unmapped: Vec<String>,
    /// 未认领张量总数。
    pub n_unmapped: usize,
    /// 标量元数据回片（前 60 条，与 Python 一致）。
    pub meta: BTreeMap<String, Value>,
}

/// 一层：块集合 + 归并参数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct StructureLayer {
    /// 层号。
    pub index: i64,
    /// 角色块（`moe-expert#N` 按专家号分键）。
    pub blocks: BTreeMap<String, StructureBlock>,
    /// 本层参数量。
    pub params: i64,
    /// 块数。
    pub n_blocks: usize,
    /// 本层出现的角色（去重排序）。
    pub role_kinds: Vec<String>,
}

/// 一个角色块。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct StructureBlock {
    /// 角色。
    pub role: String,
    /// 参数量。
    pub params: i64,
    /// 张量数。
    pub n_tensors: usize,
    /// 张量名（归并前顺序）。
    pub tensors: Vec<String>,
}

// ---------------------------------------------------------------------------
// 规则数据（data/weight_structure_rules.json 的 Rust 形态）
// ---------------------------------------------------------------------------

/// 整份规则集。
#[derive(Debug, Clone, Deserialize)]
pub struct RuleSet {
    /// 模式自描述 schema。
    pub schema: String,
    /// 有序名称模式表：先命中先赢（与 Python `_COMPILED` 同序）。
    pub name_patterns: Vec<NamePattern>,
    /// 有序归并规则：先命中先赢（复刻 Python 的 if-elif 链）。
    pub merge_rules: Vec<MergeRule>,
    /// 元数据字段 → 候选键（按序；`_meta_pick` 对每个键先试 `<arch>.<key>` 再试 `<key>`）。
    pub field_keys: BTreeMap<String, Vec<String>>,
    /// 家族文档表（信息性；引擎不读它做判断）。
    pub family_docs: BTreeMap<String, Value>,
    /// 词表回退时检查的张量名（按序）。
    pub vocab_fallback_names: Vec<String>,
}

/// 一条名称模式。
#[derive(Debug, Clone, Deserialize)]
pub struct NamePattern {
    /// 稳定 id（数据内唯一）。
    pub id: String,
    /// 来源表（`weights` / `weights_families`，供追溯）。
    #[serde(default)]
    pub source: String,
    /// 正则（Python `re.match` 语义；模式自带 `^` 锚点）。
    pub regex: String,
    /// 角色候选（层内张量的最终角色由归并规则定；根级张量直接用这个）。
    pub role: String,
    /// 层号捕获组所在的组号；0 = 根级张量。
    pub layer_group: usize,
    /// 专家组号（Python 侧的死者字段，保留仅供追溯）。
    #[serde(default)]
    pub expert_group: usize,
}

/// 一条归并规则（数据化的 if-elif 分支）。
#[derive(Debug, Clone, Deserialize)]
pub struct MergeRule {
    /// 稳定 id。
    pub id: String,
    /// 全部满足才命中（AND）。
    #[serde(default)]
    pub when: Vec<Predicate>,
    /// 命中后的角色（与 `role_if_layer` 二选一）。
    #[serde(default)]
    pub role: Option<String>,
    /// 上下文分支：层上下文谓词（如「同层有 attn_qkv 开头的 disc」）。
    #[serde(default)]
    pub role_if_layer: Option<LayerContext>,
    /// 层上下文满足时的角色。
    #[serde(default)]
    pub then_role: Option<String>,
    /// 层上下文不满足时的角色。
    #[serde(default)]
    pub else_role: Option<String>,
    /// 专家号来源：`sub_matches:<组号>`（从本规则的 `sub_matches` 谓词捕获组取）。
    #[serde(default)]
    pub expert_key: Option<String>,
    /// 为什么（对应 Python 原链的哪一条）。
    #[serde(default)]
    pub note: String,
}

/// 层上下文谓词（按层计算一次）。
#[derive(Debug, Clone, Deserialize)]
pub struct LayerContext {
    /// 本层是否存在以该前缀开头的 disc。
    pub layer_has_disc_starts_with: String,
}

/// 标量谓词（数据形态；`untagged` 单键结构体）。
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum Predicate {
    /// tail 以某前缀开头。
    TailStartsWith {
        /// 前缀字面量，按字节比较且区分大小写。
        tail_starts_with: String,
    },
    /// tail 包含某子串。
    TailContains {
        /// 子串字面量，按字节包含判断。
        tail_contains: String,
    },
    /// tail 在某集合内。
    TailIn {
        /// 候选集合，按整串相等判断；空集合无人命中。
        tail_in: Vec<String>,
    },
    /// disc 包含某子串。
    DiscContains {
        /// 子串字面量，按 disc 的字节包含判断。
        disc_contains: String,
    },
    /// disc 以某后缀结尾。
    DiscEndsWith {
        /// 后缀字面量，按 disc 的字节结尾判断。
        disc_ends_with: String,
    },
    /// sub 匹配某正则（可带捕获组）。
    SubMatches {
        /// 正则模式，对 sub 做匹配；模式无法编译即视为不匹配。
        sub_matches: String,
    },
    /// 任一子谓词满足。
    Any {
        /// 子谓词列表，任一满足即成立；空列表恒不成立。
        any: Vec<Predicate>,
    },
    /// 子谓词不满足。
    Not {
        /// 被取反的子谓词。
        not: Box<Predicate>,
    },
}
