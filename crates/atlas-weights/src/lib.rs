//! atlas-weights —— 权重容器索引上的结构事实与数学候选发现。
//!
//! `weights.structure` 保留既有数据化名称模式映射，作为兼容路径；`weights.discover`
//! 从匿名 tensor shape、数字坐标重复、矩阵缩并维兼容和 weight/scale 形状关系产生候选，
//! 不要求模型家族注册。名称只作定位与分组线索，不能单独证明模块角色。
//!
//! 两条路径都只消费索引级事实，不读取 tensor payload，也不推断前向行为。
//!
//! # 与 atlas-structure 的边界
//!
//! `atlas-structure` 识别**数据流结构**；本 crate 消费容器索引。`structure` 模式表
//! 是一种兼容证据来源；`discover` 不依赖家族表，可从形状重复和维度约束给出数学候选。
//! 名称只作为 locator 与候选分组线索，不能单独决定结构角色。两条路径都不互相依赖，
//! 也都不替代真实计算图、payload 解码或前向观测。
//!
//! # 输入/输出契约
//!
//! - 输入 `atlas.weight_index/1`：容器索引级事实（张量名 + 形状 + 扁平元数据），
//!   **不含任何张量载荷**（Python 侧的 `read_gguf_index` / safetensors header 读取即可产出）；
//! - 输出 `atlas.weight_structure/1`：层 / 每层模块 / 角色 / 层类型分布 / 宽度 / 专家数 /
//!   参数量（与 Python `resolve_structure` 的输出同形，供 `structure_to_declaration` 消费）。
//!
//! 行为保持（behavior-preserving）移植：本引擎逐条复刻 Python 实现的语义，包括其已知
//! 边界（如宽度形状推断取全部 2-D 张量 `dims[-2]` 最大值；层号恒取捕获组 1；`expert_group`
//! 字段在 Python 侧本是死字段）。边界在测试里被钉住，修改须显式判据。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub mod schema;

pub use merge_spectrum_select::MergeSpectrumSelect;
pub mod discovery;
pub mod merge_spectrum_select;
pub mod spectrum;
pub mod quantization;
pub mod pruning;
pub mod budget;
pub mod edit;
pub mod address;
pub mod model;

pub use address::{
    address_book_violations, compile_address_book, AddressBookRequest, AddressEntry,
    IdentifiabilitySummary, TruthPointer, WeightAddressBook,
};
pub use edit::{
    drift_artifact, edit_result_violations, evaluate_edit_program, matrix_digest,
    DriftCertificate, EditError, PreservationConstraint, RankOneTerm, WeightEdit,
    WeightEditDrift, WeightEditProgram, WeightEditRequest, WeightEditResult,
};

pub use spectrum::{analyze_spectrum, SpectralMetric, SpectralRequest, SpectralResult};
pub use quantization::{analyze_quantized_codes, QuantizationError, QuantizationRequest, QuantizationResult, RoundingMode};
pub use pruning::{analyze_pruning, PruningCandidate, PruningError, PruningMetric, PruningRequest, PruningResult, PruningScope, PruningScore};
pub use budget::{analyze_tensor_budget, BudgetError, BudgetRequest, BudgetResult, BudgetTensor, PairingRule, RouteHistogram};

pub use discovery::{

    discover_weight_structure, AxisCardinalityMatch, MatrixCompatibility, NumericCoordinateAxis,
    NumericSlotBundle, RepeatedGroup, ScalePair, ShapeCohort, WeightDiscovery,
};

/// 数据文件的 schema 标识（数据自描述）。
pub const SCHEMA_WEIGHT_STRUCTURE_RULES: &str = "atlas.weight_structure_rules/1";

/// 规则数据：嵌进二进制的那一份（与 `data/weight_structure_rules.json` 逐字节一致，
/// 一致性由测试守住——不存在第二份定义）。
const RULES_JSON: &str = include_str!("../data/weight_structure_rules.json");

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
    /// 注意力头数（元数据；缺 = 0）。
    pub heads: i64,
    /// KV 头数（元数据；缺 = 0）。
    pub kv_heads: i64,
    /// 上下文长度（元数据；缺 = 0）。
    pub context_length: i64,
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
    TailStartsWith { tail_starts_with: String },
    /// tail 包含某子串。
    TailContains { tail_contains: String },
    /// tail 在某集合内。
    TailIn { tail_in: Vec<String> },
    /// disc 包含某子串。
    DiscContains { disc_contains: String },
    /// disc 以某后缀结尾。
    DiscEndsWith { disc_ends_with: String },
    /// sub 匹配某正则（可带捕获组）。
    SubMatches { sub_matches: String },
    /// 任一子谓词满足。
    Any { any: Vec<Predicate> },
    /// 子谓词不满足。
    Not { not: Box<Predicate> },
}

/// 规则集单例（编译一次）。
fn rules() -> &'static RuleSet {
    static RULES: OnceLock<RuleSet> = OnceLock::new();
    RULES.get_or_init(|| {
        serde_json::from_str(RULES_JSON).expect("weight_structure_rules.json 必须是合法 JSON")
    })
}

/// 导出一份规则集（供测试与工具使用）。
pub fn rule_set() -> &'static RuleSet {
    rules()
}

/// 数据原文（供一致性测试）。
pub fn rules_json() -> &'static str {
    RULES_JSON
}

// ---------------------------------------------------------------------------
// 引擎
// ---------------------------------------------------------------------------

/// 中间产物：一个 (层, disc) 分组的累计。
#[derive(Debug, Default)]
struct Slot {
    /// 该 disc 的参数量累计。
    params: i64,
    /// 该 disc 最后一次见到的 sub（Python `__sub__` 语义：后写覆盖）。
    sub: Option<String>,
    /// 该 disc 收集到的张量名（按出现顺序）。
    names: Vec<String>,
    /// 该 disc 收集到的张量形状。**形状判据**用它，与张量名规则互不依赖：
    /// 融合专家（把全部专家熔进一个 rank-3 张量）的「专家轴」只能从形状看出来，
    /// 名字里根本没有专家编号。
    dims: Vec<Vec<i64>>,
}

/// 融合专家的**专家轴**：同层 rank-3 张量共享、且不等于宽度的那一维里最小的一个。
///
/// 为什么必须从形状判：Clover 这类容器把所有专家熔进一个 3D 张量
/// （`[ffn, hidden, experts]`），名字里没有 `experts.N.` 编号；旧实现因此把它
/// 判成 `mlp-like`，专家数退回 `clover_moe.expert_count` 这种**家族私有 metadata
/// 前缀**——那是按家族名/名字判能力（ATLAS.md 禁止项 2/4）。
/// `None` = 这层没有可判定的融合专家结构，交给名字规则（不丢既有能力）。
fn fused_expert_axis<'a, I>(dims: I, width: i64) -> Option<i64>
where
    I: Iterator<Item = &'a Vec<i64>>,
{
    let ranked: Vec<&Vec<i64>> = dims.filter(|d| d.len() == 3).collect();
    if ranked.len() < 2 {
        return None;
    }
    let mut shared: BTreeMap<i64, usize> = BTreeMap::new();
    for d in &ranked {
        let mut seen: BTreeSet<i64> = BTreeSet::new();
        for v in d.iter().copied() {
            if v >= 2 && seen.insert(v) {
                *shared.entry(v).or_insert(0) += 1;
            }
        }
    }
    let mut candidates: Vec<i64> = shared
        .into_iter()
        .filter(|(v, n)| *n >= 2 && *v != width)
        .map(|(v, _)| v)
        .collect();
    candidates.sort_unstable();
    candidates.first().copied()
}

fn nparams(dims: &[i64]) -> i64 {
    let mut n: i64 = 1;
    for d in dims {
        n = n.saturating_mul((*d).max(0));
    }
    n
}

/// 元数据取数：对每个候选键先试 `<arch>.<key>` 再试 `<key>`（复刻 `_meta_pick`）。
fn meta_pick(meta: &BTreeMap<String, Value>, arch: &str, keys: &[String]) -> Option<Value> {
    for key in keys {
        for cand in [format!("{arch}.{key}"), key.clone()] {
            if let Some(v) = meta.get(&cand) {
                if !v.is_null() {
                    return Some(v.clone());
                }
            }
        }
    }
    None
}

/// JSON 值 → i64（Python `int(...)` 的宽松口径：数字直取、数字串解析、布尔 1/0，其余 0）。
fn as_i64(v: &Value) -> i64 {
    match v {
        Value::Number(n) => n.as_i64().or_else(|| n.as_f64().map(|f| f as i64)).unwrap_or(0),
        Value::String(s) => s.trim().parse::<i64>().unwrap_or_else(|_| {
            s.trim().parse::<f64>().map(|f| f as i64).unwrap_or(0)
        }),
        Value::Bool(b) => i64::from(*b),
        _ => 0,
    }
}

fn as_bool(v: &Value) -> bool {
    match v {
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_i64().unwrap_or(0) != 0,
        Value::String(s) => !s.is_empty() && s != "0" && s != "false",
        _ => false,
    }
}

fn scalar_meta(meta: &BTreeMap<String, Value>) -> BTreeMap<String, Value> {
    meta.iter()
        .filter(|(_, v)| matches!(v, Value::Number(_) | Value::String(_) | Value::Bool(_)))
        .take(60)
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

/// 谓词求值。
fn eval_predicate(p: &Predicate, ctx: &MergeCtx<'_>) -> bool {
    match p {
        Predicate::TailStartsWith { tail_starts_with } => ctx.tail.starts_with(tail_starts_with.as_str()),
        Predicate::TailContains { tail_contains } => ctx.tail.contains(tail_contains.as_str()),
        Predicate::TailIn { tail_in } => tail_in.iter().any(|t| t == ctx.tail),
        Predicate::DiscContains { disc_contains } => ctx.disc.contains(disc_contains.as_str()),
        Predicate::DiscEndsWith { disc_ends_with } => ctx.disc.ends_with(disc_ends_with.as_str()),
        Predicate::SubMatches { sub_matches } => Regex::new(sub_matches)
            .map(|rx| rx.is_match(ctx.sub))
            .unwrap_or(false),
        Predicate::Any { any } => any.iter().any(|p| eval_predicate(p, ctx)),
        Predicate::Not { not } => !eval_predicate(not, ctx),
    }
}

/// 归并规则的求值上下文。
struct MergeCtx<'a> {
    /// disc 的第一段（Python `tail = disc.split(".")[0]`）。
    tail: &'a str,
    /// 该 disc 的 sub（归一化前）。
    sub: &'a str,
    /// disc 全串。
    disc: &'a str,
    /// 层上下文：本层是否有以某前缀开头的 disc。
    layer_discs: &'a [String],
}

impl MergeCtx<'_> {
    fn layer_has_disc_starting_with(&self, prefix: &str) -> bool {
        self.layer_discs.iter().any(|d| d.starts_with(prefix))
    }
}

/// 从规则的 `sub_matches` 谓词取专家号（`expert_key = "sub_matches:<n>"`）。
fn expert_number(rule: &MergeRule, sub: &str) -> Option<String> {
    let spec = rule.expert_key.as_deref()?;
    let (kind, group) = spec.split_once(':')?;
    if kind != "sub_matches" {
        return None;
    }
    let group: usize = group.parse().ok()?;
    for p in &rule.when {
        if let Predicate::SubMatches { sub_matches } = p {
            let rx = Regex::new(sub_matches).ok()?;
            let caps = rx.captures(sub)?;
            return caps.get(group).map(|m| m.as_str().to_string());
        }
    }
    None
}

/// 结构声明主入口：容器索引 → 层/角色/参数（与 Python `resolve_structure` 同形同义）。
/// 量化标度张量（去量化元数据，非参数）：FP8 `*scale_inv`、GGUF `.scales` / `_scales`。
fn is_quantization_scale(name: &str) -> bool {
    name.ends_with("scale_inv") || name.ends_with(".scales") || name.ends_with("_scales")
}

pub fn resolve_weight_structure(index: &WeightIndex) -> WeightStructure {
    let rs = rules();
    let arch = index
        .metadata
        .get("general.architecture")
        .or_else(|| index.metadata.get("architecture"))
        .map(|v| v.as_str().unwrap_or("?").to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "?".to_string());

    let compiled: Vec<(&NamePattern, Regex)> = rs
        .name_patterns
        .iter()
        .map(|p| (p, Regex::new(&p.regex).expect("数据文件里的正则必须可编译")))
        .collect();

    let mut root_blocks: BTreeMap<String, i64> = BTreeMap::new();
    let mut unmapped: Vec<String> = Vec::new();
    // layer -> disc -> Slot（BTreeMap 保证确定性；Python 用插入序，语义等价）
    let mut raw: BTreeMap<i64, BTreeMap<String, Slot>> = BTreeMap::new();
    let mut n_params: i64 = 0;

    for (name, dims) in &index.tensors {
        // 量化标度（FP8 `*scale_inv` / GGUF `.scales`）是去量化元数据，不是参数——不计入 n_params，
        // 也不进角色/未认领（它对"参数量"是噪声）。这正是权威 total_parameters 的口径。
        if is_quantization_scale(name) {
            continue;
        }
        let np_ = nparams(dims);
        n_params = n_params.saturating_add(np_);
        let mut hit: Option<(&NamePattern, regex::Captures<'_>)> = None;
        for (pattern, rx) in &compiled {
            if let Some(caps) = rx.captures(name) {
                hit = Some((pattern, caps));
                break;
            }
        }
        let Some((pattern, caps)) = hit else {
            unmapped.push(name.clone());
            continue;
        };
        if pattern.layer_group == 0 {
            *root_blocks.entry(pattern.role.clone()).or_insert(0) += np_;
            continue;
        }
        // Python 恒取捕获组 1 作层号（`li = int(m.group(1))`）。
        let li: i64 = caps
            .get(1)
            .and_then(|m| m.as_str().parse::<i64>().ok())
            .unwrap_or(-1);
        let parts: Vec<&str> = name.split('.').collect();
        let li_pos = parts.iter().position(|p| *p == li.to_string());
        let (tail, sub) = match li_pos {
            Some(pos) if pos + 1 < parts.len() => {
                (parts[pos + 1].to_string(), parts[pos + 1..].join("."))
            }
            _ => (
                parts.last().cloned().unwrap_or_default().to_string(),
                parts.last().cloned().unwrap_or_default().to_string(),
            ),
        };
        // 专家号归一：`experts.3` / `exps.3` → `experts.#` / `exps.#`（Python `norm_sub`）。
        let norm_sub = Regex::new(r"(experts?|exps)\.\d+")
            .map(|rx| rx.replace_all(&sub, "$1.#").into_owned())
            .unwrap_or_else(|_| sub.clone());
        let disc_parts: Vec<&str> = norm_sub.split('.').collect();
        let disc = if disc_parts.len() > 1 {
            disc_parts[..2].join(".")
        } else {
            norm_sub.clone()
        };
        let slot = raw.entry(li).or_default().entry(disc).or_default();
        slot.params += np_;
        slot.sub = Some(sub);
        slot.names.push(name.clone());
        slot.dims.push(dims.clone());
        let _ = tail; // tail 在归并时从 disc 推（Python 同）
    }

    let mut layers: Vec<StructureLayer> = Vec::new();
    // 形状事实：宽度取全部 2-D 张量 `dims[-2]` 的最大值（与后面 width 的兜底同一条规则）。
    // 先算出来，是因为「专家轴 != 宽度」要用它过滤候选。
    let width_est = index
        .tensors
        .values()
        .filter(|d| d.len() >= 2)
        .map(|d| d[d.len() - 2])
        .max()
        .unwrap_or(0);
    let mut shape_experts: Option<i64> = None;
    for (li, slots) in &raw {
        let layer_discs: Vec<String> = slots.keys().cloned().collect();
        let mut blocks: BTreeMap<String, StructureBlock> = BTreeMap::new();
        let mut roles_in_layer: BTreeMap<String, i64> = BTreeMap::new();
        // 形状判据优先：先看这层有没有「融合专家」的专家轴（名字规则作 fallback）。
        let layer_axis = fused_expert_axis(slots.values().flat_map(|s| s.dims.iter()), width_est);
        if let Some(axis) = layer_axis {
            shape_experts = Some(shape_experts.map_or(axis, |v| v.max(axis)));
        }
        for (disc, slot) in slots {
            let sub = slot.sub.clone().unwrap_or_else(|| disc.clone());
            let tail = disc.split('.').next().unwrap_or(disc).to_string();
            let ctx = MergeCtx { tail: &tail, sub: &sub, disc, layer_discs: &layer_discs };
            let (mut role, mut expert) = apply_merge_rules(&rs.merge_rules, &ctx);
            if let Some(axis) = layer_axis {
                // 3-D 且含专家轴 ⇒ 融合专家块（Clover 的 `ffn_*_exps` 就是这种）。
                let is_fused = slot.dims.iter().any(|d| d.len() == 3 && d.contains(&axis));
                // 2-D 且一维 == 专家数、另一维 == 宽度 ⇒ 路由层。
                let is_router = !is_fused
                    && slot.dims.iter().any(|d| {
                        d.len() == 2
                            && ((d[1] == axis && d[0] == width_est)
                                || (d[0] == axis && d[1] == width_est))
                    });
                if is_fused {
                    role = "moe-expert".to_string();
                    expert = None;
                } else if is_router {
                    role = "moe-router".to_string();
                    expert = None;
                }
            }
            let key = match (&role, expert) {
                (r, Some(n)) => format!("{r}#{n}"),
                (r, None) => r.clone(),
            };
            let blk = blocks.entry(key).or_insert_with(|| StructureBlock {
                role: role.clone(),
                params: 0,
                n_tensors: 0,
                tensors: Vec::new(),
            });
            blk.params += slot.params;
            // 行为保持：Python 的 n_tensors 按**归并组（disc）**计数，不是按张量名计数
            // （weights.py:309-311：每个 disc 只 +1，tensors 列表却 extend 全部名字）。
            // 一个 disc 含多个张量时 n_tensors < tensors.len()——这是 Python 现状，
            // 端口忠实复刻；是否改为按名计数由主会话裁定，不在本移植中静默「修复」。
            blk.n_tensors += 1;
            blk.tensors.extend(slot.names.iter().cloned());
            *roles_in_layer.entry(role).or_insert(0) += 1;
        }
        let params: i64 = blocks.values().map(|b| b.params).sum();
        layers.push(StructureLayer {
            index: *li,
            n_blocks: blocks.len(),
            role_kinds: roles_in_layer.keys().cloned().collect(),
            blocks,
            params,
        });
    }
    layers.sort_by_key(|l| l.index);

    // 层类型分布（Python `kind_count`）。
    let mut layer_kinds: BTreeMap<String, i64> = BTreeMap::new();
    for l in &layers {
        *layer_kinds.entry(l.role_kinds.join("+")).or_insert(0) += 1;
    }

    // MoE 判定与专家数（Python:329-332）。
    let mut exp_counts: BTreeMap<i64, usize> = BTreeMap::new();
    for l in &layers {
        let e = l.blocks.keys().filter(|k| k.starts_with("moe-expert#")).count();
        if e > 0 {
            exp_counts.insert(l.index, e);
        }
    }
    let experts_keys = rs.field_keys.get("experts").cloned().unwrap_or_default();
    let n_experts_meta = meta_pick(&index.metadata, &arch, &experts_keys);
    // 专家数顺序：编号专家块（结构最明确）> **形状推出的专家轴** > 元数据。
    // 元数据里那个 `*.expert_count` 依赖家族私有键前缀，只能当最后兜底与交叉核对。
    let n_experts = match exp_counts.values().max() {
        Some(&m) => m as i64,
        None => shape_experts
            .or_else(|| n_experts_meta.as_ref().map(as_i64))
            .unwrap_or(0),
    };
    let is_moe = !exp_counts.is_empty()
        || shape_experts.is_some()
        || n_experts_meta.as_ref().map(as_bool).unwrap_or(false);

    // 宽度/头数/上下文（元数据优先，宽度回退形状推断）。
    let width_keys = rs.field_keys.get("width").cloned().unwrap_or_default();
    let mut width = meta_pick(&index.metadata, &arch, &width_keys)
        .map(|v| as_i64(&v))
        .unwrap_or(0);
    if width == 0 {
        let mut w: i64 = 0;
        for dims in index.tensors.values() {
            if dims.len() >= 2 {
                w = w.max(dims[dims.len() - 2]);
            }
        }
        width = w;
    }
    let heads = meta_pick(&index.metadata, &arch,
                          &rs.field_keys.get("heads").cloned().unwrap_or_default())
        .map(|v| as_i64(&v)).unwrap_or(0);
    let kv_heads = meta_pick(&index.metadata, &arch,
                             &rs.field_keys.get("kv_heads").cloned().unwrap_or_default())
        .map(|v| as_i64(&v)).unwrap_or(0);
    let context_length = meta_pick(&index.metadata, &arch,
                                   &rs.field_keys.get("ctx").cloned().unwrap_or_default())
        .map(|v| as_i64(&v)).unwrap_or(0);

    // 词表：元数据优先，否则按回退名扫描（gguf 取 dims[1]，否则 dims[0]）。
    let mut vocab = meta_pick(&index.metadata, &arch,
                              &rs.field_keys.get("vocab").cloned().unwrap_or_default())
        .map(|v| as_i64(&v)).unwrap_or(0);
    if vocab == 0 {
        for name in &rs.vocab_fallback_names {
            if let Some(dims) = index.tensors.get(name) {
                if dims.len() == 2 {
                    vocab = if index.kind == "gguf" { dims[1] } else { dims[0] };
                    break;
                }
            }
        }
    }

    let n_layers = layers.iter().map(|l| l.index).max().map(|m| (m + 1) as usize).unwrap_or(0);
    let mut unmapped_sorted = unmapped.clone();
    unmapped_sorted.sort();
    unmapped_sorted.truncate(64);

    WeightStructure {
        schema: schema::SCHEMA_WEIGHT_STRUCTURE.to_string(),
        origin: index.origin.clone(),
        kind: index.kind.clone(),
        architecture: arch,
        n_layers,
        n_params,
        width,
        heads,
        kv_heads,
        context_length,
        vocab_size: vocab,
        is_moe,
        n_experts,
        layer_kinds,
        layers,
        root_blocks,
        unmapped: unmapped_sorted,
        n_unmapped: unmapped.len(),
        meta: scalar_meta(&index.metadata),
    }
}

/// 应用归并规则链（先命中先赢），返回 (角色, 专家号?)。
fn apply_merge_rules(rules: &[MergeRule], ctx: &MergeCtx<'_>) -> (String, Option<String>) {
    for rule in rules {
        if !rule.when.iter().all(|p| eval_predicate(p, ctx)) {
            continue;
        }
        if let (Some(layer_ctx), Some(then_role), Some(else_role)) =
            (&rule.role_if_layer, &rule.then_role, &rule.else_role)
        {
            let role = if ctx.layer_has_disc_starting_with(&layer_ctx.layer_has_disc_starts_with) {
                then_role.clone()
            } else {
                else_role.clone()
            };
            return (role, None);
        }
        if let Some(role) = &rule.role {
            let expert = expert_number(rule, ctx.sub);
            return (role.clone(), expert);
        }
    }
    ("other".to_string(), None)
}

/// 通用「激活参数」：直接从已解析的**结构**算出一个新量，零模型名、零 per-vendor 分支。
/// 路由专家参数 = 各层 `moe-expert` 角色块的参数和（融合专家与编号专家都归这个角色）；
/// 每 token 只有 top_k 个专家参与，其余（dense / attention / 共享 / router / 嵌入 / norm）恒激活。
/// active = n_params − 路由专家 + 路由专家 × top_k / n_experts；非 MoE（n_experts≤1）时 = n_params。
/// top_k 是调用方提供的事实（路由配置），不是从名字猜的。
pub fn active_params(structure: &WeightStructure, top_k: i64) -> i64 {
    let routed: i64 = structure
        .layers
        .iter()
        .flat_map(|l| l.blocks.values())
        .filter(|b| b.role == "moe-expert")
        .map(|b| b.params)
        .sum();
    let n = structure.n_experts;
    if n > 1 && routed > 0 && top_k > 0 {
        let k = top_k.min(n);
        structure.n_params - routed + routed * k / n
    } else {
        structure.n_params
    }
}

/// 通用「按功能角色分解参数」：把结构块按角色（`moe-expert` 编号统一归并、根级 embed/norm 等）
/// 聚合成 role → 参数量。角色来自数据驱动的规则集，不写死任何模型名。
/// 注意：未认领张量（`unmapped`）不计入任何角色，故各角色之和可能小于 `n_params`（差额=未认领）。
pub fn params_by_role(structure: &WeightStructure) -> BTreeMap<String, i64> {
    let mut out: BTreeMap<String, i64> = BTreeMap::new();
    for (role, p) in &structure.root_blocks {
        *out.entry(role.clone()).or_insert(0) += *p;
    }
    for layer in &structure.layers {
        for b in layer.blocks.values() {
            *out.entry(b.role.clone()).or_insert(0) += b.params;
        }
    }
    out
}

/// 读一个 safetensors 文件的**头部**（8 字节 LE 头长 + JSON），产出 `WeightIndex`：
/// 只取张量名→形状与 `__metadata__`，**不读任何张量载荷**。
/// 这是 Atlas 自己探测真实模型结构的能力——此前该读取在 Python 侧，Rust 只消费现成索引。
/// 缺形状的张量按空形状处理（仍计入 n_params=0）；头部非 JSON 对象 → InvalidData。
pub fn read_safetensors_index(path: impl AsRef<std::path::Path>) -> std::io::Result<WeightIndex> {
    let mut file = std::fs::File::open(path.as_ref())?;
    let value = read_safetensors_header(&mut file)?;
    let object = value
        .as_object()
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "safetensors 头部不是 JSON 对象"))?;
    let mut tensors: BTreeMap<String, Vec<i64>> = BTreeMap::new();
    let mut metadata: BTreeMap<String, Value> = BTreeMap::new();
    for (name, entry) in object {
        if name == "__metadata__" {
            if let Some(map) = entry.as_object() {
                for (k, v) in map {
                    metadata.insert(k.clone(), v.clone());
                }
            }
            continue;
        }
        let shape = entry
            .get("shape")
            .and_then(|s| s.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_i64()).collect::<Vec<i64>>())
            .unwrap_or_default();
        tensors.insert(name.clone(), shape);
    }
    Ok(WeightIndex {
        schema: crate::schema::SCHEMA_WEIGHT_INDEX.to_string(),
        origin: path.as_ref().to_string_lossy().into_owned(),
        kind: "safetensors".to_string(),
        metadata,
        tensors,
    })
}

fn read_safetensors_header(file: &mut std::fs::File) -> std::io::Result<Value> {
    use std::io::{Error, ErrorKind, Read};

    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len > file.metadata()?.len().saturating_sub(8) {
        return Err(Error::new(ErrorKind::InvalidData, "safetensors header exceeds the file"));
    }
    let header_len = usize::try_from(header_len).map_err(|error| Error::new(ErrorKind::InvalidData, error))?;
    let mut header = vec![0u8; header_len];
    file.read_exact(&mut header)?;
    serde_json::from_slice(&header).map_err(|error| Error::new(ErrorKind::InvalidData, error))
}

/// 读**分片**模型：传入 `model.safetensors.index.json` 或其所在目录。
/// 解析 `weight_map`（张量名→分片文件），逐个只读分片**头部**（不读载荷），合并成完整 `WeightIndex`。
/// 让 Atlas 对 Step-5/GLM-5 这类多分片真模型也能直接探测结构。
pub fn read_sharded_safetensors(path: impl AsRef<std::path::Path>) -> std::io::Result<WeightIndex> {
    let given = path.as_ref();
    let index_path = if given.is_dir() {
        given.join("model.safetensors.index.json")
    } else {
        given.to_path_buf()
    };
    let text = std::fs::read_to_string(&index_path)?;
    let value: Value = serde_json::from_str(&text)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let weight_map = value
        .get("weight_map")
        .and_then(|m| m.as_object())
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "缺 weight_map（不是 HF 分片索引）"))?;
    // 张量名 → 分片文件，按分片归组后每个分片只读一次头。
    let mut by_shard: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (name, shard) in weight_map {
        let shard = shard.as_str().unwrap_or_default().to_string();
        by_shard.entry(shard).or_default().push(name.clone());
    }
    let dir = index_path.parent().map(|p| p.to_path_buf()).unwrap_or_default();
    let mut tensors: BTreeMap<String, Vec<i64>> = BTreeMap::new();
    let mut metadata: BTreeMap<String, Value> = BTreeMap::new();
    for (shard, names) in by_shard {
        let shard_index = read_safetensors_index(dir.join(&shard))?;
        for (k, v) in shard_index.metadata {
            metadata.insert(k, v);
        }
        for name in names {
            if let Some(shape) = shard_index.tensors.get(&name) {
                tensors.insert(name, shape.clone());
            }
        }
    }
    Ok(WeightIndex {
        schema: crate::schema::SCHEMA_WEIGHT_INDEX.to_string(),
        origin: index_path.to_string_lossy().into_owned(),
        kind: "safetensors".to_string(),
        metadata,
        tensors,
    })
}

/// 读 GGUF 文件**头部**（magic `GGUF` + 版本 + 元数据 KV + 张量信息），产出 `WeightIndex`：
/// 只取张量名→形状（GGML dims 原样）与标量元数据，**不读任何张量载荷**（张量数据在张量信息之后，
/// 顺序流读到张量信息即止）。让 Atlas 对 GGUF 容器（量化模型）也能直接探测结构，与 safetensors 同口径。
pub fn read_gguf_index(path: impl AsRef<std::path::Path>) -> std::io::Result<WeightIndex> {
    use std::io::{BufReader, Read};
    let file = std::fs::File::open(path.as_ref())?;
    let mut r = BufReader::new(file);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "不是 GGUF 文件（magic 不符）"));
    }
    let _version = gguf_u32(&mut r)?;
    let tensor_count = gguf_u64(&mut r)?;
    let kv_count = gguf_u64(&mut r)?;
    let mut metadata: BTreeMap<String, Value> = BTreeMap::new();
    for _ in 0..kv_count {
        let key = gguf_string(&mut r)?;
        let vtype = gguf_u32(&mut r)?;
        match vtype {
            0..=7 | 10..=12 => {
                metadata.insert(key, gguf_scalar(&mut r, vtype)?);
            }
            8 => {
                let s = gguf_string(&mut r)?;
                metadata.insert(key, Value::String(s));
            }
            9 => {
                let elem_type = gguf_u32(&mut r)?;
                let len = gguf_u64(&mut r)?;
                gguf_skip_array(&mut r, elem_type, len)?;
            }
            other => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("GGUF 元数据类型 {other} 未知"),
                ))
            }
        }
    }
    let mut tensors: BTreeMap<String, Vec<i64>> = BTreeMap::new();
    for _ in 0..tensor_count {
        let name = gguf_string(&mut r)?;
        let n_dims = gguf_u32(&mut r)?;
        let mut dims: Vec<i64> = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(gguf_u64(&mut r)? as i64);
        }
        let _ggml_type = gguf_u32(&mut r)?;
        let _offset = gguf_u64(&mut r)?;
        tensors.insert(name, dims);
    }
    Ok(WeightIndex {
        schema: crate::schema::SCHEMA_WEIGHT_INDEX.to_string(),
        origin: path.as_ref().to_string_lossy().into_owned(),
        kind: "gguf".to_string(),
        metadata,
        tensors,
    })
}

fn gguf_u32<R: std::io::Read>(r: &mut R) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn gguf_u64<R: std::io::Read>(r: &mut R) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn gguf_string<R: std::io::Read>(r: &mut R) -> std::io::Result<String> {
    let len = gguf_u64(r)? as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn gguf_scalar<R: std::io::Read>(r: &mut R, vtype: u32) -> std::io::Result<Value> {
    let v = match vtype {
        0 => { let mut b = [0u8; 1]; r.read_exact(&mut b)?; Value::from(b[0] as u64) }
        1 => { let mut b = [0u8; 1]; r.read_exact(&mut b)?; Value::from(b[0] as i8 as i64) }
        2 => { let mut b = [0u8; 2]; r.read_exact(&mut b)?; Value::from(u16::from_le_bytes(b) as u64) }
        3 => { let mut b = [0u8; 2]; r.read_exact(&mut b)?; Value::from(i16::from_le_bytes(b) as i64) }
        4 => { let mut b = [0u8; 4]; r.read_exact(&mut b)?; Value::from(u32::from_le_bytes(b) as u64) }
        5 => { let mut b = [0u8; 4]; r.read_exact(&mut b)?; Value::from(i32::from_le_bytes(b) as i64) }
        6 => { let mut b = [0u8; 4]; r.read_exact(&mut b)?; num(f32::from_le_bytes(b) as f64) }
        7 => { let mut b = [0u8; 1]; r.read_exact(&mut b)?; Value::Bool(b[0] != 0) }
        10 => Value::from(gguf_u64(r)?),
        11 => { let mut b = [0u8; 8]; r.read_exact(&mut b)?; Value::from(i64::from_le_bytes(b)) }
        12 => { let mut b = [0u8; 8]; r.read_exact(&mut b)?; num(f64::from_le_bytes(b)) }
        _ => Value::Null,
    };
    Ok(v)
}

fn num(f: f64) -> Value {
    serde_json::Number::from_f64(f).map(Value::Number).unwrap_or(Value::Null)
}

fn gguf_skip_array<R: std::io::Read + std::io::Seek>(r: &mut R, elem_type: u32, len: u64) -> std::io::Result<()> {
    if elem_type == 8 {
        for _ in 0..len {
            let _ = gguf_string(r)?;
        }
        return Ok(());
    }
    let size = match elem_type {
        0 | 1 | 7 => 1i64,
        2 | 3 => 2,
        4 | 5 | 6 => 4,
        10 | 11 | 12 => 8,
        other => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("GGUF 数组元素类型 {other} 未知"),
            ))
        }
    };
    r.seek(std::io::SeekFrom::Current(len as i64 * size))?;
    Ok(())
}

#[cfg(test)]
mod tests;
