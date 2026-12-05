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
mod container_index;
mod structure_model;
mod structure_rules;

use std::collections::{BTreeMap, BTreeSet};

use regex::Regex;
use serde_json::Value;

pub use container_index::{read_gguf_index, read_gguf_tensor_types, read_safetensors_index, read_sharded_safetensors};
pub use structure_model::{
    LayerContext, MergeRule, NamePattern, Predicate, RuleSet, StructureBlock, StructureLayer,
    WeightIndex, WeightStructure,
};
pub use structure_rules::{rule_set, rules_json, SCHEMA_WEIGHT_STRUCTURE_RULES};

// 私有头解析器：crate 内的 safetensors 读取器按 `crate::read_safetensors_header` 取用。
pub(crate) use container_index::read_safetensors_header;

use structure_rules::rules;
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

pub use spectrum::{
    analyze_spectrum, evaluate_spectrum, formula_bindings, SpectralMetric, SpectralRequest,
    SpectralResult,

};
pub use quantization::{analyze_quantized_codes, QuantizationError, QuantizationRequest, QuantizationResult, RoundingMode};
pub use pruning::{analyze_pruning, PruningCandidate, PruningError, PruningMetric, PruningRequest, PruningResult, PruningScope, PruningScore};
pub use budget::{analyze_tensor_budget, BudgetError, BudgetRequest, BudgetResult, BudgetTensor, PairingRule, RouteHistogram};

pub use discovery::{

    discover_weight_structure, AxisCardinalityMatch, MatrixCompatibility, NumericCoordinateAxis,
    NumericSlotBundle, RepeatedGroup, ScalePair, ShapeCohort, WeightDiscovery,
};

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

/// 由容器索引推导权重结构：按名称规则与合并规则把每个张量归到层、角色与参数槽，并统计参数量；量化标度张量不计入参数。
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
        .map(|v| as_i64(&v));
    let kv_heads = meta_pick(&index.metadata, &arch,
                             &rs.field_keys.get("kv_heads").cloned().unwrap_or_default())
        .map(|v| as_i64(&v));
    let context_length = meta_pick(&index.metadata, &arch,
                                   &rs.field_keys.get("ctx").cloned().unwrap_or_default())
        .map(|v| as_i64(&v));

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

#[cfg(test)]
mod tests;
