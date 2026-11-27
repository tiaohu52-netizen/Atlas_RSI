//! 结构重复：「层」对象唯一的来源（设计 §2.5「层是 IR 中重复出现的同构子图」）。
//!
//! **为什么不用 `layers.0` 这类名字**：以前层号靠正则 `(layers|blk|h)[._](\d+)` 取
//! （`atlas_runtime/probes/inner.py`），等于「谁按我的命名习惯写模型，谁才有层」。
//! 这里层身份只来自**成对同构的子图**：结构重复才产生层，名字在任何一步都不参与。
//!
//! 算法（确定性，边界写在明面上）：
//! 1. 对每个入度 ≥ 1 的节点 `r` 与每个深度 `d ∈ [1, max_depth]`，取
//!    `interior(r, d)` = `r` 的祖先中距离 ≤ d 且入度 ≥ 1 的节点集合。
//!    入度 0 的节点（输入/参数注入）永远是**孔**，不进块——「外部喂进来什么」不是块的结构。
//! 2. 每个候选集合算一个**位置敏感**的结构签名：`kind(输入子签名…,◇)`，
//!    集合外的输入按位置记 `◇`。孔的**个数与位置**进入判据，孔后面是什么不进入。
//! 3. 同签名 ⇒ 同构类；类内按拓扑序贪心取两两不相交的成员族；成员数 ≥ `min_blocks`
//!    且成员大小 ≥ `min_nodes` 才算一个重复组。
//! 4. 组按（成员数降序、块内节点数降序、签名升序）接受，已占用的节点不再属于别的组。
//!    同一条链本来就有多种嵌套切法（4 个 3 节点块 / 3 个 4 节点块 / …），这是图的真实歧义，
//!    不是 bug：取舍规则在这里明写，改 `RepeatOptions` 即可复算另一种切法。
//!
//! **已知边界（不粉饰）**：带跳跃/残差连接的图里，carry 边把相邻两块粘在同一条边上，
//! 深度限制切出的块会退化成「出口附近的一段」。这仍然是结构重复（层身份不靠名字这一条成立），
//! 但块粒度需要调用方按 `max_depth` 复算；本 crate 不假装存在一个万能的层边界。
//!
//! `min_nodes` / `min_blocks` / `max_depth` 是**搜索代价与粒度参数**，由请求给出、可覆盖
//! （ATLAS.md「预算只限制执行，不缩小语义」）；它们不是「像不像某类模型」的判据。

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::StructureError;
use crate::graph::ModelGraph;
use crate::MissingStructure;

/// 重复结构搜索的参数。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct RepeatOptions {
    /// 一个块至少几个节点（1 个节点谈不上重复的块）。
    #[serde(default = "default_min_nodes")]
    pub min_nodes: usize,
    /// 一个重复组至少几个同构成员（两个才算「重复」）。
    #[serde(default = "default_min_blocks")]
    pub min_blocks: usize,
    /// 块内回溯深度上限：限制搜索代价，也决定块粒度。
    #[serde(default = "default_max_depth")]
    pub max_depth: usize,
}

impl Default for RepeatOptions {
    fn default() -> Self {
        Self {
            min_nodes: default_min_nodes(),
            min_blocks: default_min_blocks(),
            max_depth: default_max_depth(),
        }
    }
}

fn default_min_nodes() -> usize {
    2
}

fn default_min_blocks() -> usize {
    2
}

fn default_max_depth() -> usize {
    4
}

/// 重复组里的一个块（一个「层」对象）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct RepeatBlock {
    /// 块根：这条块向外输出值的节点，也就是该层对象的地址。
    pub object_id: String,
    /// 块接收外部数据流的节点。同构保证各块的 `entry` 处在同一相对位置。
    pub entry: String,
    /// 块内节点 id（升序）。
    pub nodes: Vec<String>,
}

/// 一组两两同构、入口位置一致的块。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct RepeatGroup {
    /// 确定名：以组内首个块根节点为锚。**不是内容摘要**——规范化身份属于 §2.3 的 normalize 组件。
    pub id: String,
    /// 该组的结构签名文本：判据本身可直接复核，不是一段哈希。
    pub signature: String,
    /// 同构成员（按块根 id 升序）。
    pub blocks: Vec<RepeatBlock>,
    /// `true` = 前端声明、经本 crate 逐点核实；`false` = 纯结构推出。
    #[serde(default)]
    pub declared: bool,
}

/// 从图的结构里找重复组。
pub fn find_repeated_blocks(
    graph: &ModelGraph,
    options: &RepeatOptions,
) -> Result<Vec<RepeatGroup>, StructureError> {
    let order = graph.topological_order()?;
    let mut seen: BTreeSet<(String, Vec<usize>)> = BTreeSet::new();
    let mut classes: BTreeMap<String, Vec<(usize, Vec<usize>)>> = BTreeMap::new();
    for &root in &order {
        if graph.node(root).inputs.is_empty() {
            continue;
        }
        for depth in 1..=options.max_depth.max(1) {
            let interior = interior(graph, root, depth);
            if interior.len() < options.min_nodes.max(1) {
                continue;
            }
            let signature = signature(graph, root, &interior);
            if !seen.insert((signature.clone(), interior.clone())) {
                continue;
            }
            classes.entry(signature).or_default().push((root, interior));
        }
    }

    let mut groups: Vec<(usize, usize, String, Vec<(usize, Vec<usize>)>)> = Vec::new();
    for (signature, members) in classes {
        let mut claimed: BTreeSet<usize> = BTreeSet::new();
        let mut family: Vec<(usize, Vec<usize>)> = Vec::new();
        for (root, member) in members {
            if member.is_empty() || member.iter().any(|node| !claimed.insert(*node)) {
                continue;
            }
            family.push((root, member));
        }
        if family.len() >= options.min_blocks.max(2) {
            let size = family.first().map(|(_, member)| member.len()).unwrap_or_default();
            groups.push((family.len(), size, signature, family));
        }
    }

    groups.sort_by(|left, right| {
        right
            .0
            .cmp(&left.0)
            .then_with(|| right.1.cmp(&left.1))
            .then_with(|| left.2.cmp(&right.2))
    });
    let mut used: BTreeSet<usize> = BTreeSet::new();
    let mut out: Vec<RepeatGroup> = Vec::new();
    for (_, _, signature, family) in groups {
        if family.iter().flat_map(|(_, member)| member.iter()).any(|node| !used.insert(*node)) {
            continue;
        }
        let mut blocks: Vec<RepeatBlock> = family
            .iter()
            .map(|(root, member)| RepeatBlock {
                object_id: graph.node(*root).id.clone(),
                entry: entry_of(graph, *root, member),
                nodes: member.iter().map(|index| graph.node(*index).id.clone()).collect(),
            })
            .collect();
        blocks.sort_by(|left, right| left.object_id.cmp(&right.object_id));
        out.push(RepeatGroup {
            id: format!("repeat.{}", blocks[0].object_id),
            signature,
            blocks,
            declared: false,
        });
    }
    out.sort_by(|left, right| left.id.cmp(&right.id));
    Ok(out)
}

/// 核实前端**声明**的重复组：核实不过记 `missing`，既不默认采信也不终止运行。
pub fn verify_declared_repeats(
    graph: &ModelGraph,
    declared: &[RepeatGroup],
) -> Result<Vec<MissingStructure>, StructureError> {
    graph.topological_order()?;
    let mut missing = Vec::new();
    for group in declared {
        let mut reference: Option<(usize, String)> = None;
        for block in &group.blocks {
            let absent: Vec<String> = block
                .nodes
                .iter()
                .filter(|id| graph.index_of(id).is_none())
                .cloned()
                .collect();
            if !absent.is_empty() {
                missing.push(MissingStructure {
                    what: format!("声明的重复组 {} 的块 {}", group.id, block.object_id),
                    expected: "块内每个节点都是图中的节点".to_string(),
                    found: format!("图中没有 {}", absent.join(" ")),
                    ..Default::default()
                });
                continue;
            }
            let indices: Vec<usize> = block.nodes.iter().filter_map(|id| graph.index_of(id)).collect();
            let Some(root) = graph.index_of(&block.object_id).filter(|root| indices.contains(root)) else {
                missing.push(MissingStructure {
                    what: format!("声明的重复组 {} 的块 {}", group.id, block.object_id),
                    expected: "块根节点在块内".to_string(),
                    found: "块根不在该块的节点集里".to_string(),
                    ..Default::default()
                });
                continue;
            };
            let signature = signature(graph, root, &indices);
            match &reference {
                None => reference = Some((indices.len(), signature)),
                Some((_, first)) if first != &signature => missing.push(MissingStructure {
                    what: format!("声明的重复组 {} 的块 {}", group.id, block.object_id),
                    expected: "与组内首个块结构同构".to_string(),
                    found: format!("签名不同：{signature} vs {first}"),
                    ..Default::default()
                }),
                Some(_) => {}
            }
        }
    }
    Ok(missing)
}

/// `root` 距离 ≤ `depth` 且入度 ≥ 1 的祖先集合（含 `root`）。
fn interior(graph: &ModelGraph, root: usize, depth: usize) -> Vec<usize> {
    let mut visited: BTreeSet<usize> = BTreeSet::new();
    let mut queue: VecDeque<(usize, usize)> = VecDeque::new();
    visited.insert(root);
    let mut out = vec![root];
    queue.push_back((root, 0));
    while let Some((index, distance)) = queue.pop_front() {
        if distance >= depth {
            continue;
        }
        for input in graph.input_indices(index) {
            if !visited.insert(input) {
                continue;
            }
            if !graph.node(input).inputs.is_empty() {
                out.push(input);
            }
            queue.push_back((input, distance + 1));
        }
    }
    out.sort_unstable();
    out
}

/// 位置敏感的结构签名（见模块头的第 2 步）。
///
/// **不排序子签名**：缩并的操作数顺序是结构的一部分（换序就换语义），
/// 因此同构按位置对应——宁可少认，不可误认。
fn signature(graph: &ModelGraph, root: usize, set: &[usize]) -> String {
    let inside: BTreeSet<usize> = set.iter().copied().collect();
    let mut memo: BTreeMap<usize, String> = BTreeMap::new();
    build_signature(graph, root, &inside, &mut memo)
}

fn build_signature(
    graph: &ModelGraph,
    index: usize,
    inside: &BTreeSet<usize>,
    memo: &mut BTreeMap<usize, String>,
) -> String {
    if let Some(previous) = memo.get(&index) {
        return previous.clone();
    }
    let node = graph.node(index);
    let mut parts: Vec<String> = Vec::with_capacity(node.inputs.len());
    memo.insert(index, "◇".to_string());
    for input in &node.inputs {
        match graph.index_of(input) {
            Some(source) if inside.contains(&source) && source != index => {
                parts.push(build_signature(graph, source, inside, memo));
            }
            Some(source) if source == index => parts.push("↻".to_string()),
            _ => parts.push("◇".to_string()),
        }
    }
    let signature = format!("{}({})", node.kind.as_str(), parts.join(","));
    memo.insert(index, signature.clone());
    signature
}

/// 块的入口 = 块内**离块根最远**且接收外部输入的那个节点（数据流进入块的位置）；
/// 同距离按 id 升序。同构保证各块选到同一相对位置。
fn entry_of(graph: &ModelGraph, root: usize, set: &[usize]) -> String {
    let inside: BTreeSet<usize> = set.iter().copied().collect();
    let receivers: Vec<usize> = set
        .iter()
        .copied()
        .filter(|index| {
            graph
                .input_indices(*index)
                .into_iter()
                .any(|input| !inside.contains(&input))
        })
        .collect();
    // 距离从块根沿输入边反向走：块根是 0，越靠数据流上游越大。
    let distance = distances_from_root(graph, root);
    let mut keyed: Vec<(usize, String, usize)> = if receivers.is_empty() {
        // 闭块（没有外部输入）：退回块内 id 最小的节点，仍然是确定的。
        set.iter()
            .map(|index| (0usize, graph.node(*index).id.clone(), *index))
            .collect()
    } else {
        receivers
            .iter()
            .map(|index| {
                (
                    distance.get(index).copied().unwrap_or(0),
                    graph.node(*index).id.clone(),
                    *index,
                )
            })
            .collect()
    };
    keyed.sort_by(|left, right| {
        right.0.cmp(&left.0).then_with(|| left.1.cmp(&right.1))
    });
    keyed.first().map(|(_, id, _)| id.clone()).unwrap_or_default()
}

/// 块根到块内各节点的距离（沿输入边反向走）。
fn distances_from_root(graph: &ModelGraph, root: usize) -> BTreeMap<usize, usize> {
    let mut out: BTreeMap<usize, usize> = BTreeMap::new();
    let mut queue: VecDeque<(usize, usize)> = VecDeque::new();
    out.insert(root, 0);
    queue.push_back((root, 0));
    while let Some((index, distance)) = queue.pop_front() {
        for input in graph.input_indices(index) {
            if out.contains_key(&input) {
                continue;
            }
            out.insert(input, distance + 1);
            queue.push_back((input, distance + 1));
        }
    }
    out
}
