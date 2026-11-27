//! 「差一点命中」要**说什么**：差的是哪条边、断在哪一跳、哪个变量根本没有候选可绑。
//!
//! 这一组只往文档级 `missing` 里写字，不参与任何匹配判据（判据在 `search` 与模块根部）；
//! 从 `match.rs` 拆出来只为守住 800 行硬约束（AGENTS.md 禁止巨石文件），
//! 诊断措辞、格式串与报告下限的用法都逐字保留。

use std::collections::{BTreeMap, BTreeSet};

use crate::graph::ModelGraph;
use crate::pattern::{Pattern, PatternEdge, PatternNode};
use crate::MissingStructure;

use super::search::{coherent, path_between, successors};
use super::{PatternRequest, Search};

/// 只有「IR 里缺这条事实」才升到文档级 `missing`。
///
/// 「图里没有这个原语的节点」不是缺失——那是这张图确实没有这条流，属于没命中，
/// 把它写成 missing 会把「不匹配」伪装成「读不出来」。
pub(super) fn informative(dropped: Vec<(u8, MissingStructure)>) -> Vec<MissingStructure> {
    dropped
        .into_iter()
        .filter(|(rank, _)| *rank == 0)
        .map(|(_, entry)| entry)
        .collect()
}

/// **差一条边**的近邻诊断（设计 §2.5 第三条：识别不了要写清缺的结构，
/// 而不是留一条什么都不说的 `unannotated`）。
///
/// 判据是模式**自己的边序**（数据里的顺序，不是 Rust 排的）上的最长严格前缀：
/// 前 `p` 条边能绑上一批节点、第 `p+1` 条绑不上。只在没有精确命中时调用，并要求
/// 这批节点没有被**任何模式**的精确命中占住——别的模式已经解释过它们就不再重复报告：
/// 一个节点一个角色，说明也只该有一份。诊断只往文档级 `missing` 里写字，
/// **不新增标注**：新增一条带多成员的 `unannotated` 就等于让同一个节点有两份身份。
///
/// 报告下限 `options.near_miss_min_edge_percent` 来自请求数据：它只滤噪音，不参与匹配
/// 判据（ATLAS.md §1.4）。设成 100 即关掉本项报告——严格前缀必然小于全部边。
pub fn edge_near_miss(
    input: &PatternRequest,
    pattern: &Pattern,
    claimed: &BTreeSet<usize>,
) -> Vec<MissingStructure> {
    let graph = &input.graph;
    let total = pattern.edges.len();
    // 少于两条边谈不上「差一条边」：那时缺的是整条结构，由变量级的近似说明报告。
    if total < 2 {
        return Vec::new();
    }
    let floor = usize::from(input.options.near_miss_min_edge_percent);
    let successors = successors(graph);
    let mut out: Vec<MissingStructure> = Vec::new();
    for prefix in (1..total).rev() {
        if prefix * 100 < total * floor {
            // 已经低于下限，再往下就是噪音；下限是数据（见 [`MatchOptions`]）。
            return out;
        }
        let part = prefixed(pattern, prefix);
        let mut search = Search::new(graph, &part, input.options.max_backtracks);
        let bindings = search.bindings();
        // 没搜完不等于没有前缀命中：按 `max_backtracks` 的规矩把「未穷尽」写出来。
        out.extend(search.notes());
        let Some(binding) = coherent(graph, &bindings) else {
            continue;
        };
        if binding
            .values()
            .any(|index| claimed.contains(index))
        {
            return out;
        }
        let edge = &pattern.edges[prefix];
        out.push(MissingStructure {
            what: format!(
                "模式 {} 的第 {} 条边 {} → {}（共 {total} 条）",
                pattern.id, prefix + 1, edge.from, edge.to
            ),
            expected: edge.expectation(),
            found: unfulfilled(graph, &successors, pattern, prefix, binding),
            ..Default::default()
        });
        return out;
    }
    out
}

/// 模式的前 `p` 条边以及这些边涉及的变量。
///
/// 前缀按**数据里的边序**取：用户把边写成什么顺序，「匹配到第几条」就按什么顺序说。
/// 变量原有的 `kinds` / 属性谓词 / `needs_shape` 一律带过来，前缀判断因此是同一个判断，
/// 不是松一档的复制品。
fn prefixed(pattern: &Pattern, p: usize) -> Pattern {
    let edges: Vec<PatternEdge> = pattern.edges.iter().take(p).cloned().collect();
    let vars: BTreeSet<String> = edges
        .iter()
        .flat_map(|edge| [edge.from.clone(), edge.to.clone()])
        .collect();
    let nodes: Vec<PatternNode> = pattern
        .nodes
        .iter()
        .filter(|node| vars.contains(&node.var))
        .cloned()
        .collect();
    Pattern {
        id: pattern.id.clone(),
        role: pattern.role.clone(),
        nodes,
        edges,
        notes: pattern.notes.clone(),
        output: pattern.output.clone().filter(|output| vars.contains(output)),
    }
}

/// 诊断文本的后半段：**已经匹配到哪些节点**，以及**这一跳究竟卡在哪里**。
fn unfulfilled(
    graph: &ModelGraph,
    successors: &[Vec<usize>],
    pattern: &Pattern,
    prefix: usize,
    binding: &BTreeMap<String, usize>,
) -> String {
    let edge = &pattern.edges[prefix];
    let mut matched: Vec<String> = binding
        .values()
        .map(|index| graph.node(*index).id.clone())
        .collect();
    matched.sort();
    let mut text = format!("前 {prefix} 条边已匹配到节点 {}", matched.join(" "));
    match (binding.get(&edge.from), binding.get(&edge.to)) {
        (Some(from), Some(to)) => {
            text.push_str(&format!(
                "；{} 到 {} 这一跳：{}",
                graph.node(*from).id,
                graph.node(*to).id,
                obstacle(graph, successors, edge, *from, *to, binding)
            ));
        }
        (Some(from), None) => text.push_str(&format!(
            "；{} 已绑到 {}，但边的另一端 `{}` {}",
            edge.from,
            graph.node(*from).id,
            edge.to,
            endpoint_gap(graph, pattern, &edge.to, "接住它的输出")
        )),
        (None, Some(to)) => text.push_str(&format!(
            "；{} 已绑到 {}，但边的源端 `{}` {}",
            edge.to,
            graph.node(*to).id,
            edge.from,
            endpoint_gap(graph, pattern, &edge.from, "被它接住")
        )),
        (None, None) => text.push_str(
            "；这条边的两端变量都没绑上——缺的是一整段结构，不是某一步的接线",
        ),
    }
    text
}

/// 边上有一个变量根本绑不上时的说法：**图里有没有这种原语的节点**是两种不同的缺失，
/// 不能都写成「结构不符」。
fn endpoint_gap(graph: &ModelGraph, pattern: &Pattern, var: &str, direction: &str) -> String {
    let Some(node) = pattern.node(var) else {
        return format!("没有可绑的候选（变量 `{var}` 没有声明原语）");
    };
    let kinds = node.kinds.join("|");
    let count = graph
        .nodes
        .iter()
        .filter(|candidate| node.kinds.iter().any(|kind| *kind == candidate.kind.as_str()))
        .count();
    if count == 0 {
        format!("没有可绑的候选：图中没有原语 ∈ [{kinds}] 的节点，无法{direction}")
    } else {
        format!("有 {count} 个原语 ∈ [{kinds}] 的节点，但没有一个能{direction}")
    }
}

/// 路径两个端点都已绑上时，到底断在哪儿（**只报图上真看得见的东西**）。
fn obstacle(
    graph: &ModelGraph,
    successors: &[Vec<usize>],
    edge: &PatternEdge,
    from: usize,
    to: usize,
    binding: &BTreeMap<String, usize>,
) -> String {
    // 先按模式的中转名单搜（不管输入位置）：搜到了就说明卡的不是中转，而是输入位置。
    if let Some(position) = edge.input_index {
        if path_between(graph, successors, from, to, Some(&edge.via), None, binding).is_some() {
            return format!(
                "路径存在，但最后一跳不在 {} 的第 {position} 个输入位",
                edge.to
            );
        }
    }
    match path_between(graph, successors, from, to, None, edge.input_index, binding) {
        None => {
            // 连「不设限的最短路径」都没有：那就放开「不可穿过已绑定节点」这条再试一次。
            // 如果这样才有路，缺的不是结构信息，而是角色分配——一个节点只有一个角色。
            if path_between(graph, successors, from, to, Some(&edge.via), edge.input_index, &BTreeMap::new()).is_some() {
                return "唯一可用的路径要穿过本模式其它变量已经占住的节点（一个节点只有一个角色）".to_string();
            }
            return "两个节点之间没有有向数据流".to_string();
        }
        Some(path) => {
            // 沿途哪个中间节点把路挡住了：报它的 id 与原语（路径由固定顺序的 BFS 还原）。
            let blocked: Vec<String> = path
                .iter()
                .skip(1)
                .take(path.len().saturating_sub(2))
                .filter(|index| {
                    !edge.via.iter().any(|kind| *kind == graph.node(**index).kind.as_str())
                })
                .map(|index| format!("{}[{}]", graph.node(*index).id, graph.node(*index).kind.as_str()))
                .collect();
            if blocked.is_empty() {
                // 名单里的节点都通过了还不成立：那唯一的可能是要穿过的节点已被别的变量占住。
                return format!(
                    "沿途节点 {} 都在中转名单里，但这条路径仍不可用（中间节点已被占住或位置不符）",
                    path.iter()
                        .skip(1)
                        .take(path.len().saturating_sub(2))
                        .map(|index| graph.node(*index).id.clone())
                        .collect::<Vec<_>>()
                        .join(" ")
                );
            }
            if edge.via.is_empty() {
                return format!(
                    "途中被 {} 挡住：这条边没有声明中转名单，只接受直接边",
                    blocked.join(" ")
                );
            }
            format!(
                "途中被 {} 挡住：它不在允许的中转名单 [{}] 里",
                blocked.join(" "),
                edge.via.join("|")
            )
        }
    }
}
