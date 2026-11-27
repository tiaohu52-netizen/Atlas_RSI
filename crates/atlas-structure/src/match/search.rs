//! 匹配判据里**只看图**的那一组：邻接表、有向路径搜索、一条边成不成立、近似命中挑哪条
//! 绑定、该先剥哪个变量。
//!
//! 它们回答的是「结构上到底成不成立」，`near_miss` 回答「差一点时说成什么」——
//! 拆开的是文件，不是判据：每个函数的约束、确定性与措辞都随函数原样搬过来，
//! 拆分的唯一理由是 800 行硬约束（AGENTS.md 禁止巨石文件）。

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::graph::ModelGraph;
use crate::pattern::{Pattern, PatternEdge, PatternNode};
use crate::MissingStructure;

use super::{Fit, fits};

/// 正向邻接表：`successors[i]` 是 `i` 的消费者下标，**按节点下标升序**。
///
/// 遍历顺序在这里一次定死，路径搜索结果因此与迭代器、哈希表的顺序无关。
pub(super) fn successors(graph: &ModelGraph) -> Vec<Vec<usize>> {
    let mut out: Vec<Vec<usize>> = vec![Vec::new(); graph.nodes.len()];
    for (index, node) in graph.nodes.iter().enumerate() {
        for id in &node.inputs {
            if let Some(source) = graph.index_of(id) {
                out[source].push(index);
            }
        }
    }
    out
}

/// 有向路径搜索（BFS）。约束见 [`edge_holds`]：只走原语在 `allowed` 里的中间节点，
/// 且不穿过本绑定里其它变量已占住的节点。
///
/// **确定性**：邻接表升序、队列先进先出、每个节点最多入队一次 ⇒ 命中时返回的
/// 是 hops 最少的那条路径，且同输入必然同路径。返回完整路径（含端点）。
/// `allowed = None` 表示不设中转限制——只用于诊断文本「本来差在哪」，不参与判据。
pub(super) fn path_between(
    graph: &ModelGraph,
    successors: &[Vec<usize>],
    from: usize,
    to: usize,
    allowed: Option<&[String]>,
    position: Option<usize>,
    binding: &BTreeMap<String, usize>,
) -> Option<Vec<usize>> {
    let count = graph.nodes.len();
    let mut parent: Vec<Option<usize>> = vec![None; count];
    let mut visited: Vec<bool> = vec![false; count];
    visited[from] = true;
    let mut queue: VecDeque<usize> = VecDeque::new();
    queue.push_back(from);
    while let Some(index) = queue.pop_front() {
        for &next in &successors[index] {
            if next == to {
                if let Some(want) = position {
                    let at_position = graph.node(to)
                        .inputs
                        .get(want)
                        .and_then(|id| graph.index_of(id));
                    if at_position != Some(index) {
                        continue;
                    }
                }
                parent[to] = Some(index);
                return Some(reconstruct(&parent, from, to));
            }
            if visited[next] || binding.values().any(|used| *used == next) {
                continue;
            }
            if allowed
                .is_some_and(|list| !list.iter().any(|kind| *kind == graph.node(next).kind.as_str()))
            {
                continue;
            }
            visited[next] = true;
            parent[next] = Some(index);
            queue.push_back(next);
        }
    }
    None
}

/// 由前驱表还原路径（`from` … `to`，含两端）。
fn reconstruct(parent: &[Option<usize>], from: usize, to: usize) -> Vec<usize> {
    let mut path = vec![to];
    let mut current = to;
    while let Some(previous) = parent[current] {
        path.push(previous);
        current = previous;
        if current == from {
            break;
        }
    }
    path.reverse();
    path
}

/// `source` 是否直接喂给 `target`（带位置约束时比 `inputs` 的那一位）。
///
/// 这是 `via` 出现之前的判据，**逐字保留**：没有中转名单的边行为一字不变，
/// 已有夹具与模式文件的含义因此不受这次扩展影响。
fn direct_link(graph: &ModelGraph, edge: &PatternEdge, source: usize, target: usize) -> bool {
    let node = graph.node(target);
    match edge.input_index {
        Some(position) => node
            .inputs
            .get(position)
            .and_then(|id| graph.index_of(id))
            .is_some_and(|found| found == source),
        None => node
            .inputs
            .iter()
            .any(|id| graph.index_of(id).is_some_and(|found| found == source)),
    }
}

/// 一条边在给定绑定下是否成立。
///
/// * `via` 为空 ⇒ [`direct_link`]（历史行为）；
/// * `via` 非空 ⇒ 存在一条从 `from` 到 `to` 的有向路径，中间节点原语全部在名单里，
///   且中间节点没有被本绑定的其它变量占住。直接边仍然算命中（中间节点集合为空时
///   「全部属于名单」恒真），所以加了 `via` 的模式不会丢掉原来能匹配的子图。
///
/// **只回答有没有，不返回路径**：标注里没有路径信息，两条候选路径不可能给出两种标注。
pub(super) fn edge_holds(
    graph: &ModelGraph,
    successors: &[Vec<usize>],
    edge: &PatternEdge,
    from: usize,
    to: usize,
    binding: &BTreeMap<String, usize>,
) -> bool {
    if edge.via.is_empty() {
        return direct_link(graph, edge, from, to);
    }
    path_between(graph, successors, from, to, Some(&edge.via), edge.input_index, binding).is_some()
}

/// 近似命中取「成员之间实际存在的边最多」的一条绑定。
///
/// 剥掉变量之后剩下的边约束变松，可能有多条绑定都满足；随便取一条会把说明指向
/// 一个结构上不连贯的对象。这里按成员间实际边数排序，同分再按成员 id 序列，
/// 因此结果是确定的、可复算的。
pub(super) fn coherent<'a>(graph: &ModelGraph, bindings: &'a [BTreeMap<String, usize>]) -> Option<&'a BTreeMap<String, usize>> {
    let mut scored: Vec<(usize, Vec<String>, &'a BTreeMap<String, usize>)> = bindings
        .iter()
        .filter(|binding| !binding.is_empty())
        .map(|binding| {
            let members: BTreeSet<usize> = binding.values().copied().collect();
            let mut internal = 0usize;
            for index in &members {
                internal += graph
                    .input_indices(*index)
                    .into_iter()
                    .filter(|input| members.contains(input))
                    .count();
            }
            let mut ids: Vec<String> = members.iter().map(|index| graph.node(*index).id.clone()).collect();
            ids.sort();
            (internal, ids, binding)
        })
        .collect();
    scored.sort_by(|left, right| {
        right.0.cmp(&left.0).then_with(|| left.1.cmp(&right.1))
    });
    scored.first().map(|(_, _, binding)| *binding)
}

/// 选一个要剥掉的变量：先剥**根本绑不上**的，剥的先后决定 `missing` 的详略，
/// 同一优先级内按候选数升序、变量名升序（完全确定，可复算）。
/// 返回 `(变量, 剥除优先级, 缺失说明)`。
pub(super) fn pick_victim(
    graph: &ModelGraph,
    pattern: &Pattern,
    vars: &[String],
) -> Option<(String, u8, MissingStructure)> {
    let mut best: Option<(u8, usize, String, MissingStructure)> = None;
    for var in vars {
        let Some(node) = pattern.node(var) else {
            continue;
        };
        let (rank, count, reason) = classify(graph, node);
        let entry = MissingStructure {
            what: format!("模式 {} 的节点变量 {var}", pattern.id),
            expected: node.expectation(),
            found: reason,
            ..Default::default()
        };
        let key = (rank, count);
        let replace = match &best {
            None => true,
            Some(previous) => key < (previous.0, previous.1),
        };
        if replace {
            best = Some((rank, count, var.clone(), entry));
        }
    }
    best.map(|(rank, _, var, entry)| (var, rank, entry))
}

/// `(剥除优先级, 候选数, 说明)`：
/// 0 = 图里缺判定所需的信息（最该报告的一条）；1 = 结构不符或根本没有该原语的节点；
/// 2 = 有候选，只是与其它变量不能同时成立（最后才剥它）。
fn classify(graph: &ModelGraph, node: &PatternNode) -> (u8, usize, String) {
    let mut ok = 0usize;
    let mut absent: Option<String> = None;
    let mut violated: Option<String> = None;
    let mut kind_present = false;
    for (index, candidate) in graph.nodes.iter().enumerate() {
        if !node
            .kinds
            .iter()
            .any(|kind| *kind == candidate.kind.as_str())
        {
            continue;
        }
        kind_present = true;
        match fits(graph, index, node) {
            Fit::Ok => ok += 1,
            Fit::Absent(reason) => {
                if absent.is_none() {
                    absent = Some(format!("最接近的节点 {} 缺：{reason}", candidate.id));
                }
            }
            Fit::Violated(reason) => {
                if violated.is_none() {
                    violated = Some(format!("最接近的节点 {} 不符：{reason}", candidate.id));
                }
            }
        }
    }
    if let Some(reason) = absent {
        return (0, ok, reason);
    }
    if ok > 0 {
        return (2, ok, format!("有 {ok} 个候选，但与其余结构无法同时成立"));
    }
    if let Some(reason) = violated {
        return (1, 0, reason);
    }
    if kind_present {
        return (1, 0, "该原语的节点存在，但属性/形状/单位条件不符".to_string());
    }
    (
        1,
        0,
        format!("图中没有原语 ∈ [{}] 的节点", node.kinds.join("|")),
    )
}
