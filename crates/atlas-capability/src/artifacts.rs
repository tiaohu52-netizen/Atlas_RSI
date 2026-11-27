//! 回执与血缘里「消费了哪些上游工件」的类型化边。
//!
//! 多级消费图的最小公共词法只承认两件事：产物的**内容地址**（`digest`）与
//! **运行标识**（`id`）。`digest` 按内容寻址，回答「这是哪一份字节」；`id` 标记
//! 生成方给这一次对象或运行的名字，回答「这是哪一次产物」。两者一起唯一定位
//! 一次产物——只比摘要会把不同运行的同一份内容合并，只比 id 会接受内容被替换。
//!
//! `level` 是被消费工件的证据层级（L0 对象 / L1 原始测量 / L2 派生量 /
//! L3 复合与裁定）；`precision` 只在虚构模型精度合同（P0–P4）参与时填写，
//! 省略表示该引用不参与精度合同。本模块只声明词法与逐字段校验，不计算摘要、
//! 不读取工件、不推断层级；校验一律 fail-closed，违规信息以字段名开头。

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// 类型化工件引用契约 id。
pub const SCHEMA_ARTIFACT_REF: &str = "atlas.artifact_ref/1";

/// 对象层级：被消费的工件本身。
pub const LEVEL_OBJECT: &str = "L0";
/// 原始测量层级：对对象直接测量得到的读数。
pub const LEVEL_MEASUREMENT: &str = "L1";
/// 派生量层级：由测量或其它派生量算出的量。
pub const LEVEL_DERIVED: &str = "L2";
/// 复合与裁定层级：跨越多个工件的结论或裁定。
pub const LEVEL_VERDICT: &str = "L3";

/// 一次工件消费的类型化引用。
///
/// `digest` 是内容寻址，`id` 是运行标识；两者一起唯一定位一次产物。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ArtifactRef {
    /// 产物契约 id；去首尾空白后必须非空。
    pub schema: String,
    /// 生成方自述的稳定种类名：去首尾空白后非空、无控制字符、不超过 64 个字符。
    pub kind: String,
    /// 证据层级；必须是 [`LEVEL_OBJECT`]、[`LEVEL_MEASUREMENT`]、
    /// [`LEVEL_DERIVED`]、[`LEVEL_VERDICT`] 之一。
    pub level: String,
    /// 虚构模型精度合同层级；`Some` 时必须是 P0–P4 之一，
    /// `None` 表示该引用不参与精度合同。
    pub precision: Option<String>,
    /// 内容地址；必须是 `sha256:` 前缀加 64 位小写十六进制。
    pub digest: String,
    /// 生成方给的对象或运行标识；去首尾空白后必须非空。
    pub id: String,
}

impl ArtifactRef {
    /// 逐字段校验本引用；空 `Vec` 表示有效，违规信息以字段名开头。
    pub fn violations(&self) -> Vec<String> {
        let mut violations = Vec::new();
        if self.schema.trim().is_empty() {
            violations.push("schema 为空".to_string());
        }
        let kind = self.kind.trim();
        if kind.is_empty() {
            violations.push("kind 为空（去首尾空白后必须非空）".to_string());
        } else if kind.chars().any(char::is_control) {
            violations.push("kind 含控制字符".to_string());
        } else if kind.chars().count() > 64 {
            violations.push(format!("kind 超过 64 个字符（{}）", kind.chars().count()));
        }
        if !matches!(
            self.level.as_str(),
            LEVEL_OBJECT | LEVEL_MEASUREMENT | LEVEL_DERIVED | LEVEL_VERDICT
        ) {
            violations.push(format!("level `{}` 不是 L0/L1/L2/L3 之一", self.level));
        }
        if let Some(precision) = &self.precision {
            if !matches!(precision.as_str(), "P0" | "P1" | "P2" | "P3" | "P4") {
                violations.push(format!("precision `{precision}` 不是 P0/P1/P2/P3/P4 之一"));
            }
        }
        match self.digest.strip_prefix("sha256:") {
            Some(hex) => {
                if hex.len() != 64
                    || !hex
                        .bytes()
                        .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
                {
                    violations.push(format!(
                        "digest `{}` 不是 sha256: 加 64 位小写十六进制",
                        self.digest
                    ));
                }
            }
            None => violations.push(format!("digest `{}` 缺少 sha256: 前缀", self.digest)),
        }
        if self.id.trim().is_empty() {
            violations.push("id 为空".to_string());
        }
        violations
    }
}

/// 多级消费图契约 id。
pub const SCHEMA_CONSUMPTION_GRAPH: &str = "atlas.consumption_graph/1";

/// 把证据层级映射为可比较的序：L0→0、L1→1、L2→2、L3→3；未知层级返回 `None`。
pub fn level_rank(level: &str) -> Option<u8> {
    match level {
        LEVEL_OBJECT => Some(0),
        LEVEL_MEASUREMENT => Some(1),
        LEVEL_DERIVED => Some(2),
        LEVEL_VERDICT => Some(3),
        _ => None,
    }
}

/// 把精度层级映射为可比较的序：P0→0（最高严谨）、P1→1、P2→2、P3→3、P4→4（最低严谨）；
/// 未知精度返回 `None`。
pub fn precision_tier(precision: &str) -> Option<u8> {
    match precision {
        "P0" => Some(0),
        "P1" => Some(1),
        "P2" => Some(2),
        "P3" => Some(3),
        "P4" => Some(4),
        _ => None,
    }
}

/// 消费图的一条类型化边：`to` 消费了 `from`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ConsumptionEdge {
    /// 上游工件引用 id；去首尾空白后必须非空，且必须存在于图中的节点。
    pub from: String,
    /// 下游工件引用 id；去首尾空白后必须非空，且必须存在于图中的节点。
    pub to: String,
    /// 边的关系名；去首尾空白后必须非空。
    pub relation: String,
}

/// 多级消费图：节点是一批类型化工件引用，边声明它们之间的消费关系。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ConsumptionGraph {
    /// 消费图契约 id；必须等于 [`SCHEMA_CONSUMPTION_GRAPH`]。
    pub schema: String,
    /// 图标识；去首尾空白后必须非空。
    pub id: String,
    /// 图中的工件引用节点。
    pub nodes: Vec<ArtifactRef>,
    /// 图中的消费关系边。
    pub edges: Vec<ConsumptionEdge>,
}

impl ConsumptionGraph {
    /// 逐项 fail-closed 校验整张消费图；空 `Vec` 表示有效，违规信息以字段名或
    /// `nodes[i]` / `edges[i]` 前缀开头。
    pub fn violations(&self) -> Vec<String> {
        let mut violations = Vec::new();
        if self.schema != SCHEMA_CONSUMPTION_GRAPH {
            violations.push(format!(
                "schema `{}` 不是 {}",
                self.schema, SCHEMA_CONSUMPTION_GRAPH
            ));
        }
        if self.id.trim().is_empty() {
            violations.push("id 为空".to_string());
        }

        for (index, node) in self.nodes.iter().enumerate() {
            for violation in node.violations() {
                violations.push(format!("nodes[{index}].{violation}"));
            }
        }

        let mut seen_ids: BTreeSet<String> = BTreeSet::new();
        let mut seen_pairs: BTreeSet<(String, String)> = BTreeSet::new();
        let mut id_to_index: BTreeMap<String, usize> = BTreeMap::new();
        for (index, node) in self.nodes.iter().enumerate() {
            let id = node.id.trim();
            if !id.is_empty() {
                if !seen_ids.insert(id.to_string()) {
                    violations.push(format!("nodes[{index}].id 重复：`{id}`"));
                } else {
                    id_to_index.entry(id.to_string()).or_insert(index);
                }
            }
            let pair = (node.digest.trim().to_string(), id.to_string());
            if !seen_pairs.insert(pair) {
                violations.push(format!(
                    "nodes[{index}] 的 (digest, id) 与前面的节点重复：`{id}`"
                ));
            }
        }

        let id_set: BTreeSet<String> = id_to_index.keys().cloned().collect();

        for (index, edge) in self.edges.iter().enumerate() {
            let from = edge.from.trim();
            let to = edge.to.trim();
            let relation = edge.relation.trim();
            if from.is_empty() {
                violations.push(format!("edges[{index}].from 为空"));
            }
            if to.is_empty() {
                violations.push(format!("edges[{index}].to 为空"));
            }
            if relation.is_empty() {
                violations.push(format!("edges[{index}].relation 为空"));
            }
            let from_exists = !from.is_empty() && id_set.contains(from);
            let to_exists = !to.is_empty() && id_set.contains(to);
            if !from.is_empty() && !from_exists {
                violations.push(format!("edges[{index}].from `{from}` 不在 nodes 中"));
            }
            if !to.is_empty() && !to_exists {
                violations.push(format!("edges[{index}].to `{to}` 不在 nodes 中"));
            }
            if !from.is_empty() && from == to {
                violations.push(format!("edges[{index}] 是自环：`{from}`"));
            }
            if from_exists && to_exists {
                let from_node = id_to_index.get(from).map(|node_index| &self.nodes[*node_index]);
                let to_node = id_to_index.get(to).map(|node_index| &self.nodes[*node_index]);
                if let (Some(from_node), Some(to_node)) = (from_node, to_node) {
                    if let (Some(from_rank), Some(to_rank)) =
                        (level_rank(&from_node.level), level_rank(&to_node.level))
                    {
                        if to_rank < from_rank {
                            violations.push(format!(
                                "edges[{index}] 层级回退：`{from}`（{}）→ `{to}`（{}），证据层级不能从高 L 回退到低 L",
                                from_node.level, to_node.level
                            ));
                        }
                    }
                    if let (Some(from_precision), Some(to_precision)) =
                        (from_node.precision.as_deref(), to_node.precision.as_deref())
                    {
                        if let (Some(from_tier), Some(to_tier)) =
                            (precision_tier(from_precision), precision_tier(to_precision))
                        {
                            if to_tier < from_tier {
                                violations.push(format!(
                                    "edges[{index}] 精度洗白：`{from}`（{from_precision}）→ `{to}`（{to_precision}），下游不能用更低严谨的精度冒充更高严谨的精度"
                                ));
                            }
                        }
                    }
                }
            }
        }

        let mut adjacency: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut indegree: BTreeMap<String, usize> = BTreeMap::new();
        for id in &id_set {
            adjacency.entry(id.clone()).or_default();
            indegree.entry(id.clone()).or_insert(0);
        }
        for edge in &self.edges {
            let from = edge.from.trim();
            let to = edge.to.trim();
            if id_set.contains(from) && id_set.contains(to) {
                adjacency
                    .entry(from.to_string())
                    .or_default()
                    .push(to.to_string());
                *indegree.entry(to.to_string()).or_insert(0) += 1;
            }
        }
        let mut queue: VecDeque<String> = VecDeque::new();
        for (id, degree) in &indegree {
            if *degree == 0 {
                queue.push_back(id.clone());
            }
        }
        let mut ordered = 0usize;
        while let Some(current) = queue.pop_front() {
            ordered += 1;
            if let Some(neighbors) = adjacency.get(&current).cloned() {
                for neighbor in neighbors {
                    if let Some(degree) = indegree.get_mut(&neighbor) {
                        *degree -= 1;
                        if *degree == 0 {
                            queue.push_back(neighbor);
                        }
                    }
                }
            }
        }
        if ordered < indegree.len() {
            let cyclic: Vec<String> = indegree
                .iter()
                .filter(|(_, degree)| **degree > 0)
                .map(|(id, _)| id.clone())
                .collect();
            violations.push(format!("检测到环，涉及节点：{}", cyclic.join(", ")));
        }

        for (index, node) in self.nodes.iter().enumerate() {
            let id = node.id.trim();
            if node.level != LEVEL_VERDICT || id.is_empty() {
                continue;
            }
            let has_incoming = self.edges.iter().any(|edge| edge.to.trim() == id);
            if !has_incoming {
                continue;
            }
            let has_evidence = self.ancestor_ids(id).iter().any(|ancestor| {
                id_to_index
                    .get(ancestor)
                    .map(|node_index| {
                        matches!(
                            self.nodes[*node_index].level.as_str(),
                            LEVEL_MEASUREMENT | LEVEL_DERIVED
                        )
                    })
                    .unwrap_or(false)
            });
            if !has_evidence {
                violations.push(format!(
                    "nodes[{index}].level 为 L3 的裁定缺少 L1 或 L2 证据：`{id}` 的传递祖先中没有 L1 或 L2"
                ));
            }
        }

        violations
    }

    /// 返回指定节点的全部传递祖先 id（确定性升序）。`node_id` 不存在，或整张图
    /// 无效/含环时返回 `Err`。
    pub fn ancestors(&self, node_id: &str) -> Result<Vec<String>, String> {
        let target = node_id.trim();
        if target.is_empty() {
            return Err("node_id 为空".to_string());
        }
        if !self.nodes.iter().any(|node| node.id.trim() == target) {
            return Err(format!("节点 `{target}` 不在图中"));
        }
        let violations = self.violations();
        if !violations.is_empty() {
            return Err(format!("图无效：{}", violations.join("; ")));
        }
        Ok(self.ancestor_ids(target))
    }

    /// 沿反向边收集给定节点的传递祖先 id（去重、升序），不校验图是否有效。
    fn ancestor_ids(&self, node_id: &str) -> Vec<String> {
        let mut reverse: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for edge in &self.edges {
            let from = edge.from.trim();
            let to = edge.to.trim();
            if from.is_empty() || to.is_empty() {
                continue;
            }
            reverse
                .entry(to.to_string())
                .or_default()
                .push(from.to_string());
        }
        let mut ancestors: BTreeSet<String> = BTreeSet::new();
        let mut stack: Vec<String> = vec![node_id.to_string()];
        while let Some(current) = stack.pop() {
            if let Some(parents) = reverse.get(&current) {
                for parent in parents {
                    if ancestors.insert(parent.clone()) {
                        stack.push(parent.clone());
                    }
                }
            }
        }
        ancestors.remove(node_id);
        ancestors.into_iter().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn artifact(
        level: &str,
        precision: Option<&str>,
        id: &str,
        digest_char: char,
    ) -> ArtifactRef {
        ArtifactRef {
            schema: SCHEMA_ARTIFACT_REF.to_string(),
            kind: format!("kind-{id}"),
            level: level.to_string(),
            precision: precision.map(str::to_string),
            digest: format!("sha256:{}", digest_char.to_string().repeat(64)),
            id: id.to_string(),
        }
    }

    fn edge(from: &str, to: &str) -> ConsumptionEdge {
        ConsumptionEdge {
            from: from.to_string(),
            to: to.to_string(),
            relation: "consumes".to_string(),
        }
    }

    fn graph(id: &str, nodes: Vec<ArtifactRef>, edges: Vec<ConsumptionEdge>) -> ConsumptionGraph {
        ConsumptionGraph {
            schema: SCHEMA_CONSUMPTION_GRAPH.to_string(),
            id: id.to_string(),
            nodes,
            edges,
        }
    }

    #[test]
    fn level_and_precision_ranks_are_ordered() {
        assert_eq!(level_rank(LEVEL_OBJECT), Some(0));
        assert_eq!(level_rank(LEVEL_VERDICT), Some(3));
        assert_eq!(level_rank("L9"), None);
        assert_eq!(precision_tier("P0"), Some(0));
        assert_eq!(precision_tier("P4"), Some(4));
        assert_eq!(precision_tier("PX"), None);
    }

    #[test]
    fn valid_chain_is_accepted_and_ancestors_sorted() {
        let g = graph(
            "g-valid",
            vec![
                artifact(LEVEL_OBJECT, None, "l0", 'a'),
                artifact(LEVEL_MEASUREMENT, Some("P1"), "l1", 'b'),
                artifact(LEVEL_DERIVED, Some("P2"), "l2", 'c'),
                artifact(LEVEL_VERDICT, Some("P2"), "l3", 'd'),
            ],
            vec![edge("l0", "l1"), edge("l1", "l2"), edge("l2", "l3")],
        );
        assert!(g.violations().is_empty(), "violations: {:?}", g.violations());
        assert_eq!(
            g.ancestors("l3"),
            Ok(vec!["l0".to_string(), "l1".to_string(), "l2".to_string()])
        );
        assert!(g.ancestors("missing").is_err());
    }

    #[test]
    fn cyclic_graph_is_rejected() {
        let g = graph(
            "g-cycle",
            vec![
                artifact(LEVEL_MEASUREMENT, None, "a", 'a'),
                artifact(LEVEL_MEASUREMENT, None, "b", 'b'),
            ],
            vec![edge("a", "b"), edge("b", "a")],
        );
        let violations = g.violations();
        assert!(violations.iter().any(|v| v.contains("环")), "{violations:?}");
        assert!(g.ancestors("a").is_err());
    }

    #[test]
    fn level_downgrade_is_rejected() {
        let g = graph(
            "g-downgrade",
            vec![
                artifact(LEVEL_DERIVED, None, "a", 'a'),
                artifact(LEVEL_MEASUREMENT, None, "b", 'b'),
            ],
            vec![edge("a", "b")],
        );
        let violations = g.violations();
        assert!(
            violations.iter().any(|v| v.contains("层级回退")),
            "{violations:?}"
        );
    }

    #[test]
    fn precision_laundering_is_rejected() {
        let g = graph(
            "g-launder",
            vec![
                artifact(LEVEL_DERIVED, Some("P2"), "a", 'a'),
                artifact(LEVEL_DERIVED, Some("P0"), "b", 'b'),
            ],
            vec![edge("a", "b")],
        );
        let violations = g.violations();
        assert!(
            violations.iter().any(|v| v.contains("精度洗白")),
            "{violations:?}"
        );
    }

    #[test]
    fn verdict_from_raw_objects_only_is_rejected() {
        let g = graph(
            "g-l3",
            vec![
                artifact(LEVEL_OBJECT, None, "l0", 'a'),
                artifact(LEVEL_VERDICT, None, "l3", 'b'),
            ],
            vec![edge("l0", "l3")],
        );
        let violations = g.violations();
        assert!(
            violations.iter().any(|v| v.contains("缺少 L1 或 L2")),
            "{violations:?}"
        );
    }

    #[test]
    fn duplicate_node_identity_is_rejected() {
        let g = graph(
            "g-dup",
            vec![
                artifact(LEVEL_MEASUREMENT, None, "dup", 'a'),
                artifact(LEVEL_MEASUREMENT, None, "dup", 'a'),
            ],
            vec![],
        );
        let violations = g.violations();
        assert!(
            violations.iter().any(|v| v.contains("重复")),
            "{violations:?}"
        );
    }
}
