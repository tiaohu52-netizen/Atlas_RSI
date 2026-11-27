//! 图构建：校验、对称化、度 / 体积 / 连通分量与拉普拉斯矩阵。

use std::collections::{BTreeMap, BTreeSet};

use super::types::{GraphDecl, SpectrumError};

/// 权重矩阵 + 节点索引。
pub(super) struct Weighted {
    pub(super) node_ids: Vec<String>,
    pub(super) index: BTreeMap<String, usize>,
    pub(super) w: Vec<Vec<f64>>,
    pub(super) degrees: Vec<f64>,
    pub(super) total_volume: f64,
    pub(super) components: usize,
}

fn validate_graph(graph: &GraphDecl) -> Result<(Vec<String>, BTreeMap<String, usize>), SpectrumError> {
    if graph.node_ids.is_empty() {
        return Err(SpectrumError::undetermined(
            "graph_empty: 没有声明任何节点",
        ));
    }
    let mut index: BTreeMap<String, usize> = BTreeMap::new();
    for (position, id) in graph.node_ids.iter().enumerate() {
        if id.is_empty() {
            return Err(SpectrumError::undetermined("node_id_empty: 节点 id 不能为空"));
        }
        if index.insert(id.clone(), position).is_some() {
            return Err(SpectrumError::undetermined(format!(
                "node_duplicate: 节点 `{id}` 重复声明"
            )));
        }
    }
    for edge in &graph.edges {
        if !index.contains_key(&edge.a) || !index.contains_key(&edge.b) {
            return Err(SpectrumError::undetermined(format!(
                "edge_node_unknown: 边 `{} -> {}` 指向未声明的节点",
                edge.a, edge.b
            )));
        }
        if !edge.weight.is_finite() {
            return Err(SpectrumError::undetermined(format!(
                "edge_weight_non_finite: 边 `{} -> {}` 的权重不是有限数",
                edge.a, edge.b
            )));
        }
        if edge.weight < 0.0 {
            return Err(SpectrumError::undetermined(format!(
                "edge_weight_negative: 边 `{} -> {}` 的权重为负（W >= 0 是谱理论的前提）",
                edge.a, edge.b
            )));
        }
    }
    Ok((graph.node_ids.clone(), index))
}

pub(super) fn build_weighted(graph: &GraphDecl, symmetrization: Option<&str>) -> Result<Weighted, SpectrumError> {
    let (node_ids, index) = validate_graph(graph)?;
    let n = node_ids.len();
    let directed_any = graph.edges.iter().any(|edge| edge.directed);
    // 对称化模式 sum/max/mean 把每条声明边当作单向贡献；declared_undirected / refuse
    // 把无向边同时写进两个方向。方向口径由调用方选择，内核不猜测。
    let both_directions = matches!(
        symmetrization,
        None | Some("declared_undirected") | Some("refuse")
    );
    let mut a = vec![vec![0.0f64; n]; n];
    for edge in &graph.edges {
        let i = index[&edge.a];
        let j = index[&edge.b];
        a[i][j] += edge.weight;
        if !edge.directed && both_directions {
            a[j][i] += edge.weight;
        }
    }
    let w: Vec<Vec<f64>> = match symmetrization {
        None => {
            if directed_any {
                return Err(SpectrumError::undetermined(
                    "symmetrization_undeclared: 图是有向的，但未声明 symmetrization；不默认取 (A+Aᵀ)/2",
                ));
            }
            a
        }
        Some("declared_undirected") => {
            if directed_any {
                return Err(SpectrumError::undetermined(
                    "symmetrization_mismatch: 声明 declared_undirected，但图中存在有向边",
                ));
            }
            a
        }
        Some("refuse") => {
            if directed_any {
                return Err(SpectrumError::undetermined(
                    "symmetrization_refused: 声明 refuse，但图是有向的；算子不自伴 ⇒ 不出谱结论",
                ));
            }
            a
        }
        Some("sum") => {
            let mut w = vec![vec![0.0f64; n]; n];
            for i in 0..n {
                for j in 0..n {
                    w[i][j] = a[i][j] + a[j][i];
                }
            }
            w
        }
        Some("max") => {
            let mut w = vec![vec![0.0f64; n]; n];
            for i in 0..n {
                for j in 0..n {
                    w[i][j] = a[i][j].max(a[j][i]);
                }
            }
            w
        }
        Some("mean") => {
            let mut w = vec![vec![0.0f64; n]; n];
            for i in 0..n {
                for j in 0..n {
                    w[i][j] = (a[i][j] + a[j][i]) / 2.0;
                }
            }
            w
        }
        Some(other) => {
            return Err(SpectrumError::undetermined(format!(
                "symmetrization_unknown: symmetrization `{other}` 未登记（declared_undirected / sum / max / mean / refuse）"
            )))
        }
    };

    let mut degrees = vec![0.0f64; n];
    let mut total_volume = 0.0;
    for i in 0..n {
        for j in 0..n {
            degrees[i] += w[i][j];
        }
        total_volume += degrees[i];
    }
    let components = components_of(&w);
    Ok(Weighted {
        node_ids,
        index,
        w,
        degrees,
        total_volume,
        components,
    })
}

/// 并查集求连通分量（无向，按 W > 0 连边）。
fn components_of(w: &[Vec<f64>]) -> usize {
    let n = w.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], x: usize) -> usize {
        let mut root = x;
        while parent[root] != root {
            root = parent[root];
        }
        let mut current = x;
        while parent[current] != root {
            let next = parent[current];
            parent[current] = root;
            current = next;
        }
        root
    }
    for i in 0..n {
        for j in (i + 1)..n {
            if w[i][j] > 0.0 {
                let ri = find(&mut parent, i);
                let rj = find(&mut parent, j);
                if ri != rj {
                    parent[ri] = rj;
                }
            }
        }
    }
    let mut roots: BTreeSet<usize> = BTreeSet::new();
    for i in 0..n {
        roots.insert(find(&mut parent, i));
    }
    roots.len()
}

pub(super) fn laplacian_matrix(
    weighted: &Weighted,
    convention: &str,
) -> Result<(Vec<f64>, Vec<String>), SpectrumError> {
    let n = weighted.node_ids.len();
    let mut matrix = vec![0.0f64; n * n];
    let mut zero_degree_nodes: Vec<String> = Vec::new();
    match convention {
        "combinatorial" => {
            for i in 0..n {
                matrix[i * n + i] = weighted.degrees[i];
                for j in 0..n {
                    if i != j {
                        matrix[i * n + j] = -weighted.w[i][j];
                    }
                }
            }
        }
        "normalized_sym" => {
            for i in 0..n {
                if weighted.degrees[i] <= 0.0 {
                    zero_degree_nodes.push(weighted.node_ids[i].clone());
                }
            }
            if !zero_degree_nodes.is_empty() {
                return Err(SpectrumError::undetermined(format!(
                    "normalized_zero_degree: 归一化约定在零度节点上无定义（{}）",
                    zero_degree_nodes.join(", ")
                )));
            }
            for i in 0..n {
                matrix[i * n + i] = 1.0;
                for j in 0..n {
                    if i != j {
                        matrix[i * n + j] =
                            -weighted.w[i][j] / (weighted.degrees[i] * weighted.degrees[j]).sqrt();
                    }
                }
            }
        }
        other => {
            return Err(SpectrumError::undetermined(format!(
                "convention_unknown: 拉普拉斯约定 `{other}` 未登记（combinatorial / normalized_sym）"
            )))
        }
    }
    Ok((matrix, zero_degree_nodes))
}

pub(super) fn unit_of(convention: &str, weight_unit: Option<&str>) -> String {
    match convention {
        "combinatorial" => weight_unit.unwrap_or("missing:weight_unit").to_string(),
        _ => "dimensionless".to_string(),
    }
}
