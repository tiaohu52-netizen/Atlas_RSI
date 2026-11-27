//! 偏序内核：量化格点、逐对比较、商集偏序与 Dilworth / Mirsky / 拓扑序。

use super::types::*;

/// 量化格点。`Cell` 之间只有整数比较，没有浮点 ULP 依赖。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct Cell(pub(super) i64);

/// 一个轴槽位。
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Slot {
    /// 该轴不在该候选的剖面里（scope 边界，不是缺口）。
    Absent,
    /// 有读数但落不到格点上（真实缺口）。
    Invalid(String),
    /// 量化格点。
    Value(Cell),
}

/// 准备好的输入。
#[derive(Debug, Clone)]
pub(super) struct Prepared {
    pub(super) axes: Vec<AxisDecl>,
    pub(super) candidates: Vec<CandidateDecl>,
    /// `slots[candidate][axis]`。
    pub(super) slots: Vec<Vec<Slot>>,
    /// `calibers[candidate][axis]`。
    pub(super) calibers: Vec<Vec<Option<String>>>,
}

fn validate_axes(axes: &[AxisDecl]) -> Result<(), OrderError> {
    if axes.is_empty() {
        return Err(OrderError::undetermined("axes_empty: 没有声明任何轴"));
    }
    let mut seen: Vec<&str> = Vec::with_capacity(axes.len());
    for axis in axes {
        if axis.id.is_empty() {
            return Err(OrderError::undetermined("axis_id_empty: 轴 id 不能为空"));
        }
        if seen.iter().any(|id| *id == axis.id.as_str()) {
            return Err(OrderError::undetermined(format!(
                "axis_duplicate: 轴 `{}` 重复声明",
                axis.id
            )));
        }
        if !axis.quantum.is_finite() {
            return Err(OrderError::undetermined(format!(
                "axis_quantum_non_finite: 轴 `{}` 的 quantum 不是有限数",
                axis.id
            )));
        }
        if axis.quantum <= 0.0 {
            return Err(OrderError::undetermined(format!(
                "axis_quantum_not_positive: 轴 `{}` 的 quantum 必须 > 0",
                axis.id
            )));
        }
        if axis.direction != "max" && axis.direction != "min" {
            return Err(OrderError::undetermined(format!(
                "axis_direction_unknown: 轴 `{}` 的方向 `{}` 未登记（只有 max / min）",
                axis.id, axis.direction
            )));
        }
        seen.push(axis.id.as_str());
    }
    Ok(())
}

fn cell_of(axis: &AxisDecl, value: f64) -> Result<Cell, String> {
    if !value.is_finite() {
        return Err(format!("读数 {value} 非有限"));
    }
    let scaled = value / axis.quantum;
    if !scaled.is_finite() || scaled.abs() > 9.0e18 {
        return Err(format!("读数 {value} 超出量化格点范围"));
    }
    Ok(Cell(scaled.round() as i64))
}

pub(super) fn prepare(request: &OrderRequest) -> Result<Prepared, OrderError> {
    validate_axes(&request.axes)?;
    if request.candidates.is_empty() {
        return Err(OrderError::undetermined(
            "candidates_empty: 空点集 ⇒ 没有序结论",
        ));
    }
    let mut candidate_ids: Vec<&str> = Vec::with_capacity(request.candidates.len());
    for candidate in &request.candidates {
        if candidate.id.is_empty() {
            return Err(OrderError::undetermined("candidate_id_empty: 候选 id 不能为空"));
        }
        if candidate_ids.iter().any(|id| *id == candidate.id.as_str()) {
            return Err(OrderError::undetermined(format!(
                "candidate_duplicate: 候选 `{}` 重复声明",
                candidate.id
            )));
        }
        candidate_ids.push(candidate.id.as_str());
    }
    let mut slots = Vec::with_capacity(request.candidates.len());
    let mut calibers = Vec::with_capacity(request.candidates.len());
    for candidate in &request.candidates {
        let mut row: Vec<Slot> = vec![Slot::Absent; request.axes.len()];
        let mut caliber_row: Vec<Option<String>> = vec![None; request.axes.len()];
        for reading in &candidate.readings {
            let Some(axis_index) = request
                .axes
                .iter()
                .position(|axis| axis.id == reading.axis)
            else {
                return Err(OrderError::undetermined(format!(
                    "reading_axis_unknown: 候选 `{}` 的读数指向未声明的轴 `{}`",
                    candidate.id, reading.axis
                )));
            };
            caliber_row[axis_index] = reading.caliber.clone();
            row[axis_index] = match cell_of(&request.axes[axis_index], reading.value) {
                Ok(cell) => Slot::Value(cell),
                Err(reason) => Slot::Invalid(format!("轴 `{}`：{}", reading.axis, reason)),
            };
        }
        slots.push(row);
        calibers.push(caliber_row);
    }
    Ok(Prepared {
        axes: request.axes.clone(),
        candidates: request.candidates.clone(),
        slots,
        calibers,
    })
}

/// 轴上弱序：`b` 在声明方向上不劣于 `a`。
fn weakly_le(axis: &AxisDecl, a: Cell, b: Cell) -> bool {
    if axis.direction == "max" {
        b.0 >= a.0
    } else {
        b.0 <= a.0
    }
}

/// 轴上严格更优：不劣且不同格。
fn strictly_less(axis: &AxisDecl, a: Cell, b: Cell) -> bool {
    a != b && weakly_le(axis, a, b)
}

/// 内部关系。
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Relation {
    Dominates,
    DominatedBy,
    Tradeoff,
    Indifferent,
    Undetermined,
}

/// 一对候选的内部评估。
#[derive(Debug, Clone)]
pub(super) struct PairAssessment {
    pub(super) relation: Relation,
    pub(super) shared: Vec<usize>,
    pub(super) left_better: Vec<String>,
    pub(super) right_better: Vec<String>,
    pub(super) gaps: Vec<String>,
    pub(super) left_only: Vec<String>,
    pub(super) right_only: Vec<String>,
    pub(super) conditional: bool,
}

pub(super) fn compare_pair(prepared: &Prepared, left: usize, right: usize) -> PairAssessment {
    let mut shared: Vec<usize> = Vec::new();
    let mut gaps: Vec<String> = Vec::new();
    let mut left_only: Vec<String> = Vec::new();
    let mut right_only: Vec<String> = Vec::new();

    for axis in 0..prepared.axes.len() {
        let name = prepared.axes[axis].id.clone();
        match (&prepared.slots[left][axis], &prepared.slots[right][axis]) {
            (Slot::Absent, Slot::Absent) => {}
            (Slot::Absent, _) => right_only.push(name),
            (_, Slot::Absent) => left_only.push(name),
            (Slot::Invalid(reason), _) => {
                gaps.push(format!("left 侧 {reason}"));
            }
            (_, Slot::Invalid(reason)) => {
                gaps.push(format!("right 侧 {reason}"));
            }
            (Slot::Value(_), Slot::Value(_)) => {
                let left_caliber = prepared.calibers[left][axis].clone().unwrap_or_default();
                let right_caliber = prepared.calibers[right][axis].clone().unwrap_or_default();
                if left_caliber != right_caliber {
                    gaps.push(format!(
                        "轴 `{name}` 口径不等（left=`{left_caliber}`，right=`{right_caliber}`）"
                    ));
                } else {
                    shared.push(axis);
                }
            }
        }
    }

    let conditional = !gaps.is_empty();
    let mut left_better: Vec<String> = Vec::new();
    let mut right_better: Vec<String> = Vec::new();
    let relation = if shared.is_empty() {
        Relation::Undetermined
    } else {
        for axis in &shared {
            let left_cell = match prepared.slots[left][*axis] {
                Slot::Value(cell) => cell,
                _ => continue,
            };
            let right_cell = match prepared.slots[right][*axis] {
                Slot::Value(cell) => cell,
                _ => continue,
            };
            let axis_decl = &prepared.axes[*axis];
            if strictly_less(axis_decl, right_cell, left_cell) {
                left_better.push(axis_decl.id.clone());
            } else if strictly_less(axis_decl, left_cell, right_cell) {
                right_better.push(axis_decl.id.clone());
            }
        }
        if left_better.is_empty() && right_better.is_empty() {
            Relation::Indifferent
        } else if right_better.is_empty() {
            Relation::Dominates
        } else if left_better.is_empty() {
            Relation::DominatedBy
        } else {
            Relation::Tradeoff
        }
    };

    PairAssessment {
        relation,
        shared,
        left_better,
        right_better,
        gaps,
        left_only,
        right_only,
        conditional,
    }
}

pub(super) fn relation_label(relation: &Relation) -> &'static str {
    match relation {
        Relation::Dominates => "dominates",
        Relation::DominatedBy => "dominated_by",
        Relation::Tradeoff => "tradeoff",
        Relation::Indifferent => "indifferent",
        Relation::Undetermined => "undetermined",
    }
}

/// 商集上的偏序。
#[derive(Debug, Clone)]
pub(super) struct ClassPoset {
    /// 每个类的成员（原始切片索引）。
    classes: Vec<Vec<usize>>,
    /// 类标签（成员 id 用 `+` 连接）。
    labels: Vec<String>,
    /// 严格序矩阵：`worse[a][b]` 表示类 `a` 严格劣于类 `b`。
    worse: Vec<Vec<bool>>,
}

impl ClassPoset {
    pub(super) fn new(axis_ids: &[String], directions: &[String], cells: &[Vec<i64>], member_ids: &[String]) -> Self {
        let mut groups: std::collections::BTreeMap<Vec<i64>, Vec<usize>> =
            std::collections::BTreeMap::new();
        for (member, row) in cells.iter().enumerate() {
            groups.entry(row.clone()).or_default().push(member);
        }
        let mut classes: Vec<Vec<usize>> = groups.into_values().collect();
        classes.sort_by(|a, b| member_ids[a[0]].cmp(&member_ids[b[0]]));
        let labels: Vec<String> = classes
            .iter()
            .map(|members| {
                members
                    .iter()
                    .map(|m| member_ids[*m].clone())
                    .collect::<Vec<String>>()
                    .join("+")
            })
            .collect();
        let rows: Vec<Vec<i64>> = classes
            .iter()
            .map(|members| cells[members[0]].clone())
            .collect();
        let m = classes.len();
        let mut worse: Vec<Vec<bool>> = vec![vec![false; m]; m];
        for a in 0..m {
            for b in 0..m {
                if a == b {
                    continue;
                }
                let mut all_weak = true;
                let mut strict = false;
                for axis in 0..axis_ids.len() {
                    let left = Cell(rows[a][axis]);
                    let right = Cell(rows[b][axis]);
                    let axis_decl = AxisDecl {
                        id: axis_ids[axis].clone(),
                        direction: directions[axis].clone(),
                        quantum: 1.0,
                        unit: None,
                    };
                    if !weakly_le(&axis_decl, left, right) {
                        all_weak = false;
                        break;
                    }
                    if left != right {
                        strict = true;
                    }
                }
                worse[a][b] = all_weak && strict;
            }
        }
        ClassPoset {
            classes,
            labels,
            worse,
        }
    }

    pub(super) fn m(&self) -> usize {
        self.classes.len()
    }

    pub(super) fn maximal(&self) -> Vec<usize> {
        (0..self.m())
            .filter(|candidate| !(0..self.m()).any(|other| self.worse[other][*candidate]))
            .collect()
    }

    fn predecessors(&self, class: usize) -> Vec<usize> {
        (0..self.m())
            .filter(|other| self.worse[*other][class])
            .collect()
    }

    fn successors(&self, class: usize) -> Vec<usize> {
        (0..self.m())
            .filter(|other| self.worse[class][*other])
            .collect()
    }
}

/// Kuhn 最大匹配。
fn kuhn(
    adjacency: &[Vec<usize>],
    right_count: usize,
) -> (Vec<Option<usize>>, Vec<Option<usize>>) {
    let left_count = adjacency.len();
    let mut pair_left: Vec<Option<usize>> = vec![None; left_count];
    let mut pair_right: Vec<Option<usize>> = vec![None; right_count];
    for left in 0..left_count {
        let mut seen = vec![false; right_count];
        try_kuhn(
            left,
            adjacency,
            &mut pair_left,
            &mut pair_right,
            &mut seen,
        );
    }
    (pair_left, pair_right)
}

fn try_kuhn(
    left: usize,
    adjacency: &[Vec<usize>],
    pair_left: &mut [Option<usize>],
    pair_right: &mut [Option<usize>],
    seen: &mut [bool],
) -> bool {
    for right in &adjacency[left] {
        if seen[*right] {
            continue;
        }
        seen[*right] = true;
        let occupied_by = pair_right[*right];
        let improve = match occupied_by {
            None => true,
            Some(other) => try_kuhn(other, adjacency, pair_left, pair_right, seen),
        };
        if improve {
            pair_left[left] = Some(*right);
            pair_right[*right] = Some(left);
            return true;
        }
    }
    false
}

/// Dilworth 证书：最小链覆盖 + 最大反链 + 宽度。
pub(super) fn dilworth(poset: &ClassPoset) -> (Vec<Vec<usize>>, Vec<usize>, usize) {
    let m = poset.m();
    let adjacency: Vec<Vec<usize>> = (0..m)
        .map(|left| (0..m).filter(|right| poset.worse[left][*right]).collect())
        .collect();
    let (pair_left, pair_right) = kuhn(&adjacency, m);
    let matching = pair_left.iter().filter(|p| p.is_some()).count();

    // 从自由左点出发的交替可达集。
    let mut z_left = vec![false; m];
    let mut z_right = vec![false; m];
    let mut stack: Vec<usize> = (0..m)
        .filter(|left| pair_left[*left].is_none())
        .collect();
    for &left in &stack {
        z_left[left] = true;
    }
    while let Some(left) = stack.pop() {
        for right in &adjacency[left] {
            if pair_left[left] == Some(*right) {
                continue;
            }
            if z_right[*right] {
                continue;
            }
            z_right[*right] = true;
            if let Some(back) = pair_right[*right] {
                if !z_left[back] {
                    z_left[back] = true;
                    stack.push(back);
                }
            }
        }
    }
    let antichain: Vec<usize> = (0..m)
        .filter(|class| z_left[*class] && !z_right[*class])
        .collect();

    // 链覆盖：从没有前驱的类出发，沿匹配后继走。
    let mut chains: Vec<Vec<usize>> = Vec::new();
    for start in 0..m {
        if pair_right[start].is_some() {
            continue;
        }
        let mut chain: Vec<usize> = Vec::new();
        let mut current = start;
        loop {
            chain.push(current);
            match pair_left[current] {
                Some(next) => current = next,
                None => break,
            }
        }
        chains.push(chain);
    }

    let width = m - matching;
    (chains, antichain, width)
}

/// 拓扑序（严格序的 DAG）。
pub(super) fn topological(poset: &ClassPoset) -> Option<Vec<usize>> {
    let m = poset.m();
    let mut indegree: Vec<usize> = vec![0; m];
    for class in 0..m {
        for successor in poset.successors(class) {
            indegree[successor] += 1;
        }
    }
    let mut ready: Vec<usize> = (0..m).filter(|c| indegree[*c] == 0).collect();
    ready.sort_by(|a, b| poset.labels[*a].cmp(&poset.labels[*b]));
    let mut order: Vec<usize> = Vec::with_capacity(m);
    let mut cursor = 0;
    while cursor < ready.len() {
        let class = ready[cursor];
        cursor += 1;
        order.push(class);
        let mut newly: Vec<usize> = Vec::new();
        for successor in poset.successors(class) {
            indegree[successor] -= 1;
            if indegree[successor] == 0 {
                newly.push(successor);
            }
        }
        newly.sort_by(|a, b| poset.labels[*a].cmp(&poset.labels[*b]));
        ready.extend(newly);
    }
    if order.len() == m {
        Some(order)
    } else {
        None
    }
}

/// Mirsky 分层。
pub(super) fn mirsky(poset: &ClassPoset) -> Option<(Vec<usize>, Vec<Vec<usize>>, usize)> {
    let m = poset.m();
    let order = topological(poset)?;
    let mut ranks: Vec<usize> = vec![1; m];
    for class in order {
        for predecessor in poset.predecessors(class) {
            if ranks[predecessor] + 1 > ranks[class] {
                ranks[class] = ranks[predecessor] + 1;
            }
        }
    }
    let height = ranks.iter().copied().max().unwrap_or(0);
    let mut layers: Vec<Vec<usize>> = vec![Vec::new(); height];
    for (class, rank) in ranks.iter().enumerate() {
        layers[rank - 1].push(class);
    }
    Some((ranks, layers, height))
}

pub(super) fn labels_of(poset: &ClassPoset, classes: &[usize]) -> Vec<String> {
    classes.iter().map(|class| poset.labels[*class].clone()).collect()
}
