//! 开放结构模式匹配：IR 模型描述 + 模式 → 对象与角色标注（设计 §4 `pattern`）。
//!
//! 四件事在本模块里是硬要求：
//!
//! 1. **匹配只看结构**：原语类别、边的位置对应、通用属性谓词。节点名字在任何判定分支里
//!    都不被读取（有测试用完全不同的命名跑出同一个结果）。
//! 2. **模式是输入数据**：`PatternRequest::patterns` 由调用方带进来；新增角色不需要改 Rust。
//! 3. **匹配不上不是失败，也不是 `other`**：没命中的子图照样是合法对象，以 `unannotated`
//!    出现在输出里、照样可寻址；**差一点**命中的，逐条写出缺的结构信息（`MissingStructure`），
//!    绝不把角色默认成某个模式（§2.5 第三条）。
//! 4. **结果可复算**：同一个输入跑两次必须逐字节一样。路径传递边只回答「有没有这条路」，
//!    不把选中的路径写进标注，所以两条候选路径不可能给出两种标注；其余的排序、去重、
//!    取最长前缀的规则都写在函数文档里。
//!
//! 本模块的文件划分只服务于 800 行硬约束（AGENTS.md 禁止巨石文件），不改变任何判据：
//! 这里是**公共类型与一次匹配的编排**（`compute` / `annotate` / 近似匹配与回溯搜索），
//! 子模块 `search` 收「只看图」的结构判据，子模块 `near_miss` 收「差一点命中」的诊断文字。
//! 搬动是逐字的：函数体、诊断文本、阈值默认值都没改，只是换了 visibility 声明。

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::StructureError;
use crate::graph::ModelGraph;
use crate::pattern::{Pattern, PatternNode, Predicate};
use crate::repeat::{find_repeated_blocks, RepeatGroup, RepeatOptions, verify_declared_repeats};
use crate::MissingStructure;

mod near_miss;
mod search;

pub use self::near_miss::edge_near_miss;
use self::near_miss::informative;
use self::search::{coherent, edge_holds, pick_victim, successors};

/// 没有任何模式覆盖时的角色名。**它不是 `other` 桶**：它表示「这条流还没被任何模式解释」，
/// 对象本身照样可寻址、可读出、可改写。
pub const ROLE_UNANNOTATED: &str = "unannotated";
/// 由结构重复得到的层对象的角色名。
pub const ROLE_REPEATED_BLOCK: &str = "repeated_block";

/// 匹配可信度。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum MatchKind {
    /// 模式的全部必需变量都绑上了，且每条边、每个谓词都成立（没有松弛）。
    /// 对 `repeated_block` 对象，它表示同构是逐点核实过的。
    Exact,
    /// 结构上接近但有松弛：`covered_ratio` = 绑上的必需变量数 / 必需变量总数。
    /// `0.0` 表示没有任何模式覆盖到这个对象——它仍然是合法对象。
    Structural {
        /// 覆盖比例（[0,1]）。
        covered_ratio: f64,
    },
}

/// 一个对象的一条标注。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RoleAnnotation {
    /// 对象地址：模式锚点变量的绑定节点，或重复块的块根。
    pub object_id: String,
    /// 角色名。命中模式 = 模式自带的 `role`；否则 [`ROLE_UNANNOTATED`] / [`ROLE_REPEATED_BLOCK`]。
    pub role: String,
    /// 依据哪个模式。**没匹配任何模式时是 `None`，不是某个「默认模式」**。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pattern_id: Option<String>,
    /// 可信度。
    pub confidence: MatchKind,
    /// 该对象由哪些图节点构成（升序）。
    pub members: Vec<String>,
    /// 差一点命中时，缺了哪些结构信息。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missing: Vec<MissingStructure>,
}

/// 标注文档（`atlas.role_annotation/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RoleAnnotationDocument {
    /// 固定为 [`crate::SCHEMA_ROLE_ANNOTATION`]。
    pub schema: String,
    /// 原样回指模型摘要，保证标注可追溯到那次导出。
    pub model_digest: String,
    /// 全部对象标注（按 `object_id` 升序）。
    pub annotations: Vec<RoleAnnotation>,
    /// 结构重复组：层身份的唯一来源。
    pub repeats: Vec<RepeatGroup>,
    /// 图/前端层面缺的结构信息（含生产者 `missing` 的透传）。
    pub missing: Vec<MissingStructure>,
}

/// 匹配代价参数。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct MatchOptions {
    /// 回溯预算：只限制搜索代价。用尽时在文档 `missing` 里写明「未穷尽」，
    /// 绝不把「没搜完」说成「没有」。
    #[serde(default = "default_budget")]
    pub max_backtracks: usize,
    /// 近邻诊断的边覆盖下限（百分比，0–100）：只有匹配到**至少**这个比例边的模式
    /// 才报「差一条边」的 `missing`。
    ///
    /// **为什么它是数据而不是 Rust 里的判断**：这条下限只决定报告多少噪音，不决定任何
    /// 匹配结果——写进模式集请求的 `options` 就能改；设成 100 等于关掉这项报告（严格
    /// 前缀永远小于全部边）。ATLAS.md §1.4 禁止的是「阈值冒充判据」，所以这里把它摆在
    /// 调用方手里，并在文档里说明它不参与识别。
    #[serde(default = "default_near_miss_min_edge_percent")]
    pub near_miss_min_edge_percent: u8,
}

impl Default for MatchOptions {
    fn default() -> Self {
        Self { max_backtracks: default_budget(), near_miss_min_edge_percent: default_near_miss_min_edge_percent() }
    }
}

fn default_budget() -> usize {
    200_000
}

/// 近邻诊断的默认下限：一半边匹配才报告。这是**噪音过滤器的初值**，
/// 由请求里的 `options` 覆盖；它不是「像不像某个结构」的判据。
fn default_near_miss_min_edge_percent() -> u8 {
    50
}

/// 一次匹配请求的全部结构输入：IR 模型描述 + 模式。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PatternRequest {
    /// IR 模型描述。
    pub graph: ModelGraph,
    /// 调用方带进来的模式（可以任意新增；本 crate 不认识它们也能跑）。
    #[serde(default)]
    pub patterns: Vec<Pattern>,
    /// 按 id 引用随二进制分发的模式。
    #[serde(default)]
    pub shipped: Vec<String>,
    /// 匹配参数。
    #[serde(default)]
    pub options: MatchOptions,
    /// 重复结构参数。
    #[serde(default)]
    pub repeats: RepeatOptions,
}

impl PatternRequest {
    /// 展开模式表（自带在前，按 id 取的分发模式在后）。
    pub fn resolve(&self) -> Result<Vec<Pattern>, StructureError> {
        let set = crate::pattern::PatternSet {
            schema: crate::SCHEMA_PATTERN_SET.to_string(),
            patterns: self.patterns.clone(),
            shipped: self.shipped.clone(),
            options: self.options.clone(),
            repeats: self.repeats.clone(),
        };
        set.resolve()
    }
}

/// 节点对一个模式变量的适应情况。
pub(crate) enum Fit {
    /// 可以绑定。
    Ok,
    /// 图里缺判定所需的信息（属性键缺失、形状/单位未声明）。
    Absent(String),
    /// 有信息且与之冲突。
    Violated(String),
}

/// 纯函数：IR 模型描述 + 模式 → 对象与角色标注。
pub fn compute(input: &PatternRequest) -> Result<RoleAnnotationDocument, StructureError> {
    input.graph.validate()?;
    let patterns = input.resolve()?;
    let mut annotations: Vec<RoleAnnotation> = Vec::new();
    let mut missing: Vec<MissingStructure> = input.graph.missing.clone();
    let mut covered: BTreeSet<usize> = BTreeSet::new();
    let mut exact_objects: BTreeSet<String> = BTreeSet::new();

    // **两趟**：先收齐全部模式的精确命中，再决定谁需要近似说明。
    // 「这批节点没被别的模式解释过」是相对整批模式成立的条件；边匹配边判断会让
    // 报告内容取决于 `resolve()` 给出的模式顺序，而顺序是实现细节，不该进结论。
    let mut runs: Vec<(&Pattern, Vec<RoleAnnotation>)> = Vec::with_capacity(patterns.len());
    let mut searched: Vec<Vec<MissingStructure>> = Vec::with_capacity(patterns.len());
    for pattern in &patterns {
        let (exact, notes) = exact_annotations(input, pattern);
        for annotation in &exact {
            exact_objects.insert(annotation.object_id.clone());
            for id in &annotation.members {
                if let Some(index) = input.graph.index_of(id) {
                    covered.insert(index);
                }
            }
        }
        searched.push(notes);
        runs.push((pattern, exact));
    }
    for (index, (pattern, exact)) in runs.iter().enumerate() {
        annotations.extend(exact.iter().cloned());
        missing.extend(searched[index].clone());
        if exact.is_empty() {
            // `covered` 此刻只含**各模式精确命中**占住的节点：重复块还没进来。
            // 「别的模式已经解释了这批节点」用的就是这个含义（见 edge_near_miss）。
            missing.extend(approximate_annotations(input, pattern, &mut annotations));
            missing.extend(edge_near_miss(input, pattern, &covered));
        }
    }

    // 结构重复：层对象。名字不参与，见 repeat.rs。
    let mut repeats = find_repeated_blocks(&input.graph, &input.repeats)?;
    let declared_missing = verify_declared_repeats(&input.graph, &input.graph.repeats)?;
    let violations: Vec<String> = declared_missing.iter().map(|entry| entry.what.clone()).collect();
    for group in &input.graph.repeats {
        if !violations
            .iter()
            .any(|what| what.contains(group.id.as_str()))
        {
            repeats.push(RepeatGroup {
                id: group.id.clone(),
                signature: format!("verified:{}", group.signature),
                blocks: group.blocks.clone(),
                declared: true,
            });
        }
    }
    missing.extend(declared_missing);
    for group in &repeats {
        for block in &group.blocks {
            if exact_objects.contains(&block.object_id) {
                continue;
            }
            annotations.push(RoleAnnotation {
                object_id: block.object_id.clone(),
                role: ROLE_REPEATED_BLOCK.to_string(),
                pattern_id: None,
                confidence: MatchKind::Exact,
                members: block.nodes.clone(),
                missing: Vec::new(),
            });
            for id in &block.nodes {
                if let Some(index) = input.graph.index_of(id) {
                    covered.insert(index);
                }
            }
        }
    }

    // **没有任何模式覆盖的节点仍是合法对象**：逐个以 `unannotated` 登记，保证可寻址。
    for (index, node) in input.graph.nodes.iter().enumerate() {
        if covered.contains(&index) {
            continue;
        }
        annotations.push(RoleAnnotation {
            object_id: node.id.clone(),
            role: ROLE_UNANNOTATED.to_string(),
            pattern_id: None,
            confidence: MatchKind::Structural { covered_ratio: 0.0 },
            members: vec![node.id.clone()],
            missing: Vec::new(),
        });
    }

    annotations.sort_by(|left, right| {
        left.object_id
            .cmp(&right.object_id)
            .then_with(|| left.role.cmp(&right.role))
    });
    annotations.dedup();
    missing.sort_by(|left, right| left.what.cmp(&right.what).then_with(|| left.expected.cmp(&right.expected)));
    missing.dedup();
    Ok(RoleAnnotationDocument {
        schema: crate::SCHEMA_ROLE_ANNOTATION.to_string(),
        model_digest: input.graph.model_digest.clone(),
        annotations,
        repeats,
        missing,
    })
}

/// 一个模式的标注结果 + 搜索过程里发现的结构性缺失。
pub struct PatternOutcome {
    /// 标注（精确命中若干条；没有精确命中时最多一条 `unannotated` 的近似说明）。
    pub annotations: Vec<RoleAnnotation>,
    /// 搜索预算未穷尽之类的说明。
    pub search_missing: Vec<MissingStructure>,
    /// 只差一条边时「缺的是哪条边、什么结构」的说明（设计 §2.5 第三条）。
    ///
    /// 单模式视角：这里没有别的模式可比，所以只按覆盖下限过滤。批量标注走
    /// [`compute`]，那里额外要求这些节点没被别的模式的精确命中占住。
    pub near_miss: Vec<MissingStructure>,
}

/// 对单个模式做匹配：先穷举精确命中，没有再给一条带 `missing` 的近似说明。
pub fn annotate(input: &PatternRequest, pattern: &Pattern) -> PatternOutcome {
    let (mut annotations, mut search_missing) = exact_annotations(input, pattern);
    let mut near_miss = Vec::new();
    if annotations.is_empty() {
        let mut approximated = Vec::new();
        search_missing.extend(approximate_annotations(input, pattern, &mut approximated));
        annotations.extend(approximated);
        // 单模式视角：没有别的模式可比，`claimed` 取空集（精确命中为零，也就没占住节点）。
        near_miss = edge_near_miss(input, pattern, &BTreeSet::new());
    }
    PatternOutcome { annotations, search_missing, near_miss }
}

/// 精确命中（可能为空）+ 本次搜索自身的说明（回溯预算是否用尽）。
fn exact_annotations(input: &PatternRequest, pattern: &Pattern) -> (Vec<RoleAnnotation>, Vec<MissingStructure>) {
    let graph = &input.graph;
    let mut search = Search::new(graph, pattern, input.options.max_backtracks);
    let bindings = search.bindings();
    let mut annotations = Vec::new();
    for binding in &bindings {
        let mut members: Vec<String> = binding
            .values()
            .map(|index| graph.node(*index).id.clone())
            .collect();
        members.sort();
        annotations.push(RoleAnnotation {
            object_id: object_of(graph, pattern, binding),
            role: pattern.role.clone(),
            pattern_id: Some(pattern.id.clone()),
            confidence: MatchKind::Exact,
            members,
            missing: Vec::new(),
        });
    }
    annotations.sort_by(|left, right| left.object_id.cmp(&right.object_id));
    annotations.dedup();
    (annotations, search.notes())
}

/// 差一点命中的近似说明（最多一条，追加进 `annotations`）+ 搜索自身的说明。
///
/// 返回的 `missing` 一定带回：必需变量全被剥光时（覆盖比例 0）已经没有对象可标注，
/// 但「这个模式本来要什么、图里缺什么」仍然是用户要读的信息（§2.5 第三条）。
fn approximate_annotations(
    input: &PatternRequest,
    pattern: &Pattern,
    annotations: &mut Vec<RoleAnnotation>,
) -> Vec<MissingStructure> {
    let (dropped, approximate) = approximate(&input.graph, pattern, input.options.max_backtracks);
    match approximate {
        // 近似对象自己带着这些缺失；没有对象可标注时才把它们升到文档级。
        Some(annotation) => {
            annotations.push(annotation);
            Vec::new()
        }
        None => dropped,
    }
}

/// 近似匹配：逐个剥掉绑不上的必需变量，直到剩下的部分能绑上；
/// 每剥一个都记下「模式要什么、图里有什么」。角色一律是 `unannotated`——
/// **不把差一点命中升格成角色**，那是 §2.5 禁止的「强行归类」。
///
/// 返回的 `missing` 一定带回：必需变量全被剥光时（覆盖比例 0）已经没有对象可标注，
/// 但「这个模式本来要什么、图里缺什么」仍然是用户要读的信息（§2.5 第三条）。
fn approximate(
    graph: &ModelGraph,
    pattern: &Pattern,
    budget: usize,
) -> (Vec<MissingStructure>, Option<RoleAnnotation>) {
    let required = pattern.required_vars();
    let mut vars: Vec<String> = required.clone();
    let mut dropped: Vec<(u8, MissingStructure)> = Vec::new();
    loop {
        let reduced = reduce(pattern, &vars);
        let mut search = Search::new(graph, &reduced, budget);
        let bindings = search.bindings();
        if let Some(binding) = coherent(graph, &bindings) {
            let ratio = if required.is_empty() {
                0.0
            } else {
                vars.len() as f64 / required.len() as f64
            };
            // 「差一点命中」必须仍然陈述一段**结构关系**：边全被剥光时剩下的只是
            // 一堆互不相干的节点，那就不是近似命中，不该伪装成一个对象。
            if ratio <= 0.0 || reduced.edges.is_empty() {
                return (informative(dropped), None);
            }
            let mut members: Vec<String> = binding
                .values()
                .map(|index| graph.node(*index).id.clone())
                .collect();
            members.sort();
            let explanation: Vec<MissingStructure> = dropped.iter().map(|(_, entry)| entry.clone()).collect();
            return (
                informative(dropped),
                Some(RoleAnnotation {
                    object_id: object_of(graph, &reduced, binding),
                    role: ROLE_UNANNOTATED.to_string(),
                    pattern_id: Some(pattern.id.clone()),
                    confidence: MatchKind::Structural { covered_ratio: ratio },
                    members,
                    missing: explanation,
                }),
            );
        }
        if vars.is_empty() {
            return (informative(dropped), None);
        }
        match pick_victim(graph, pattern, &vars) {
            Some((var, rank, entry)) => {
                dropped.push((rank, entry));
                vars.retain(|item| item != &var);
            }
            None => return (informative(dropped), None),
        }
    }
}

/// 把模式限制到给定变量子集：保留被选中的必需变量与全部可选变量，
/// 边只保留两端都在子集里的。
fn reduce(pattern: &Pattern, vars: &[String]) -> Pattern {
    let nodes: Vec<PatternNode> = pattern
        .nodes
        .iter()
        .filter(|node| node.optional || vars.contains(&node.var))
        .cloned()
        .collect();
    let kept: Vec<String> = nodes.iter().map(|node| node.var.clone()).collect();
    let edges = pattern
        .edges
        .iter()
        .filter(|edge| kept.contains(&edge.from) && kept.contains(&edge.to))
        .cloned()
        .collect();
    Pattern {
        id: pattern.id.clone(),
        role: pattern.role.clone(),
        nodes,
        edges,
        notes: pattern.notes.clone(),
        output: pattern.output.clone().filter(|output| kept.contains(output)),
    }
}

/// 标注对象的地址：优先模式的锚点变量，锚点没绑上时取绑定里 id 最小的节点。
fn object_of(graph: &ModelGraph, pattern: &Pattern, binding: &BTreeMap<String, usize>) -> String {
    let anchor = pattern.anchor_var();
    if let Some(index) = binding.get(&anchor) {
        return graph.node(*index).id.clone();
    }
    binding
        .values()
        .map(|index| graph.node(*index).id.clone())
        .min()
        .unwrap_or_default()
}

/// 单个 (变量, 节点) 的适应判定：原语类别 → 属性谓词 → 形状/单位要求。
pub(crate) fn fits(graph: &ModelGraph, index: usize, node: &PatternNode) -> Fit {
    let candidate = graph.node(index);
    if !node
        .kinds
        .iter()
        .any(|kind| *kind == candidate.kind.as_str())
    {
        return Fit::Violated(format!(
            "原语是 {}，模式要求 ∈ [{}]",
            candidate.kind.as_str(),
            node.kinds.join("|")
        ));
    }
    for predicate in &node.attrs {
        match predicate.evaluate(&candidate.attrs) {
            Predicate::Satisfied => {}
            Predicate::Absent(reason) => return Fit::Absent(reason),
            Predicate::Violated(reason) => return Fit::Violated(reason),
        }
    }
    if node.needs_shape {
        if candidate.shape.is_empty() {
            return Fit::Absent("形状未声明（前端没导出这条流的维长）".to_string());
        }
        if candidate.shape.iter().any(|axis| axis.length().is_none()) {
            return Fit::Absent("部分轴的长度未导出".to_string());
        }
    }
    if node.needs_unit && candidate.unit.as_deref().unwrap_or("").is_empty() {
        return Fit::Absent("单位未声明".to_string());
    }
    Fit::Ok
}

/// 回溯搜索：必需变量全绑 + 边全部成立。可选变量绑得上就绑，绑不上不记缺失。
///
/// **搜索顺序是固定的**：候选表按节点下标升序、变量按「候选数升序再变量名升序」排列、
/// 邻接表升序。任何一步都不依赖哈希表迭代顺序，所以同输入必得同结果（有复算测试）。
pub(crate) struct Search<'a> {
    graph: &'a ModelGraph,
    pattern: &'a Pattern,
    successors: Vec<Vec<usize>>,
    candidates: BTreeMap<String, Vec<usize>>,
    used: usize,
    budget: usize,
    exhausted: bool,
}

impl<'a> Search<'a> {
    pub(crate) fn new(graph: &'a ModelGraph, pattern: &'a Pattern, budget: usize) -> Self {
        let mut candidates = BTreeMap::new();
        for node in &pattern.nodes {
            let list: Vec<usize> = (0..graph.nodes.len())
                .filter(|index| matches!(fits(graph, *index, node), Fit::Ok))
                .collect();
            candidates.insert(node.var.clone(), list);
        }
        Self { graph, pattern, successors: successors(graph), candidates, used: 0, budget, exhausted: false }
    }

    pub(crate) fn notes(&self) -> Vec<MissingStructure> {
        if !self.exhausted {
            return Vec::new();
        }
        vec![MissingStructure {
            what: format!("模式 {} 的匹配搜索", self.pattern.id),
            expected: "穷尽所有同构子图".to_string(),
            found: format!("回溯预算 {} 用尽，结果只覆盖已搜到的部分", self.budget),
            ..Default::default()
        }]
    }

    /// 全部精确绑定（按对象地址升序去重）。
    pub(crate) fn bindings(&mut self) -> Vec<BTreeMap<String, usize>> {
        let mut order: Vec<String> = self.pattern.required_vars();
        order.sort_by(|left, right| self.size(left).cmp(&self.size(right)).then_with(|| left.cmp(right)));
        let mut out = Vec::new();
        let mut bound: BTreeMap<String, usize> = BTreeMap::new();
        self.search(&order, 0, &mut bound, &mut out);
        out.sort_by(|left, right| {
            left.values()
                .map(|index| self.graph.node(*index).id.clone())
                .collect::<Vec<_>>()
                .cmp(&right.values().map(|index| self.graph.node(*index).id.clone()).collect::<Vec<_>>())
        });
        out.dedup();
        out
    }

    fn size(&self, var: &str) -> usize {
        self.candidates.get(var).map(Vec::len).unwrap_or_default()
    }

    fn search(
        &mut self,
        order: &[String],
        depth: usize,
        bound: &mut BTreeMap<String, usize>,
        out: &mut Vec<BTreeMap<String, usize>>,
    ) {
        if self.used >= self.budget {
            self.exhausted = true;
            return;
        }
        if depth == order.len() {
            // 可选变量：能加就加，加不上不影响 Exact。
            let mut final_binding = bound.clone();
            for node in &self.pattern.nodes {
                if !node.optional {
                    continue;
                }
                let Some(var) = self.candidates.get(&node.var) else { continue };
                for index in var {
                    if final_binding.values().any(|used| used == index) {
                        continue;
                    }
                    final_binding.insert(node.var.clone(), *index);
                    if self.consistent(&final_binding) {
                        break;
                    }
                    final_binding.remove(&node.var);
                }
            }
            if self.consistent(&final_binding) {
                out.push(final_binding);
            }
            return;
        }
        let var = order[depth].clone();
        let Some(candidates) = self.candidates.get(&var).cloned() else {
            return;
        };
        for index in candidates {
            self.used += 1;
            if self.used >= self.budget {
                self.exhausted = true;
                return;
            }
            if bound.values().any(|used| *used == index) {
                continue;
            }
            bound.insert(var.clone(), index);
            if self.consistent(bound) {
                self.search(order, depth + 1, bound, out);
            }
            bound.remove(&var);
        }
    }

    /// 已绑定变量之间的边是否全部成立（未绑定的边推迟检查），边的成立按 [`edge_holds`]。
    ///
    /// 单调性保证不重不漏：加绑定只会**减少**可用的中转节点，不会凭空造出一条路径，
    /// 所以部分绑定通过、完整绑定失败的组合会在最后一步被拒；反过来完整绑定能过的
    /// 每一步部分绑定也都过。检查顺序因此不影响最终的绑定集合。
    fn consistent(&self, bound: &BTreeMap<String, usize>) -> bool {
        for edge in &self.pattern.edges {
            let (Some(from), Some(to)) = (bound.get(&edge.from), bound.get(&edge.to)) else {
                continue;
            };
            if from == to {
                return false;
            }
            if !edge_holds(self.graph, &self.successors, edge, *from, *to, bound) {
                return false;
            }
        }
        true
    }
}
