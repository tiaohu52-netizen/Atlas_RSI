//! 可比性身份：来源 facet、tokenizer 解析与跨来源合并规则。
//!
//! 这部分回答一个问题：**两个 token 级数值能不能直接相减**。判定不靠 op 名
//! （词根启发式既漏开放词表里的真实聚合，又违反「不维护闭合算子表」），只靠
//! 图的结构事实——端口单位仍是 token 级，而操作数来源（model / corpus /
//!
//! tokenizer）不同。
//!
//! 来源按**集合**沿上游继承：不声明身份的中间节点不能把上游身份洗掉。

#![allow(dead_code)]

// 待合并：`graph.rs` 仍保留自己的 `comparability_violations`，本模块目前只有
// `canonical_ref` / `resolve_source_port` 被 `identity_compare` 使用。合并会改变
// `graph.comparability` 的行为，作为一次独立改动处理。

use std::collections::{BTreeMap, BTreeSet};

use atlas_core::Unit;

use super::{violation_unlocked, GraphViolation, RULE_COMPARABILITY};
use crate::contract::{ComputationInput, ComputationNode, NodeArg, NodePort};
use crate::identity::ValueIdentity;

/// token 级单位：数值的分母是 token，只有同一 tokenizer 下的两个值可比。
fn is_token_normalized(unit: &Unit) -> bool {
    matches!(unit.as_str(), "nat/token" | "bit/token" | "bits/token")
}

/// 一个操作数携带的可比性身份；未声明的维度留空（unknown）。
///
/// 三个维度都用「规范化后的对象 id」表示：input id 先换成它声明的 object id，
/// 同一个对象的不同别名因此不会被误判成两个对象。tokenizer 由 model / corpus
/// 对象的 facet 解析得到。每维是**集合**而不是单值：一个值可能由多个来源派生
/// （合并过的中间结果），来源集合必须传上去，否则跨来源相减会被中间节点洗掉。
#[derive(Debug, Default, Clone)]
struct SourceFacets {
    model: BTreeSet<String>,
    corpus: BTreeSet<String>,
    tokenizer: BTreeSet<String>,
    unit: Option<Unit>,
}

fn distinct(facets: &[SourceFacets], pick: fn(&SourceFacets) -> &BTreeSet<String>) -> BTreeSet<String> {
    facets
        .iter()
        .flat_map(|facets| pick(facets).iter().cloned())
        .filter(|value| !value.trim().is_empty())
        .collect()
}

impl SourceFacets {
    /// 还有维度没声明 ⇒ 需要从上游继承。
    fn needs_inherit(&self) -> bool {
        self.model.is_empty() || self.corpus.is_empty() || self.tokenizer.is_empty()
    }

    /// 只补自己空着的维度：已声明的身份优先，不被上游覆盖。
    fn fill_missing_from(&mut self, other: &Self) {
        if self.model.is_empty() {
            self.model.extend(other.model.iter().cloned());
        }
        if self.corpus.is_empty() {
            self.corpus.extend(other.corpus.iter().cloned());
        }
        if self.tokenizer.is_empty() {
            self.tokenizer.extend(other.tokenizer.iter().cloned());
        }
    }
}

/// 来源解析器：一次 `graph_violations` 内共享缓存与环保护。
pub(super) struct FacetResolver<'a> {
    nodes: &'a BTreeMap<&'a str, &'a ComputationNode>,
    inputs: &'a BTreeMap<&'a str, &'a ComputationInput>,
    objects: &'a BTreeMap<&'a str, &'a crate::identity::ComputationObject>,
    /// (node, port) → 已解析的来源（含上游继承）。
    memo: BTreeMap<(&'a str, &'a str), Option<SourceFacets>>,
    /// 正在解析的端口，用于切断环。
    visiting: BTreeSet<(&'a str, &'a str)>,
}

impl<'a> FacetResolver<'a> {
    pub(super) fn new(
        nodes: &'a BTreeMap<&'a str, &'a ComputationNode>,
        inputs: &'a BTreeMap<&'a str, &'a ComputationInput>,
        objects: &'a BTreeMap<&'a str, &'a crate::identity::ComputationObject>,
    ) -> Self {
        Self {
            nodes,
            inputs,
            objects,
            memo: BTreeMap::new(),
            visiting: BTreeSet::new(),
        }
    }

    /// 解析一个操作数的来源身份（input / object / 上游端口 + 继承）。
    fn facets(&mut self, arg: &'a NodeArg) -> Option<SourceFacets> {
        source_facets(
            arg,
            self.nodes,
            self.inputs,
            self.objects,
            &mut self.memo,
            &mut self.visiting,
        )
    }
}

/// 端口自己声明的身份（不含上游继承）。
fn local_facets(
    identity: &ValueIdentity,
    inputs: &BTreeMap<&str, &ComputationInput>,
    objects: &BTreeMap<&str, &crate::identity::ComputationObject>,
) -> SourceFacets {
    SourceFacets {
        model: identity
            .model
            .iter()
            .map(|id| canonical_ref(id, inputs))
            .collect(),
        corpus: identity
            .corpus
            .iter()
            .map(|id| canonical_ref(id, inputs))
            .collect(),
        tokenizer: tokenizer_of_refs(
            identity.model.as_deref(),
            identity.corpus.as_deref(),
            inputs,
            objects,
        )
        .into_iter()
        .collect(),
        unit: Some(identity.unit.clone()),
    }
}

/// 解析一个操作数携带的来源身份（input / object / 上游端口 + 继承）。
///
/// **为什么要继承**：端口身份没声明的维度要从上游取。一个不写 model / corpus
/// 的中间节点（`vendor.poly` 之类）否则会把 `ce_a` 的模型身份洗掉，让
/// 「ce_a + ce_b」在下游看起来只有 ce_b 一个来源，跨模型相减直接放行。
///
/// **为什么要 memo**：同一端口会被多个下游反复引用；旧实现每次沿链重算，
/// 深图上是 O(深度 × 引用数)。`memo` 以 (node, port) 为单位缓存整条链的结果，
/// 每个端口在一次 `graph_violations` 里只算一次。`visiting` 防环——校验层本应
/// 已拒绝成环的图，但 `graph_violations` 是公开入口，不能靠调用方保证。
fn source_facets<'a>(
    arg: &'a NodeArg,
    nodes: &BTreeMap<&'a str, &'a ComputationNode>,
    inputs: &BTreeMap<&'a str, &'a ComputationInput>,
    objects: &BTreeMap<&'a str, &'a crate::identity::ComputationObject>,
    memo: &mut BTreeMap<(&'a str, &'a str), Option<SourceFacets>>,
    visiting: &mut BTreeSet<(&'a str, &'a str)>,
) -> Option<SourceFacets> {
    if let Some(id) = arg.object.as_deref() {
        return objects.get(id).copied().map(object_facets);
    }
    if let Some(id) = arg.input.as_deref() {
        let input = inputs.get(id).copied()?;
        let mut facets = SourceFacets {
            unit: input.effective_unit(),
            ..SourceFacets::default()
        };
        if let Some(object) = input
            .object
            .as_deref()
            .and_then(|object_id| objects.get(object_id))
            .copied()
        {
            apply_object_facets(&mut facets, object);
        }
        return Some(facets);
    }
    let source = nodes.get(arg.node.as_deref()?).copied()?;
    let port = resolve_source_port(source, &arg.output)?;
    let key = (source.id.as_str(), port.name.as_str());
    if let Some(cached) = memo.get(&key) {
        return cached.clone();
    }
    let mut facets = local_facets(&port.identity, inputs, objects);
    if facets.needs_inherit() && visiting.insert(key) {
        for upstream in &source.args {
            if let Some(inherited) = source_facets(upstream, nodes, inputs, objects, memo, visiting) {
                facets.fill_missing_from(&inherited);
            }
        }
        visiting.remove(&key);
    }
    memo.insert(key, Some(facets.clone()));
    Some(facets)
}

fn object_facets(object: &crate::identity::ComputationObject) -> SourceFacets {
    let mut facets = SourceFacets::default();
    apply_object_facets(&mut facets, object);
    facets
}

fn apply_object_facets(
    facets: &mut SourceFacets,
    object: &crate::identity::ComputationObject,
) {
    match object.kind {
        crate::identity::ObjectKind::Model => {
            facets.model.insert(object.id.clone());
        }
        crate::identity::ObjectKind::Corpus => {
            facets.corpus.insert(object.id.clone());
        }
        _ => {}
    }
    if facets.tokenizer.is_empty() {
        facets.tokenizer.extend(object.tokenizer().map(str::to_string));
    }
}

/// 端口身份里的引用 id 若是输入 id，就换成它声明的对象 id；
/// 否则原样保留。
pub(super) fn canonical_ref(id: &str, inputs: &BTreeMap<&str, &ComputationInput>) -> String {
    inputs
        .get(id)
        .and_then(|input| input.object.as_deref())
        .unwrap_or(id)
        .to_string()
}

/// 从端口身份的 model / corpus 引用解析 tokenizer。
///
/// 解析链两段：先按 id 查对象，id 也可能是 input id（再经 `input.object` 查）。
/// 任何一环缺失返回 `None`；unknown 不参与拒绝，避免把「不知道」误判成「不同」。
///
/// model 与 corpus 声明了**不同** tokenizer 时，这条测量身份自相矛盾。这里
/// 仍返回第一个（保持「解析」语义），冲突本身由
/// [`tokenizer_declarations`] 单独暴露给规则。
fn tokenizer_of_refs(
    model: Option<&str>,
    corpus: Option<&str>,
    inputs: &BTreeMap<&str, &ComputationInput>,
    objects: &BTreeMap<&str, &crate::identity::ComputationObject>,
) -> Option<String> {
    tokenizer_declarations(model, corpus, inputs, objects)
        .into_iter()
        .next()
}

/// 端口身份的 model / corpus 各自声明了什么 tokenizer（去重后）。
///
/// 正常只有一个；两个不同值 = 测量身份自相矛盾，规则据此报违规。
fn tokenizer_declarations(
    model: Option<&str>,
    corpus: Option<&str>,
    inputs: &BTreeMap<&str, &ComputationInput>,
    objects: &BTreeMap<&str, &crate::identity::ComputationObject>,
) -> Vec<String> {
    let mut resolved: Vec<String> = [model, corpus]
        .into_iter()
        .flatten()
        .filter_map(|id| {
            objects
                .get(id)
                .and_then(|object| object.tokenizer())
                .map(str::to_string)
                .or_else(|| {
                    inputs
                        .get(id)
                        .and_then(|input| input.object.as_deref())
                        .and_then(|object_id| objects.get(object_id))
                        .and_then(|object| object.tokenizer())
                        .map(str::to_string)
                })
        })
        .collect();
    resolved.dedup();
    resolved
}

pub(super) fn resolve_source_port<'a>(
    node: &'a ComputationNode,
    output: &str,
) -> Option<&'a NodePort> {
    if output.trim().is_empty() {
        match node.outputs.as_slice() {
            [only] => Some(only),
            _ => None,
        }
    } else {
        node.outputs.iter().find(|port| port.name == output)
    }
}

/// 单个节点端口身份的自相矛盾：model 与 corpus 声明的 tokenizer 不一致。
///
/// 这与「跨来源合并」是两件事：即使该节点只有一个操作数、或输出已归一化，
/// 一条声称「用 tokenizer A 的模型读 tokenizer B 的语料」的测量也无法解释。
fn identity_conflicts(
    node: &ComputationNode,
    inputs: &BTreeMap<&str, &ComputationInput>,
    objects: &BTreeMap<&str, &crate::identity::ComputationObject>,
) -> Vec<GraphViolation> {
    let mut out = Vec::new();
    for port in &node.outputs {
        let declarations = tokenizer_declarations(
            port.identity.model.as_deref(),
            port.identity.corpus.as_deref(),
            inputs,
            objects,
        );
        if declarations.len() < 2 {
            continue;
        }
        out.push(violation_unlocked(
            RULE_COMPARABILITY,
            format!(
                "节点 `{}` 的端口 `{}` 同时声明了 tokenizer {}；\
                 一条测量的 model 与 corpus 必须共用同一 tokenizer，\
                 否则 token 级数值没有共同分母",
                node.id,
                port.name,
                declarations.join(" / ")
            ),
            vec![
                "让该测量的 model 与 corpus 指向同一 tokenizer 的对象".to_string(),
                "或把输出换成与 token 无关的单位（如 `nat/char`）后另建比较节点".to_string(),
            ],
        ));
    }
    out
}

/// 跨 model / corpus / tokenizer 合并规则。
///
/// 只在「消费节点的输出仍是 token 级」时触发：说明这不是归一化节点，
/// 两个不同来源的 token 级值被直接算术合并了。输出换成 `nat/char` 等与
/// token 无关的单位时，该节点本身就是归一化，允许。
///
/// **不按 op 名判断**：词根启发式（`sub` / `diff` / `agg` …）既漏开放词表里的
/// 真实聚合，也与「Atlas 不维护闭合算子表」的原则相抵。合并是否成立只由
/// 图的结构事实决定——端口单位仍是 token 级、操作数来源不同。因此任何 op
/// （内建或外部）只要这样建边都会被拒绝，而单操作数节点永远不会命中。
///
/// 来源按**集合**收集并沿上游继承（见 [`source_facets`]）：不声明身份的
/// 中间节点不能把上游的 model / corpus / tokenizer 洗掉。
pub(super) fn comparability_violations<'a>(
    node: &'a ComputationNode,
    resolver: &mut FacetResolver<'a>,
) -> Vec<GraphViolation> {
    let mut out = identity_conflicts(node, resolver.inputs, resolver.objects);
    if !node
        .outputs
        .iter()
        .any(|port| is_token_normalized(&port.identity.unit))
    {
        return out;
    }
    let facets: Vec<SourceFacets> = node
        .args
        .iter()
        .filter_map(|arg| resolver.facets(arg))
        .filter(|facets| facets.unit.as_ref().is_some_and(is_token_normalized))
        .collect();
    for (facet_name, values) in [
        ("model", distinct(&facets, |facets| &facets.model)),
        ("corpus", distinct(&facets, |facets| &facets.corpus)),
        ("tokenizer", distinct(&facets, |facets| &facets.tokenizer)),
    ] {
        if values.len() < 2 {
            continue;
        }
        let label = values.into_iter().collect::<Vec<_>>().join(" / ");
        let unlock = vec![
            format!(
                "在 `{}` 之前插入一个输出为与 token 无关单位（如 `nat/char`）的归一化节点，\
                 让两边先归一到同一 {facet_name} 口径",
                node.id
            ),
            format!(
                "或只保留同一个 {facet_name} 的操作数（当前是 {label}），把另一路先各自归一化再合并"
            ),
        ];
        out.push(violation_unlocked(
            RULE_COMPARABILITY,
            format!(
                "节点 `{}` 直接聚合了不同 {facet_name} 的 token 级值（{label}）；\
                 跨 {facet_name} 的比较 / 相减必须先经过输出为与 token 无关单位\
                 （如 `nat/char`）的可比性节点，不能隐式换算",
                node.id
            ),
            unlock,
        ));
    }
    out
}