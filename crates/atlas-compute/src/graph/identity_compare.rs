//! 同量算术边上的 task / frame / scope / condition / estimator 身份检查。
//!
//! 这里的 op 白名单表达的是**算术语义**：这些内建算子消费的应是同一测量关系下的值。
//! 投影和可供性等算子允许方向/需求来自不同对象，不在本规则内。
//! 未知后端 op 的语义由后端负责；Atlas 不根据 op 名称猜，只有节点显式声明
//! `operand_identity: same_quantity` 时才执行本规则。
//!
//! 条件 facet（`split` / `skeleton` / `alpha` / `seed`）仅在双方都声明且不同时拒绝。
//! `split` 的规范来源是语料对象（真实产物把 split 写在 D 上），条件对象显式声明时优先；
//! 其余三个只从条件对象读取。缺失或 `null` 表示「不知道」，不冒充相等，也不判成不同。
//! 节点 `meta.alpha` 是节点参数而不是测量身份，本规则不比较它。

use std::collections::BTreeMap;

use serde_json::Value;

use crate::contract::{ComputationInput, ComputationNode, NodeArg};
use crate::identity::{ComputationObject, ObjectKind, OperandIdentity, ValueIdentity};

use super::identity::{canonical_ref, resolve_source_port};
use super::{violation_unlocked, GraphViolation, RULE_IDENTITY_COMPARABILITY};

/// 参与边比较的条件 facet。
const CONDITION_FACETS: [&str; 4] = ["split", "skeleton", "alpha", "seed"];

/// 一个操作数解析出的条件上下文：规范化后的条件 id + 已声明的 facet。
#[derive(Debug, Default)]
struct ConditionView {
    id: Option<String>,
    facets: BTreeMap<&'static str, FacetValue>,
}

#[derive(Debug)]
struct FacetValue {
    value: String,
    source: String,
}

/// 参与比较的一个操作数。
struct Operand<'a> {
    index: usize,
    identity: &'a ValueIdentity,
    condition: ConditionView,
    /// 来源是 `atlas.const` 字面量：没有估计误差，`estimator` 不参与边比较。
    literal: bool,
}

fn source_identity<'a>(
    arg: &NodeArg,
    nodes: &BTreeMap<&'a str, &'a ComputationNode>,
    formulas: &atlas_formula::Library,
) -> Option<(&'a ValueIdentity, bool)> {
    let node = nodes.get(arg.node.as_deref()?)?;
    let port = resolve_source_port(node, &arg.output)?;
    Some((
        &port.identity,
        crate::op_meta::is_literal_source(&node.op, formulas),
    ))
}

/// 端口是否真的声明了测量身份。
///
/// 纯常量、未回填的内部端口只有 `unknown/n/a`；这种身份表示“不知道”，
/// 不能拿来和真实测量比较，也不能当成已对齐。缺身份不在此规则拒绝，
/// 但也不会被解释成相等。
fn has_declared_identity(identity: &ValueIdentity) -> bool {
    let estimator_declared = !identity.estimator.trim().is_empty()
        && identity.estimator.as_str() != "unknown";
    estimator_declared
        || identity.scope != atlas_core::Scope::NotApplicable
        || identity.model.is_some()
        || identity.corpus.is_some()
        || identity.condition.is_some()
        || identity.variable.is_some()
        || identity.task.is_some()
        || identity.frame.is_some()
}

fn facet_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

fn collect_facets(
    facets: &mut BTreeMap<&'static str, FacetValue>,
    object: &ComputationObject,
    role: &str,
    names: &[&'static str],
) {
    for name in names {
        if facets.contains_key(name) {
            continue;
        }
        let Some(value) = object.facet(name).filter(|value| !value.is_null()) else {
            continue;
        };
        facets.insert(
            name,
            FacetValue {
                value: facet_text(value),
                source: format!("{role} `{}`", object.id),
            },
        );
    }
}

/// 解析操作数的条件 facet。
///
/// 条件引用先经 inputs 规范化成对象 id，再读条件对象；`split` 缺失时回退到
/// 该操作数的语料对象。条件 id 即使无法解析成对象也保留，供 `comparable_with`
/// 做 id 级比较。
fn condition_view(
    identity: &ValueIdentity,
    inputs: &BTreeMap<&str, &ComputationInput>,
    objects: &BTreeMap<&str, &ComputationObject>,
) -> ConditionView {
    let mut view = ConditionView {
        id: identity
            .condition
            .as_deref()
            .map(|reference| canonical_ref(reference, inputs)),
        facets: BTreeMap::new(),
    };
    if let Some(object) = view
        .id
        .as_deref()
        .and_then(|id| objects.get(id))
        .copied()
        .filter(|object| object.kind == ObjectKind::Condition)
    {
        collect_facets(&mut view.facets, object, "condition", &CONDITION_FACETS);
    }
    if !view.facets.contains_key("split") {
        if let Some(object) = identity
            .corpus
            .as_deref()
            .map(|reference| canonical_ref(reference, inputs))
            .as_deref()
            .and_then(|id| objects.get(id))
            .copied()
            .filter(|object| object.kind == ObjectKind::Corpus)
        {
            collect_facets(&mut view.facets, object, "corpus", &["split"]);
        }
    }
    view
}

/// 两个条件 id 规范化后相等。任一未声明都不算相等（unknown 不冒充对齐）。
fn same_condition(left: &ConditionView, right: &ConditionView) -> bool {
    left.id.is_some() && left.id == right.id
}

/// 双方都声明且值不同的 facet；只在一侧声明的 facet 保持 unknown。
fn facet_conflicts(left: &ConditionView, right: &ConditionView) -> Vec<String> {
    CONDITION_FACETS
        .iter()
        .filter_map(|name| {
            let left = left.facets.get(name)?;
            let right = right.facets.get(name)?;
            (left.value != right.value).then(|| {
                format!(
                    "{name} `{}`（{}）对 `{}`（{}）",
                    left.value, left.source, right.value, right.source
                )
            })
        })
        .collect()
}

/// 该节点是否执行操作数身份一致性检查。
///
/// 内建算子按语义表判断；未知后端 op 不猜，只有显式声明 `same_quantity`
/// 才执行，显式 `independent` 或省略都表示不由本规则判断。
fn checks_operand_identity(node: &ComputationNode, formulas: &atlas_formula::Library) -> bool {
    match node.operand_identity.as_ref() {
        Some(relation) => *relation == OperandIdentity::SameQuantity,
        None => crate::op_meta::same_quantity(&node.op, formulas),
    }
}

/// 对同一量关系的内建算术边执行身份可比性检查。
pub(super) fn operand_identity_violations<'a>(
    node: &ComputationNode,
    nodes: &BTreeMap<&'a str, &'a ComputationNode>,
    inputs: &BTreeMap<&'a str, &'a ComputationInput>,
    objects: &BTreeMap<&'a str, &'a ComputationObject>,
    formulas: &atlas_formula::Library,
) -> Vec<GraphViolation> {
    if !checks_operand_identity(node, formulas) {
        return Vec::new();
    }
    let operands: Vec<Operand<'_>> = node
        .args
        .iter()
        .enumerate()
        .filter_map(|(index, arg)| {
            let (identity, literal) = source_identity(arg, nodes, formulas)?;
            has_declared_identity(identity).then(|| Operand {
                index,
                identity,
                condition: condition_view(identity, inputs, objects),
                literal,
            })
        })
        .collect();
    let Some(first) = operands.first() else {
        return Vec::new();
    };
    let first_index = first.index;

    let mut out = Vec::new();
    for operand in operands.iter().skip(1) {
        let index = operand.index;
        // 原始 condition 字符串可能是同一对象的两个 input 别名；规范化后再判。
        let condition_equivalent = same_condition(&first.condition, &operand.condition);
        let literal = first.literal || operand.literal;
        let mismatches: Vec<&str> = operand
            .identity
            .comparable_with(first.identity)
            .into_iter()
            .filter(|facet| *facet != "unit")
            .filter(|facet| *facet != "estimator" || !literal)
            .filter(|facet| *facet != "condition" || !condition_equivalent)
            .collect();
        let facets = facet_conflicts(&first.condition, &operand.condition);
        if mismatches.is_empty() && facets.is_empty() {
            continue;
        }

        let mut reason = String::new();
        if !mismatches.is_empty() {
            reason.push_str(&mismatches.join(" / "));
        }
        if !facets.is_empty() {
            if !reason.is_empty() {
                reason.push_str("，且");
            }
            reason.push_str(&format!("条件 facet 不一致（{}）", facets.join("；")));
        }
        let unlock_facets = if mismatches.is_empty() {
            "条件 facet".to_string()
        } else {
            mismatches.join("、")
        };
        out.push(violation_unlocked(
            RULE_IDENTITY_COMPARABILITY,
            format!(
                "节点 `{}`（`{}`）的第 {index} 个操作数与第 {first_index} 个操作数的身份不一致：\
                 {reason}；同一量关系下的边不能静默合并",
                node.id, node.op
            ),
            vec![
                format!(
                    "把两边的 {unlock_facets} 改成同一口径，或给差异方加显式条件化 / 归一化节点"
                ),
                "如果它们本就不是同一量关系，先把差异显式建模为条件化 / 关系节点，\
                 不要在同一量边上直接合并"
                    .to_string(),
            ],
        ));
    }
    out
}

#[cfg(test)]
mod tests;
