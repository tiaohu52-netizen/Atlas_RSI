//! 方程即 IR：展示文字由模型描述**渲染**得到（设计 §2.6）。
//!
//! **为什么不再有字符串模板**：以前 `declaration.py::_equations_for` 按角色返回字符串，
//! 并且把 `nn.LayerNorm` 与 RMSNorm 都写成同一句 `h ← rmsnorm(h) ⊙ γ`——
//! 对 LayerNorm 那是**错误陈述**（它还有减均值与 β）。文字由角色推出，就不能被模型纠正。
//!
//! 这里反过来：[`render_equation`] 只是**渲染层**，它输出的每个符号都来自
//! [`crate::graph::ModelGraph`] 自己声明的事实——原语类别、按位置的输入、属性表、形状、单位。
//! IR 才是定义；两个归一化方式的图属性不同，渲染出的句子必然不同（有测试钉住）。
//! 图上没有的信息渲染成 `undeclared`，不补字符串、不套模板。

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::StructureError;
use crate::graph::{ModelGraph, NodeKind};
use crate::r#match::RoleAnnotation;
use crate::r#match::RoleAnnotationDocument;

/// 一个对象的渲染方程（人读文本 + 它来自哪个对象）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Equation {
    /// 对象地址（与标注里的 `object_id` 一致）。
    pub object_id: String,
    /// 标注给的角色名（原样回指，不由本模块推断）。
    pub role: String,
    /// 从 IR 渲染出的方程文本。
    pub text: String,
}

/// 渲染文档（`atlas.equation/1`）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct EquationDocument {
    /// 固定为 [`crate::SCHEMA_EQUATION`]。
    pub schema: String,
    /// 模型摘要（来自输入图，不重算）。
    pub model_digest: String,
    /// 每个对象一条（按 `object_id` 升序）。
    pub equations: Vec<Equation>,
}

/// 把一个标注对象渲染成方程文本。
///
/// **这只是 IR 的渲染，不是第二份定义**：函数名取节点自己声明的 `attrs.op`
/// （没有就取原语类别名），操作数按 `inputs` 的位置序，属性、形状、单位逐条照抄；
/// 图上没有的东西一律写成 `undeclared`。因此本模块不需要、也没有「角色 → 模板」表。
pub fn render_equation(graph: &ModelGraph, annotation: &RoleAnnotation) -> String {
    let members: BTreeSet<usize> = annotation
        .members
        .iter()
        .filter_map(|id| graph.index_of(id))
        .collect();
    let order = match graph.topological_order() {
        Ok(order) => order,
        Err(_) => (0..graph.nodes.len()).collect(),
    };
    let mut lines: Vec<String> = Vec::new();
    lines.push(format!(
        "{} [{}] {}",
        annotation.object_id,
        annotation.role,
        render_head(graph, annotation, &members, &order)
    ));
    for index in order.iter().filter(|index| members.contains(index)) {
        lines.push(format!("  {}", render_facts(graph, *index)));
    }
    for entry in &annotation.missing {
        lines.push(format!(
            "  missing {}: 需要 {}；实际 {}",
            entry.what, entry.expected, entry.found
        ));
    }
    lines.join("\n")
}

/// 渲染整个标注文档。
pub fn render_equations(
    graph: &ModelGraph,
    document: &RoleAnnotationDocument,
) -> Result<EquationDocument, StructureError> {
    graph.validate()?;
    let mut equations: Vec<Equation> = document
        .annotations
        .iter()
        .map(|annotation| Equation {
            object_id: annotation.object_id.clone(),
            role: annotation.role.clone(),
            text: render_equation(graph, annotation),
        })
        .collect();
    equations.sort_by(|left, right| left.object_id.cmp(&right.object_id));
    Ok(EquationDocument {
        schema: crate::SCHEMA_EQUATION.to_string(),
        model_digest: document.model_digest.clone(),
        equations,
    })
}

/// 首行：`object_id ← 表达式`。表达式只展开属于本对象成员的节点，
/// 成员之外的输入写成它的地址（符号），不猜它是什么。
fn render_head(
    graph: &ModelGraph,
    annotation: &RoleAnnotation,
    members: &BTreeSet<usize>,
    order: &[usize],
) -> String {
    let Some(root) = graph
        .index_of(&annotation.object_id)
        .filter(|index| members.contains(index))
        .or_else(|| order.iter().copied().filter(|index| members.contains(index)).last())
    else {
        return format!("{} = undeclared（成员不在图中）", annotation.object_id);
    };
    let mut memo: BTreeMap<usize, String> = BTreeMap::new();
    format!(
        "{} = {}",
        annotation.object_id,
        expression(graph, root, members, &mut memo)
    )
}

fn expression(
    graph: &ModelGraph,
    index: usize,
    members: &BTreeSet<usize>,
    memo: &mut BTreeMap<usize, String>,
) -> String {
    if let Some(previous) = memo.get(&index) {
        return previous.clone();
    }
    let node = graph.node(index);
    memo.insert(index, node.id.clone());
    let operands: Vec<String> = node
        .inputs
        .iter()
        .map(|id| match graph.index_of(id) {
            Some(source) if members.contains(&source) && source != index => {
                expression(graph, source, members, memo)
            }
            _ => id.clone(),
        })
        .collect();
    let text = format!("{}({})", operator(node), operands.join(", "));
    memo.insert(index, text.clone());
    text
}

/// 函数名：节点声明的 `attrs.op` 优先（那是这条流自己说它在做哪个运算），
/// 否则退回原语类别名。**不按名字判断角色**——这只影响渲染出来的字。
fn operator(node: &crate::graph::GraphNode) -> String {
    if let Some(Value::String(op)) = node.attrs.get("op") {
        if !op.trim().is_empty() {
            return op.clone();
        }
    }
    match &node.kind {
        NodeKind::Unnamed(name) => name.clone(),
        other => other.as_str().to_string(),
    }
}

/// 单节点的事实行：原语、输入、形状、单位、属性表全部照抄。
fn render_facts(graph: &ModelGraph, index: usize) -> String {
    let node = graph.node(index);
    let shape = if node.shape.is_empty() {
        "shape=undeclared".to_string()
    } else {
        format!(
            "shape=[{}]",
            node.shape
                .iter()
                .map(|axis| match (axis.axis(), axis.length()) {
                    (Some(name), Some(length)) => format!("{name}={length}"),
                    (Some(name), None) => format!("{name}=undeclared"),
                    (None, Some(length)) => length.to_string(),
                    (None, None) => "undeclared".to_string(),
                })
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    let unit = match node.unit.as_deref() {
        Some(text) if !text.is_empty() => format!("unit={text}"),
        _ => "unit=undeclared".to_string(),
    };
    let attrs = if node.attrs.is_empty() {
        "attrs=none".to_string()
    } else {
        format!(
            "attrs{{{}}}",
            node.attrs
                .iter()
                .map(|(key, value)| format!("{key}={value}"))
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    format!(
        "{}: {} ← [{}] | {shape} | {unit} | {attrs}",
        node.id,
        node.kind.as_str(),
        node.inputs.join(", ")
    )
}
