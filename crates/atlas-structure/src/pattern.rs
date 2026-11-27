//! 结构模式：写在数据里的开放模式（设计 §4 `pattern` 组件：「模式本身写在 IR 中」）。
//!
//! **为什么模式不是 Rust 代码**：如果新增一个角色要改 Rust、重新编译、重新注册，
//! 那么角色词表就是封闭的——这正是 §2.5 判定的病根（`other` 桶之外没有语言）。
//! 这里模式是 `patterns/*.json`：任何人可以带自己的模式文件来，识别路径不需要认识它。
//!
//! **为什么「经由布局节点」写在边里（`via`），不另写一份模式**：真实前端（torch.fx、ONNX）
//! 导出的同一套计算会插进转置、缩放这类节点，把结构判断里的相邻两步拆开。早先的做法是
//! 再手写一份把这些节点显式列出来的模式——同一判断写了两遍，换个布局还得再写第三遍，
//! 那证明的是「布局要人肉枚举」而不是「判断只有一条」。现在布局是边上的数据：
//! `via` 说的是「这段路径允许经过哪些原语」，判断仍然只有一份、只在一个文件里。
//!
//! **为什么谓词只取通用数据流属性**：`AttrPredicate::key` 面向 `op` / `axis` / `dim`
//! 这类「这条流在做什么」的属性。若模式对 `attrs.target`、`origin` 这类**溯源名字**取真值，
//! 就等于把「按名字识别对象」请回识别路径（ATLAS.md §1.4 禁止隐形硬编码）。
//! 语言上拦不住用户这么写（拦了就是封闭），但**随本 crate 分发的三个模式一个都不这样用**，
//! 并且 `atlas-structure` 的源码与 `patterns/` 里没有任何架构词汇（有 grep 闸）。

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::StructureError;
use crate::r#match::MatchOptions;
use crate::repeat::RepeatOptions;

/// 一条属性谓词对某个节点的判定结果。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Predicate {
    /// 满足。
    Satisfied,
    /// 图里没有这条信息（缺属性键）——这是 `missing`，不是「不匹配」。
    Absent(String),
    /// 有这条信息且与之冲突——这是普通的结构不符。
    Violated(String),
}

/// 模式对节点属性的一条取真条件。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct AttrPredicate {
    /// 属性键（通用数据流属性名）。
    pub key: String,
    /// 必须等于该值。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub equals: Option<Value>,
    /// 必须属于该集合。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub one_of: Vec<Value>,
    /// 键必须存在（`Some(true)`）/ 必须不存在（`Some(false)`）/ 不关心（`None`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub present: Option<bool>,
}

impl AttrPredicate {
    /// 对节点属性表求值。
    pub fn evaluate(&self, attrs: &BTreeMap<String, Value>) -> Predicate {
        let found = attrs.get(&self.key);
        if let Some(want) = self.present {
            if found.is_some() != want {
                return Predicate::Violated(format!(
                    "{} 存在性 = {}，模式要求 {}",
                    self.key,
                    found.is_some(),
                    want
                ));
            }
        }
        if self.equals.is_none() && self.one_of.is_empty() {
            return Predicate::Satisfied;
        }
        let Some(value) = found else {
            return Predicate::Absent(format!("属性 `{}` 未声明", self.key));
        };
        if let Some(want) = &self.equals {
            if value != want {
                return Predicate::Violated(format!("{} = {value}，模式要求 {want}", self.key));
            }
        }
        if !self.one_of.is_empty() && !self.one_of.iter().any(|want| want == value) {
            return Predicate::Violated(format!(
                "{} = {value}，模式允许 {}",
                self.key,
                self.one_of
                    .iter()
                    .map(Value::to_string)
                    .collect::<Vec<_>>()
                    .join("|")
            ));
        }
        Predicate::Satisfied
    }

    /// 是否至少有一个条件（恒真谓词是装饰，注册时就拒绝）。
    pub fn is_decisive(&self) -> bool {
        self.equals.is_some() || !self.one_of.is_empty() || self.present.is_some()
    }
}

/// 模式里的一个节点变量（不是图里的节点：变量绑定到哪个节点由匹配决定）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PatternNode {
    /// 变量名，供 `edges` 与 `attrs` 谓词引用。
    pub var: String,
    /// 允许的原语名（**任一**满足即可）。词表开放：这里可以写本 crate 不认识的名字，
    /// 只要图里真有同名原语的节点就能匹配——新原语不需要改 Rust。
    pub kinds: Vec<String>,
    /// 属性谓词（全部必须满足）。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attrs: Vec<AttrPredicate>,
    /// 可选节点：绑不上不算缺失，也不计入覆盖比例。
    #[serde(default)]
    pub optional: bool,
    /// 要求该节点声明了完整的形状事实（每条轴都有长度）。
    /// 图里没声明就是 `missing`，而不是「这个子图不是这个角色」。
    #[serde(default)]
    pub needs_shape: bool,
    /// 要求该节点声明了单位。同上，缺失记 `missing`。
    #[serde(default)]
    pub needs_unit: bool,
}

impl PatternNode {
    /// 该节点要求的结构信息（供 `MissingStructure` 文本用）。
    pub fn expectation(&self) -> String {
        let mut parts = vec![format!("原语 ∈ [{}]", self.kinds.join("|"))];
        for predicate in &self.attrs {
            parts.push(format!("属性 {}", predicate.key));
        }
        if self.needs_shape {
            parts.push("每条轴都有声明的长度".to_string());
        }
        if self.needs_unit {
            parts.push("声明了单位".to_string());
        }
        parts.join("，")
    }
}

/// 模式里的一条边：`from` 的输出是 `to` 的输入。
///
/// **两种边，语义不同但判据同源**：
/// * `via` 为空（缺省）⇒ **直接边**：`to` 的 `inputs` 里就有 `from`，与历史行为逐字一致，
///   所以已有的夹具与模式含义不变；
/// * `via` 非空 ⇒ **路径传递边**：`from` 到 `to` 存在一条有向路径，其**中间节点**的原语
///   全部落在 `via` 名单里（名单为空集时等价于直接边）。直接路径也算命中——
///   中间节点集合为空时「全部属于名单」是恒真的。
///
/// 名字用 `via`（不是 `through`）：它读起来就是「经由哪些原语」，写进模式数据里自解释。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PatternEdge {
    /// 源变量。
    pub from: String,
    /// 目标变量。
    pub to: String,
    /// 若给出，源必须占目标 `inputs` 的第几位（位置是结构的一部分）。
    /// 路径传递边里它约束的是**紧邻目标的那一步**：布局节点可以插在中间，
    /// 但目标第 `i` 个输入必须真是这条路径的最后一跳。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_index: Option<usize>,
    /// 允许的中转原语名单（**只约束中间节点**，端点由 `from` / `to` 的 `kinds` 决定）。
    ///
    /// 为什么这是数据而不是 Rust 的「布局节点白名单」：同一个结构判断在真实计算图里
    /// 会被前端插入的转置、逐元素缩放打断。名单写在模式里，加一种布局就改一份 JSON；
    /// Rust 里没有任何「哪种图该跳过一个 transpose」的表（ATLAS.md §1.4）。
    ///
    /// 名单同时是**上限**：不在名单里的原语（比如第二个 softmax 或缩并）会挡住路径——
    /// 那不是「这条流少了个节点」，而是这条流已经是另一种结构。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub via: Vec<String>,
}

impl PatternEdge {
    /// 这条边要求的结构（供 `missing` 文本：差一条边时要把「本来要什么」说全）。
    pub fn expectation(&self) -> String {
        let mut text = if self.via.is_empty() {
            format!("{} 的输出直接进入 {}", self.from, self.to)
        } else {
            format!(
                "{} 沿数据流能走到 {}，中间节点的原语只允许 ∈ [{}]",
                self.from,
                self.to,
                self.via.join("|")
            )
        };
        if let Some(position) = self.input_index {
            text.push_str(&format!("，且落在 {} 的第 {position} 个输入位", self.to));
        }
        text
    }
}

/// 一条开放的结构模式。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Pattern {
    /// 模式 id（标注结果里回指它，判据可追溯到数据文件）。
    pub id: String,
    /// 命中后给出的角色名。**角色名也是数据**：本 crate 没有角色枚举。
    pub role: String,
    /// 节点变量。
    pub nodes: Vec<PatternNode>,
    /// 边。
    pub edges: Vec<PatternEdge>,
    /// 人读的说明（不参与判定）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
    /// 标注对象的锚点变量；不给则取模式内部没有出边的变量（按变量名升序确定）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
}

impl Pattern {
    /// 自检：变量唯一、边与谓词引用的变量存在、谓词非恒真。
    pub fn validate(&self) -> Result<(), StructureError> {
        if self.nodes.is_empty() {
            return Err(StructureError::PatternEmpty(self.id.clone()));
        }
        let mut vars = std::collections::BTreeSet::new();
        for node in &self.nodes {
            if !vars.insert(node.var.as_str()) {
                return Err(StructureError::DuplicatePatternVar(
                    self.id.clone(),
                    node.var.clone(),
                ));
            }
            if node.kinds.is_empty() {
                return Err(StructureError::PatternKindEmpty(
                    self.id.clone(),
                    node.var.clone(),
                ));
            }
            for predicate in &node.attrs {
                if !predicate.is_decisive() {
                    return Err(StructureError::PatternPredicateEmpty(
                        self.id.clone(),
                        predicate.key.clone(),
                    ));
                }
            }
        }
        for edge in &self.edges {
            for var in [edge.from.as_str(), edge.to.as_str()] {
                if !vars.contains(var) {
                    return Err(StructureError::PatternUnknownVar {
                        id: self.id.clone(),
                        var: var.to_string(),
                    });
                }
            }
            // `via` 里的空串等于「允许一种不存在的原语」：那是写错了的中转名单，
            // 会让一条本来该挡住路径的边莫名放行，注册时就拒掉。
            for kind in &edge.via {
                if kind.trim().is_empty() {
                    return Err(StructureError::PatternViaEmpty(
                        self.id.clone(),
                        format!("{} → {}", edge.from, edge.to),
                    ));
                }
            }
        }
        if let Some(output) = &self.output {
            if !vars.contains(output.as_str()) {
                return Err(StructureError::PatternUnknownVar {
                    id: self.id.clone(),
                    var: output.clone(),
                });
            }
        }
        Ok(())
    }

    /// 必需变量（`optional` 为 `false`）的名字，升序。
    pub fn required_vars(&self) -> Vec<String> {
        let mut vars: Vec<String> = self
            .nodes
            .iter()
            .filter(|node| !node.optional)
            .map(|node| node.var.clone())
            .collect();
        vars.sort();
        vars
    }

    /// 按名字取节点。
    pub fn node(&self, var: &str) -> Option<&PatternNode> {
        self.nodes.iter().find(|node| node.var == var)
    }

    /// 标注锚点变量：`output` 声明优先，否则取没有出边的变量（升序取第一个）。
    pub fn anchor_var(&self) -> String {
        if let Some(output) = &self.output {
            return output.clone();
        }
        let mut sinks: Vec<String> = self
            .nodes
            .iter()
            .filter(|node| !self.edges.iter().any(|edge| edge.from == node.var))
            .map(|node| node.var.clone())
            .collect();
        sinks.sort();
        sinks
            .first()
            .cloned()
            .or_else(|| self.nodes.first().map(|node| node.var.clone()))
            .unwrap_or_default()
    }
}

/// 随请求进来的模式集合（也是一个可分发的数据文件形态）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PatternSet {
    /// 固定为 [`crate::SCHEMA_PATTERN_SET`]。
    pub schema: String,
    /// 调用方自带的模式：允许任意新增，本 crate 不需要认识它们。
    #[serde(default)]
    pub patterns: Vec<Pattern>,
    /// 按 id 引用随二进制分发的模式。未知 id 是错误，不静默忽略。
    #[serde(default)]
    pub shipped: Vec<String>,
    /// 匹配代价参数。
    #[serde(default)]
    pub options: MatchOptions,
    /// 重复结构参数。
    #[serde(default)]
    pub repeats: RepeatOptions,
}

impl PatternSet {
    /// 展开成本次真正使用的模式表：自带模式在前，按 id 取的分发模式在后，按 id 升序稳定。
    pub fn resolve(&self) -> Result<Vec<Pattern>, StructureError> {
        let mut out = self.patterns.clone();
        let available = shipped_patterns()?;
        let mut wanted: Vec<String> = self.shipped.clone();
        wanted.sort();
        for id in wanted {
            let found = available
                .iter()
                .find(|pattern| pattern.id == id)
                .cloned()
                .ok_or_else(|| {
                    StructureError::UnknownShippedPattern(
                        id.clone(),
                        available
                            .iter()
                            .map(|pattern| pattern.id.as_str())
                            .collect::<Vec<_>>()
                            .join("|"),
                    )
                })?;
            out.push(found);
        }
        let mut ids = std::collections::BTreeSet::new();
        for pattern in &out {
            pattern.validate()?;
            if !ids.insert(pattern.id.clone()) {
                return Err(StructureError::DuplicatePattern(pattern.id.clone()));
            }
        }
        Ok(out)
    }
}

/// 随二进制分发的模式数据文件（workspace 根 `patterns/*.json`）。
///
/// 这里用 `include_str!` 直接嵌同一份文件，**不在 Rust 里另写一遍**：
/// 手写第二份定义迟早和文件漂（设计 §2.2 批评的「第二张算子表」的同一种病）。
///
/// 只有三份：`attention_like` 用边上的 `via` 自己说清「允许中间有布局与缩放节点」，
/// 因此不再需要把布局节点显式重列一遍的第二份注意力模式——一个判断只有一个文件。
const SHIPPED_RAW: [(&str, &str); 3] = [
    ("attention_like", include_str!("../../../patterns/attention_like.json")),
    ("feed_forward_like", include_str!("../../../patterns/feed_forward_like.json")),
    ("norm_like", include_str!("../../../patterns/norm_like.json")),
];

/// 已分发模式的 id（供错误信息与 CLI 展示）。
pub fn shipped_ids() -> Vec<&'static str> {
    SHIPPED_RAW.iter().map(|(id, _)| *id).collect()
}

/// 分发模式的**原始 JSON 文本**。
///
/// 导出它只为了钉住一件事：`patterns/*.json` 与嵌进二进制的那份必须逐字节一致。
/// 不一致就意味着存在第二份定义（设计 §2.2 批评的正是第二张表），由测试把它抓出来。
pub fn shipped_raw(id: &str) -> Option<&'static str> {
    SHIPPED_RAW
        .iter()
        .find(|(known, _)| *known == id)
        .map(|(_, raw)| *raw)
}

/// 解析全部分发模式。解析失败是打包错误，由单元测试钉住，不在运行时兜底。
pub fn shipped_patterns() -> Result<Vec<Pattern>, StructureError> {
    let mut out = Vec::with_capacity(SHIPPED_RAW.len());
    for (id, raw) in SHIPPED_RAW {
        let set: PatternSet = serde_json::from_str(raw)
            .map_err(|error| StructureError::PatternData(format!("{id}: {error}")))?;
        if set.schema != crate::SCHEMA_PATTERN_SET {
            return Err(StructureError::SchemaMismatch {
                expected: crate::SCHEMA_PATTERN_SET.to_string(),
                found: set.schema,
            });
        }
        for pattern in set.patterns {
            if pattern.id != *id {
                return Err(StructureError::PatternData(format!(
                    "分发文件 {id} 里的模式 id 是 {}",
                    pattern.id
                )));
            }
            out.push(pattern);
        }
    }
    Ok(out)
}
