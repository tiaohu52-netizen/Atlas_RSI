//! atlas-structure —— **IR 模型描述 + 结构模式 → 对象与角色标注**（设计 §4 `pattern` 组件）。
//!
//! 它存在的唯一理由是把「模型里有什么对象」从**名字**手里拿回来，交还给**数据流结构**：
//!
//! * 现状（违例位置逐条列在设计 §2.5，这里**不重抄那些名字**——本 crate 的源码里
//!   不该出现任何架构词表）：Python 侧用模块名/类名/层号正则/家族键表认对象，
//!   角色词表实际只有六七个，其余归 `other`。后果按 ATLAS.md 判据 1 是直接失败：
//!   换个命名的同类模型、任何非该家族的模型都进不来。
//! * 这里：节点只说这条流**做什么**（缩并、逐元素、沿轴归一…），角色来自**开放的结构模式**，
//!   模式是数据（`patterns/*.json`），用户可以带新模式进来而完全不改 Rust；
//!   边也可以是数据：`via` 让一条边说「允许经由哪些原语的中间节点」，于是前端插入的布局
//!   与缩放节点不用重抄一遍判断（见 [`pattern::PatternEdge`]）；
//!   层身份来自**结构重复**（成对同构子图），不来自任何命名约定；
//!   匹配不上就给 `unannotated`（照样可寻址），只差一条边时写明缺的是哪条边、
//!   沿途被什么原语挡住（见 [`r#match::edge_near_miss`]）。
//!
//! 另外，方程文字由 IR **渲染**得到（[`equation::render_equation`]），
//! 取代 §2.6 批评的「按角色返回字符串模板」。
//!
//! 依赖纪律：serde / serde_json / schemars / thiserror。**不依赖 atlas-formula**——
//! 公式语言是 IR 的表达式子语言，反向依赖会让识别路径受编译器算子表约束；
//! 也不依赖任何模型运行时：本 crate 是纯函数，不执行模型、不读权重。
//!
//! 状态：`defined` + `registered`（已进 `atlas` 单一入口的组件目录）。
//! **没有任何真实模型的证据**：所有测试数据都是手搭的合成图。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod error;
pub mod graph;
pub mod canonical;
pub mod r#match;
pub mod pattern;
pub mod repeat;
pub mod equation;
pub mod schema;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// IR 模型描述（一张计算图）的 schema 标识。
pub const SCHEMA_MODEL_GRAPH: &str = "atlas.model_graph/1";
/// 结构模式集（数据文件 / 请求端口）的 schema 标识。
pub const SCHEMA_PATTERN_SET: &str = "atlas.pattern_set/1";
/// 对象与角色标注文档的 schema 标识。
pub const SCHEMA_ROLE_ANNOTATION: &str = "atlas.role_annotation/1";
/// 由 IR 渲染出的方程文档的 schema 标识。
pub const SCHEMA_EQUATION: &str = "atlas.equation/1";
/// 图规范化请求 schema 标识。
pub const SCHEMA_CANONICAL_REQUEST: &str = "atlas.canonical_request/1";
/// 图规范化结果 schema 标识。
pub const SCHEMA_CANONICAL_RESULT: &str = "atlas.canonical_result/1";

/// 一条结构信息缺失。
///
/// **为什么前端缺失和匹配时缺失共用一个类型**：两者回答的是同一个问题——
/// 「要说清这个对象，还差什么」。设计 §2.5 第三条要求「识别不了时记 `missing`
/// （并给出缺什么结构信息）」，而 §PY-6 禁止把它折叠成数值；共用一个类型让
/// 生产者的 `missing` 能原样透传到标注文档里，不在中途被翻译掉。
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct MissingStructure {
    /// 缺的是哪个对象/哪一步的输入。
    pub what: String,
    /// 判据本来要求什么。
    pub expected: String,
    /// 实际看到了什么（或为什么导不出）。
    pub found: String,
    /// 延迟态三要素之一：缺的是**哪一种能力**。不参与判定，只说清缺口
    /// （ATLAS.md §1.4：`needs_backend` 必须点名缺什么）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub needs: Option<String>,
    /// 延迟态三要素之二：补上 `needs` 之后，这条链**能走到哪一步**。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unlocks: Option<String>,
    /// 延迟态三要素之三：**已经算出**并仍然保留的事实，不因延迟而丢弃。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retained: Option<String>,
}

pub use error::StructureError;
pub use graph::{AxisDecl, AxisLen, DeclaredTensor, GraphNode, ModelGraph, NodeKind, KNOWN_PRIMITIVES};
pub use pattern::{AttrPredicate, Pattern, PatternEdge, PatternNode, PatternSet, Predicate, shipped_ids, shipped_patterns};
pub use repeat::{RepeatBlock, RepeatGroup, RepeatOptions, find_repeated_blocks};
pub use r#match::{
    annotate, compute, edge_near_miss, MatchKind, MatchOptions, PatternOutcome, PatternRequest,
    RoleAnnotation, RoleAnnotationDocument, ROLE_REPEATED_BLOCK, ROLE_UNANNOTATED,
};
pub use equation::{Equation, EquationDocument, render_equation, render_equations};
pub use canonical::{canonicalize, compare, CanonicalError, CanonicalResult, CompareResult, CompareStatus, GraphPairRequest};

#[cfg(test)]
mod tests;
