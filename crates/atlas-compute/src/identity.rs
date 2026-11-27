//! 值身份、级别、参照、不确定性与 L0 对象。
//!
//! 这些类型把 DESIGN_20261023 §2 的语义落到 wire 上：
//!
//! - **值身份**：`model × pathway × quantity × condition × variable × estimator × scope × unit`；
//!   端口携带它，终端输出补齐 `quantity`。
//! - **级别**：L1（触及模型 / 语料 / 硬件的原始测量）、L2（纯算术派生）、L3（跨格点 / 模型的
//!   复合与裁定）。级别由算术来源决定，不因值重要而升级。
//! - **参照**：输出可声明裁定所需的参照。
//! - **不确定性**：标准差 / 区间 / 分位 / 外部估计；单位必须与值一致。
//! - **对象**：M（模型）/ D（语料）/ A（变量）/ T（任务）/ C（条件）是 L0 坐标，
//!   不是值；对象 facet 是开放词表，未知记 `unknown`。
//!
//! 跨字段校验在这里做，因为它只依赖这些类型；图级规则在 [`crate::graph`]，
//! 契约结构在 [`crate::validate`]。三处都不访问模型。

use atlas_core::open_enum;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

pub use atlas_core::identity::{NullBandEntry, Reference, Uncertainty};

pub(crate) fn default_visibility() -> Visibility {
    Visibility::Unknown
}

open_enum! {
    /// 值的算术级别。
    ///
    /// `unknown` 不是「低一级」，而是「来源未声明」；迁移 /1 时用它，
    /// 不拿 L1 或 L2 冒充。
    pub enum Level {
        /// 原始测量：算子触及真实对象。
        L1 => "l1",
        /// 派生量：不访问模型，输入全部是已存在的值。
        L2 => "l2",
        /// 复合与裁定。
        L3 => "l3",
        /// 来源未声明。
        Unknown => "unknown",
    }
}

open_enum! {
    /// 操作数之间的身份关系（图级规则 `graph.identity_comparability`）。
    ///
    /// 只有节点显式声明、或算子表标注为同量算子时才进入这条规则：
    /// 未知后端 op 的语义由后端负责，Atlas 不按名字猜。
    pub enum OperandIdentity {
        /// 所有操作数是同一测量关系下的读数：scope / condition / estimator /
        /// task / frame 与条件 facet 必须一致。
        SameQuantity => "same_quantity",
        /// 操作数按算子设计本就来自不同口径：不做身份合并检查（单位仍受图规则约束）。
        Independent => "independent",
    }
}

/// 值的身份由 `atlas-core` 拥有：端口、比较两侧与对照读数必须是同一个类型。
///
/// 这里只做转发，不再复制一份字段与比较规则。
pub use atlas_core::identity::ValueIdentity;

/// 不能下结论时的类型化记录。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Undetermined {
    /// 为什么不能下结论。
    pub reason: String,
    /// 缺了哪些输入 / 参照 / 测量。
    #[serde(default)]
    pub missing: Vec<String>,
}

// ---------------------------------------------------------------------------
// L0 对象：M / D / A / T / C
// ---------------------------------------------------------------------------

open_enum! {
    /// 对象的种类；开放词表，未知种类原样保留。
    pub enum ObjectKind {
        /// 模型 M。
        Model => "model",
        /// 语料 D。
        Corpus => "corpus",
        /// 变量 A。
        Variable => "variable",
        /// 任务 T。
        Task => "task",
        /// 条件 C。
        Condition => "condition",
    }
}

open_enum! {
    /// 对象对 Atlas 的可见度。
    pub enum Visibility {
        /// 白盒：声明、通路、参数、前向都可查。
        White => "white",
        /// 灰盒：部分可查。
        Grey => "grey",
        /// 黑盒：只能查行为。
        Black => "black",
        /// 未声明。
        Unknown => "unknown",
    }
}

/// 对象溯源。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ObjectProvenance {
    /// 来源 / 定位符。
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub source: String,
    /// 内容指纹（哈希 / 版本 / 任意稳定标识）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 一个 L0 对象。`identity` 是 facet 表：架构、tokenizer、split、预算……
///
/// facet 词表开放；缺项由消费方报 `missing`，不在这里补默认值。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ComputationObject {
    /// 对象 id；整包唯一。
    pub id: String,
    /// 对象种类。
    pub kind: ObjectKind,
    /// facet 表（开放）。
    #[serde(default)]
    pub identity: Map<String, Value>,
    /// 溯源。
    #[serde(default)]
    pub provenance: ObjectProvenance,
    /// 可见度。
    #[serde(default = "default_visibility")]
    pub visibility: Visibility,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

impl ComputationObject {
    /// facet 是否声明。
    pub fn facet(&self, name: &str) -> Option<&Value> {
        self.identity.get(name)
    }

    /// tokenizer 声明（模型 / 语料对象可比的关键）。
    pub fn tokenizer(&self) -> Option<&str> {
        self.facet("tokenizer").and_then(Value::as_str)
    }
}

#[cfg(test)]
mod tests;
