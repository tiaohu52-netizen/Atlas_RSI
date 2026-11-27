//! 跨四项能力共用的内容身份与数值原语。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// 外部输入的内容身份：`kind` 是自报的摘要种类，`value` 是摘要本身。
///
/// 两者都来自声明方。Atlas 从不伪造摘要，也从不因为缺少摘要就假设内容不变；
/// 读不到内容时把 `value` 声明成 [`ContentRef::UNKNOWN`]。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ContentRef {
    /// 内容身份的种类（`weights_sha256` / `state_dict_sha256` / 任意自报名）。
    pub kind: String,
    /// 内容身份的值；未知时写 [`ContentRef::UNKNOWN`]，不得留空冒充已知。
    pub value: String,
}

impl ContentRef {
    /// 「内容未知」的声明值。它不是空字符串，也不是任意摘要的占位符。
    pub const UNKNOWN: &'static str = "unknown";

    /// 声明方是否承认自己不知道内容。
    ///
    /// 空的 `kind` 或 `value` 同样算未知：缺少元数据不能看起来像「与上次相同」。
    pub fn is_unknown(&self) -> bool {
        let value = self.value.trim();
        value.is_empty() || Self::UNKNOWN.eq_ignore_ascii_case(value)
    }

    /// 两个内容身份能否判定为同一内容。
    ///
    /// 任一未知即返回 `false`：未知不等于相同，也不参与「没变」的证明。
    /// 种类不同同样返回 `false`，因为不同种类的摘要不能跨种类比字节。
    pub fn same_content(&self, other: &Self) -> bool {
        if self.is_unknown() || other.is_unknown() {
            return false;
        }
        self.kind.trim() == other.kind.trim() && self.value.trim() == other.value.trim()
    }
}

/// 两个自报的单位标签是否可比。
///
/// 判定委托给 `atlas-formula` 的单位代数（[`atlas_formula::equivalent_units`]），
/// 本 crate 因此不维护第二套单位规则：`count*seconds` 与 `seconds*count` 可比，
/// `ratio` 与 `nll` 不可比；无量纲族（`ratio` / `share`）按维度等价，
/// 语义标签仍各自保留身份。空标签不是「无量纲」，而是没声明单位。
///
/// [`atlas_formula::equivalent_units`]: atlas_formula::equivalent_units
pub fn units_comparable(left: &str, right: &str) -> bool {
    if left.trim().is_empty() || right.trim().is_empty() {
        return false;
    }
    atlas_formula::equivalent_units(
        &atlas_core::Unit::from_name(left),
        &atlas_core::Unit::from_name(right),
    )
}

/// 统计量身份：一条读数「是什么」。
///
/// 只有 `id` 与 `quantity` 必填；其余维度是**调用方声明了才比对**——没声明表示
/// 不限制，不表示匹配成功。声明出来的维度必须一致，否则这条证据不是所要求的那条读数。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct StatisticIdentity {
    /// 统计量 id；谓词的 `has` / `status_is` / `compare` 按它匹配（不是 requirement id）。
    pub id: String,
    /// 量名（`model.perplexity` / `intervene.nll` / 任意自报名）。
    pub quantity: String,
    /// 单位标签；声明了就必须按单位代数一致。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    /// 估计器 / 口径名，必须能指向可复跑的实现。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimator: Option<String>,
    /// 作用域（窗口、切片、上下文长度等，由声明方命名）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
    /// 通路（模型内部通路；与通路无关时省略）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pathway: Option<String>,
    /// 条件（基线 / 干预臂 / 训练阶段等）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub condition: Option<String>,
    /// 模型内容身份；声明了就必须由证据给出同一内容。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<ContentRef>,
}

/// 调用方声明的一个数：值 + 单位 + 出处。
///
/// 界、margin、精度要求都用它。Atlas 不推断数值界，所以每个数都要带上是谁声明的
/// （`declared_by`）和从哪儿来的（`reference`），否则它只是一个裸数字。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NumberRef {
    /// 声明的数值。
    pub value: f64,
    /// 单位标签；无量纲时省略。两侧单位可比才允许比较。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    /// 这个数从哪份产物 / 哪个引用读来。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<String>,
    /// 谁声明的（人 / 脚本 / 上游组件）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub declared_by: Option<String>,
}
