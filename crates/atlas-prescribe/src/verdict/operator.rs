//! 算子定义：内建算子 + 外部注册条目的运行时表示。
//!
//! 角色用 M1 的代数名（`attention-like` 等），由 [`field_role`] 映射到
//! `atlas.field.probe/1` 的短名；未知角色原样保留。外部项必须由
//! `atlas.operator_registry/1` 携带证据进入；内建项只声明算子身份与结构
//! 类型，**不携带任何实验测量结论**（容量秩来自测量自身，见
//! `measured_rank` 的说明）。注册表只负责「这个算子能改哪里」，
//! 不验证「它能不能学会」。
//!
//! 外部条目不得覆盖内建 id；合并与校验在 [`super::registry`]。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// 算子类型：决定 reach 的哪一层是主口径。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OperatorKind {
    /// 切空间低秩更新（LoRA、向量、软混合）。
    Tangent,
    /// 支撑改变（n-gram 表、硬 mask、三值编辑）。
    Support,
    /// 函数类扩张（adapter、第二模型、路由）。
    FunctionClass,
}

impl OperatorKind {
    /// 该类型的 coverage 主口径；函数类与切空间都只能先报结构层。
    pub fn coverage_basis(self) -> &'static str {
        match self {
            OperatorKind::Tangent | OperatorKind::FunctionClass => "structural_only",
            OperatorKind::Support => "support_only",
        }
    }
}

/// 算子来源；判定证据里要能区分内建与外部注册。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OperatorOrigin {
    /// 编译期内建。
    Builtin,
    /// 来自 `atlas.operator_registry/1`。
    External,
}

/// 一个算子的运行时注册项。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OperatorSpec {
    /// 稳定 id，写进 `atlas.verdict/1`。
    pub id: String,
    /// 算子类型。
    pub kind: OperatorKind,
    /// 结构上能改的代数角色。
    pub target_roles: Vec<String>,
    /// 测量侧给这个算子起的短名（如 `lora`）；用于把
    /// `atlas.fitness_test/1` 的臂名解析回算子，不用在代码里维护
    /// 「臂名 → 算子」的封闭表。可以有多条，按声明顺序匹配。
    pub aliases: Vec<String>,
    /// 容量口径的秩。
    ///
    /// - 切空间算子：`Some(r)` 表示该实例固定为秩 `r`；`None` 表示秩由
    ///   **测量自身**决定（投影场的同秩随机 null 声明了实测秩），
    ///   不把某次实验的秩写进 Atlas 常量。
    /// - 函数类算子：`None` 表示没有低秩容量口径。
    /// - 支撑算子：不使用该字段。
    ///
    /// 秩只用于「同秩可比」检查：测量秩与算子秩不一致时容量报缺测，
    /// 不用另一个秩的读数顶替。
    pub measured_rank: Option<usize>,
    /// 内建还是外部注册。
    pub origin: OperatorOrigin,
    /// 注册时声明的证据；内建项为空。
    pub evidence: Vec<String>,
}

/// 内建算子；顺序固定，便于批量输出稳定排序。
///
/// 这里只声明算子身份（id / 类型 / 角色 / 别名）与结构性秩，
/// 不写任何模型、语料或实验的测量值。
pub(crate) fn builtin_operators() -> Vec<OperatorSpec> {
    // 算子身份住在数据里：新增内建算子 = 改 `data/operators.json`，不改 Rust。
    // 只接受可序列化为 `OperatorSpec` 的记录；坏数据在启动时立刻失败。
    serde_json::from_str(include_str!("../../data/operators.json"))
        .expect("crates/atlas-prescribe/data/operators.json 必须是合法的 OperatorSpec 列表")
}

/// 代数角色 → `atlas.field.probe/1` 的短角色名。
///
/// 只做**别名规范化**：已知的 M1 代数名映射到投影场短名；**未知角色原样返回**。
/// 未知角色在投影场里就是自己的桶，是否测得能量由真实测量决定——
/// 不能因为词表里没有就把角色丢掉，也不能把它硬塞进某个固定桶。
pub fn field_role(role: &str) -> &str {
    match role {
        "attention-like" => "attn",
        "mlp-like" => "mlp",
        "ssm-like" => "ssm",
        "embed-like" => "embed",
        "lm_head" => "head",
        other => other,
    }
}

#[cfg(test)]
mod tests;
