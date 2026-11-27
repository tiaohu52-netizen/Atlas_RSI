//! `atlas.computation/2` 与 `atlas.computation_result/2` 的类型。
//!
//! 这里只定义 wire 上的形状与开放词表；跨字段规则在 [`crate::validate`]，
//! 求值在 [`crate::evaluate`]。两份契约都由这些类型经 `schemars` 生成，
//! 不存在手写 schema。

use std::collections::BTreeMap;
use atlas_backend::BackendStatus;
use atlas_core::{open_enum, Scope, Unit};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::identity::{
    ComputationObject, Level, Reference, Uncertainty, Undetermined, ValueIdentity,
};

fn default_scope() -> Scope {
    Scope::NotApplicable
}

fn default_level() -> Level {
    Level::Unknown
}

open_enum! {
    /// 一整包算术处于什么状态。
    ///
    /// `partial` 是语言层新增的：一盘 DAG 里可以有的输出算出来了、有的还需要
    /// 后端。把这种情况压成 `ok` 或 `missing` 都会丢真实信息。
    pub enum ComputeStatus {
        /// 全部输出都算出了真实值。
        Ok => "ok",
        /// 一部分输出算出了真实值，另一部分缺能力 / 缺依赖 / 失败。
        Partial => "partial",
        /// 没有任何输出算出值，且原因是「模型 / 语料没提供」。
        Missing => "missing",
        /// 值算出来了，但缺参照 / 口径，只能 undetermined。
        Undetermined => "undetermined",
        /// 没有任何输出算出值，且原因是 Atlas 没有对应能力（需要外部后端）。
        NeedsBackend => "needs_backend",
        /// 至少一个输出在执行中失败。
        Error => "error",
    }
}

// ---------------------------------------------------------------------------
// 输入：模型 / 语料 / 产物 / 条件 / 变量
// ---------------------------------------------------------------------------

/// 一份计算输入。`role` 是开放词表（`model` / `corpus` / `artifact` /
/// `condition` / `variable` / 任意），Atlas 不按 role 拒绝输入。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ComputationInput {
    /// 输入 id；在整包内唯一，供节点与输出引用。
    pub id: String,
    /// 输入角色；开放词表。
    pub role: String,
    /// 引用的 L0 对象 id（objects[].id）；与 `role` 并存，便于对象层消费。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub object: Option<String>,
    /// 输入定位符（文件 / 目录 / hub 地址 / 任意）；与 `value` 至少给一个。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uri: Option<String>,
    /// 输入格式（`text_utf8` / `jsonl` / `safetensors` / 任意）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    /// 内容指纹（哈希 / 版本 / 任意稳定标识）；用于复核输入没被换掉。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fingerprint: Option<String>,
    /// 内联数值的单位；有 `value` 时必须给出。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<Unit>,
    /// 内联数值（标量或同构数组）；模型可以直接表达测量值而不必先落盘。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<Value>,
    /// 可寻址张量引用；大数组不内联，只传地址，由能读载荷的后端取值。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tensor: Option<atlas_core::tensor::TensorRef>,
    /// 输入测量不确定性；用于 derive DAG 的一阶传播。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty: Option<Uncertainty>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

impl ComputationInput {
    /// 该输入对内声明的生效单位。
    ///
    /// 只回显调用方声明的单位；引用对象 / 张量的单位化不在契约层发明——
    /// 缺单位时返回 `None`，由消费方按事实不足处理。
    pub fn effective_unit(&self) -> Option<Unit> {
        self.unit.clone()
    }
}

/// 节点声明的一个输出端口：名字 + 值身份。
///
/// 端口携带 [`ValueIdentity`]（七维：pathway / scope / unit / estimator /
/// model / corpus / condition / variable），`quantity` 可留空由终端输出命名。
/// 每条边只按单位、scope、condition、estimator 建；不等就拒绝，不做隐式换算。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NodePort {
    /// 端口名；在同一节点内唯一。开放词表（`y` / `count` / 任意）。
    pub name: String,
    /// 该端口产出的值身份。
    pub identity: ValueIdentity,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

impl NodePort {
    /// 便捷构造：只声明名字与单位；身份其余维度留空、估计器 `unknown`。
    ///
    /// 仅用于测试与迁移；正式产物应使用完整 [`ValueIdentity`]。
    pub fn new(name: impl Into<String>, unit: Unit) -> Self {
        Self {
            name: name.into(),
            identity: ValueIdentity::bare(unit),
            meta: Map::new(),
        }
    }
}

/// 节点的一条输入绑定。
///
/// 恰好填 `input` / `node` / `object` 之一：
/// - `input`：引用一份输入（端口名只作为该 op 的角色名）；
/// - `node`：引用另一个节点的输出端口（`output` 为空 = 该节点唯一输出）；
/// - `object`：直接引用一个 L0 对象（结构 facet 查询用；对象是坐标，不是值）。
///
/// `object` 是 P4 对象层的最小入口：模型 / 语料 / 变量 / 任务 / 条件可以不
/// 经过 input 数值绑定就被查询结构声明。也可以让 `input` 指向
/// `ComputationInput.object`，从而把这层引用纳入查询绑定（free / domain）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NodeArg {
    /// 这份操作数在 op 里的角色名（`x` / `y` / `corpus` / 任意）；开放词表。
    pub port: String,
    /// 引用输入 id。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input: Option<String>,
    /// 引用节点 id。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node: Option<String>,
    /// 引用 L0 对象 id（objects[].id）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub object: Option<String>,
    /// 从被引节点取哪个输出端口；空 = 该节点唯一输出。
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub output: String,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 一个算术节点。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ComputationNode {
    /// 节点 id；在整包内唯一。
    pub id: String,
    /// 算子名；开放词表。Atlas 认识的算子走内部求值，不认识的记 `needs_backend`。
    pub op: String,
    /// 算术级别：L1 原始测量 / L2 派生 / L3 裁定；`unknown` = 来源未声明。
    pub level: Level,
    /// 操作数身份关系；省略表示由算子表决定（内建同量算子默认检查）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operand_identity: Option<crate::identity::OperandIdentity>,
    /// 操作数绑定（按顺序）。
    #[serde(default)]
    pub args: Vec<NodeArg>,
    /// 算子参数（常量值、轴、口径……）；开放字段。
    #[serde(default)]
    pub params: Map<String, Value>,
    /// 输出端口；至少一个。
    pub outputs: Vec<NodePort>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

// ---------------------------------------------------------------------------
// 输出：测量身份
// ---------------------------------------------------------------------------

/// 一条输出：把一个节点端口的产出登记成一条**测量身份**。
///
/// 身份维度与 ATLAS §4 一致：quantity / pathway / scope / unit / estimator，
/// 外加可选的 model / corpus / condition / variable 引用。带不齐身份的
/// 数字不能进入跨产物比较。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ComputationOutput {
    /// 输出 id；在整包内唯一。
    pub id: String,
    /// 产出该值的节点 id。
    pub node: String,
    /// 取哪个输出端口；空 = 该节点唯一输出。
    #[serde(default)]
    pub port: String,
    /// 量名；开放词表。端口已经有量名时由校验要求一致。
    pub quantity: String,
    /// 通路；省略 = 取被取端口的身份。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pathway: Option<String>,
    /// 作用域；省略 = 取被取端口的身份。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<Scope>,
    /// 单位；省略 = 取被取端口的身份。声明了就必须与端口一致。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<Unit>,
    /// 估计器 / 口径名；省略 = 取被取端口的身份。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimator: Option<String>,
    /// 模型输入 id（可选）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// 语料输入 id（可选）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corpus: Option<String>,
    /// 条件输入 id（可选）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub condition: Option<String>,
    /// 变量输入 id（可选）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variable: Option<String>,
    /// 任务对象 id（T）；结果必须原样回显，缺了不得补默认值。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task: Option<String>,
    /// 坐标帧 id；结果必须原样回显。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame: Option<String>,
    /// This output represents a judgement whose interpretation needs an external reference.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub require_reference: bool,
    /// Reference selected by the author of the computation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<Reference>,
    /// 不确定性；必须与值的单位一致。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty: Option<Uncertainty>,
    /// 自由补充（n、seed、估计器参数……）。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

impl ComputationOutput {
    /// Whether this output is waiting for an explicitly requested comparison.
    pub fn missing_required_reference(&self) -> bool {
        self.require_reference && self.reference.is_none()
    }

    /// 端口携带测量身份；输出只补 `quantity`。
    ///
    /// 省略的字段从被取端口补齐；端口缺失时保持声明值（单位缺省为空串）。
    /// 这是**组合**，不是默认值：端口本身就是声明。
    pub fn resolved_identity(&self, port: Option<&NodePort>) -> ValueIdentity {
        let port = port.map(|port| &port.identity);
        ValueIdentity {
            quantity: Some(self.quantity.clone()),
            pathway: self
                .pathway
                .clone()
                .or_else(|| port.map(|identity| identity.pathway.clone()))
                .unwrap_or_default(),
            scope: self
                .scope
                .clone()
                .or_else(|| port.map(|identity| identity.scope.clone()))
                .unwrap_or(Scope::NotApplicable),
            unit: self
                .unit
                .clone()
                .or_else(|| port.map(|identity| identity.unit.clone()))
                .unwrap_or_else(|| Unit::from_name("")),
            estimator: self
                .estimator
                .clone()
                .or_else(|| port.map(|identity| identity.estimator.clone()))
                .unwrap_or_default(),
            model: self
                .model
                .clone()
                .or_else(|| port.and_then(|identity| identity.model.clone())),
            corpus: self
                .corpus
                .clone()
                .or_else(|| port.and_then(|identity| identity.corpus.clone())),
            condition: self
                .condition
                .clone()
                .or_else(|| port.and_then(|identity| identity.condition.clone())),
            variable: self
                .variable
                .clone()
                .or_else(|| port.and_then(|identity| identity.variable.clone())),
            task: self
                .task
                .clone()
                .or_else(|| port.and_then(|identity| identity.task.clone())),
            frame: self
                .frame
                .clone()
                .or_else(|| port.and_then(|identity| identity.frame.clone())),
        }
    }
}

impl Computation {
    /// 一条输出在端口上的完整身份；节点或端口不存在时 `None`（由校验报错）。
    pub fn output_identity(&self, output: &ComputationOutput) -> Option<ValueIdentity> {
        let node = self.nodes.iter().find(|node| node.id == output.node)?;
        let port = match output.port.is_empty() {
            true => node.outputs.first()?,
            false => node.outputs.iter().find(|port| port.name == output.port)?,
        };
        Some(output.resolved_identity(Some(port)))
    }
            }

/// 算术 DAG 的作者溯源。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ComputationProvenance {
    /// 谁写的（人 / 模型 / 脚本 / 上游组件）。
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub authored_by: String,
    /// 为什么需要这盘算术。
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub reason: String,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// `atlas.computation/2`：一盘可直接交给任何执行器的带类型算术。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Computation {
    /// schema 标识（必须是 `atlas.computation/2`）。
    pub schema: String,
    /// 计算包 id；结果会回显它。
    pub id: String,
    /// L0 对象（模型 / 语料 / 变量 / 任务 / 条件）。
    #[serde(default)]
    pub objects: Vec<ComputationObject>,
    /// 输入（模型 / 语料 / 产物 / 条件 / 变量……）。
    #[serde(default)]
    pub inputs: Vec<ComputationInput>,
    /// 算术节点；可任意顺序声明，引用必须能拓扑排序。
    pub nodes: Vec<ComputationNode>,
    /// 要登记的测量输出。
    pub outputs: Vec<ComputationOutput>,
    /// 计算包自带的公式源（`.atlas` 文本）。
    ///
    /// 与随二进制分发的公式一起编译，**不覆盖内建节点**，求值仍走同一个 Rust
    /// 求值器（`compile_formula_sources` 做语法 / 单位 / 类型 / 元数检查）。
    ///
    /// 为什么它是正式字段而不是 `meta` 里的自由键：这是「Python 只描述数学、
    /// Rust 负责算」的入口。挂在 `meta` 下等于给了一条 schema 看不见的通道
    /// （ATLAS.md 禁止项 4 的温床）。`meta.formula_sources` 仅为既有文档保留兼容。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub local_formulas: Vec<String>,
    /// 作者溯源。
    #[serde(default)]
    pub provenance: ComputationProvenance,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

impl Computation {
    /// 回显给结果的计算包 id。
    pub fn identity(&self) -> &str {
        &self.id
    }
            }

// ---------------------------------------------------------------------------
// 结果
// ---------------------------------------------------------------------------

/// 可回放的一个直接派生输入。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DerivationInput {
    /// 输入在 method 中的稳定定位（`input:<id>` 或 `node:<id>:<port>`）。
    pub id: String,
    /// 回放时使用的值；缺失值不会被补成 0。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<Value>,
    /// 输入单位。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<Unit>,
}

/// 派生声明的 provenance。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DerivationProvenance {
    /// 计算包 id。
    pub computation: String,
    /// 产出该值的节点 id。
    pub node: String,
    /// 产出该值的端口。
    pub port: String,
    /// 求值器或后端身份。
    pub evaluator: String,
}

/// 结论边界：明确这条结果最多支持到哪一级 claim。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ClaimBoundary {
    /// L1 / L2 / L3 / unknown。
    pub level: Level,
    /// 面向消费方的边界说明。
    pub statement: String,
}

/// 一条轻量、可回放的解释闭包。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Derivation {
    /// 该派生声明对应的输出值；不可用时为空。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<Value>,
    /// 可执行算子及参数的稳定 JSON 表示。
    pub method: String,
    /// 回放所需的直接输入快照。
    #[serde(default)]
    pub inputs: Vec<DerivationInput>,
    /// L3 裁定参照（若声明）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<Reference>,
    /// 值的不确定性（若声明）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty: Option<Uncertainty>,
    /// 本次求值用到的本地公式源摘要（`sha256:<hex>`）；没有本地公式时省略。
    ///
    /// 结果不复制公式源全文：原文在计算包里，两者合起来可复算；
    /// 摘要让「这条读数是不是用那份公式算的」可以被独立核对。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_formulas_digest: Option<String>,
    /// 计算来源定位。
    pub provenance: DerivationProvenance,
    /// 这条结果允许支持的 claim 边界。
    pub claim_boundary: ClaimBoundary,
}

impl Derivation {
    /// 结构层检查；不访问模型或外部后端。
    pub fn violations(&self, at: &str) -> Vec<String> {
        let mut out = Vec::new();
        if self.method.trim().is_empty() {
            out.push(format!("{at}.method 为空；派生必须可回放"));
        }
        if self.provenance.computation.trim().is_empty()
            || self.provenance.node.trim().is_empty()
            || self.provenance.port.trim().is_empty()
            || self.provenance.evaluator.trim().is_empty()
        {
            out.push(format!("{at}.provenance 不完整；派生必须可定位"));
        }
        if self.claim_boundary.statement.trim().is_empty() {
            out.push(format!("{at}.claim_boundary.statement 为空；必须明确结论边界"));
        }
        for (index, input) in self.inputs.iter().enumerate() {
            if input.id.trim().is_empty() {
                out.push(format!("{at}.inputs[{index}].id 为空；输入必须可定位"));
            }
            if input.value.is_some() && input.unit.is_none() {
                out.push(format!("{at}.inputs[{index}] 有 value 但没有 unit"));
            }
        }
        out
    }
}

/// 一个节点的输出算出了什么。测量身份逐字段回显，结果可以单独被消费。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OutputResult {
    /// 回显的输出 id。
    pub id: String,
    /// 量名。
    pub quantity: String,
    /// 通路。
    #[serde(default)]
    pub pathway: String,
    /// 作用域。
    #[serde(default = "default_scope")]
    pub scope: Scope,
    /// 单位；`ok` 时必须给出且等于声明单位。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<Unit>,
    /// 估计器 / 口径名。
    pub estimator: String,
    /// 模型输入 id。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// 语料输入 id。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corpus: Option<String>,
    /// 条件输入 id。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub condition: Option<String>,
    /// 变量输入 id。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variable: Option<String>,
    /// 回显声明的任务对象 id。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task: Option<String>,
    /// 回显声明的坐标帧。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame: Option<String>,
    /// 回显节点级别。
    #[serde(default = "default_level")]
    pub level: Level,
    /// 回显裁定参照（若有）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<Reference>,
    /// 回显不确定性（若有）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty: Option<Uncertainty>,
    /// 不能下结论时的类型化记录；与 `status` 非 `ok` 配套。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub undetermined: Option<Undetermined>,
    /// 生产方可附带用于回放的派生过程。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub derivation: Option<Derivation>,
    /// 状态。
    pub status: BackendStatus,
    /// 点值；只有 `ok` 且 `kind=point` 允许出现。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<Value>,
    /// 解形态；默认 `point`，因此旧的 `value` 语义不变。
    #[serde(default = "crate::value::default_kind")]
    pub kind: crate::value::ValueKind,
    /// 集合元素（`kind=set`）或锥生成元（`kind=cone`）；其余形态必须为空。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub values: Vec<Value>,
    /// 区间下界（`kind=interval`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    /// 区间上界（`kind=interval`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
    /// 非 `ok` 的原因；`ok` 时只有 `kind=region` 允许有原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 一个需要外部能力的节点：整包算术里的哪一段要交出去。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NeedsBackend {
    /// 节点 id。
    pub node: String,
    /// 算子名。
    pub op: String,
    /// 为什么内部求值器不接。
    pub reason: String,
    /// 该节点的输出端口名。
    #[serde(default)]
    pub ports: Vec<String>,
    /// 补什么才能继续：缺的能力 / 数据 / 上游值。空 = 未说明，结果自洽性检查会拒绝。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unlock: Vec<String>,
    /// 已经算出的部分（上游节点 / 直接输入），延迟状态不折叠已完成的算术。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub already_computed: Vec<String>,
}

/// 外部执行一次尝试的可核验回执。
///
/// 这些字段不是“后端自述”的装饰：合并器只有在回执明确声明独立执行并绑定
/// 到本次计算包、输入和输出时，才把结果记为独立佐证。缺回执仍可保留数值，
/// 但只能标记为 unverified。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ExecutionReceipt {
    /// 后端或传输实现的稳定身份。
    pub backend: String,
    /// 本次 dispatch / shard 请求的内容摘要。
    pub request_digest: String,
    /// 计算包身份。
    pub computation: String,
    /// 分片身份；整包执行时为空。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard: Option<String>,
    /// 外部执行实际消费的 resolved input 摘要。
    pub inputs_digest: String,
    /// 外部回传载荷摘要。
    pub outputs_digest: String,
    /// 一次执行尝试的 nonce 或不可复用 id。
    pub attempt: String,
    /// 是否声明为独立执行；false 不能作为独立佐证。
    pub independent: bool,
    /// 自由补充（签名、证明系统版本等）。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

impl ExecutionReceipt {
    /// Digest canonical JSON output payload, including identities, statuses and metadata.
    pub fn outputs_digest(outputs: &[OutputResult]) -> String {
        use sha2::{Digest, Sha256};
        let bytes = serde_json::to_vec(outputs).expect("output results are serializable");
        format!("sha256:{}", hex::encode(Sha256::digest(bytes)))
    }

    /// Canonical digest for the materialized computation request.
    pub fn request_digest<T: Serialize>(request: &T) -> String {
        use sha2::{Digest, Sha256};
        let bytes = serde_json::to_vec(request).expect("request is serializable");
        format!("sha256:{}", hex::encode(Sha256::digest(bytes)))
    }

    /// Digest for the resolved values actually supplied as execution inputs.
    pub fn resolved_inputs_digest(resolved: &BTreeMap<String, BTreeMap<String, crate::dispatch::ResolvedValue>>) -> String {
        use sha2::{Digest, Sha256};
        let bytes = serde_json::to_vec(resolved).expect("resolved inputs are serializable");
        format!("sha256:{}", hex::encode(Sha256::digest(bytes)))
    }

    /// 回执自身的结构检查；缺少回执由消费方判为未见证。
    pub fn violations(&self) -> Vec<String> {
        let mut out = Vec::new();
        for (name, value) in [
            ("backend", &self.backend),
            ("request_digest", &self.request_digest),
            ("computation", &self.computation),
            ("inputs_digest", &self.inputs_digest),
            ("outputs_digest", &self.outputs_digest),
            ("attempt", &self.attempt),
        ] {
            if value.trim().is_empty() {
                out.push(format!("execution receipt 的 {name} 不能为空"));
            }
        }
        if !self.independent {
            out.push("execution receipt 未声明 independent=true".to_string());
        }
        out
    }
}
/// 求值溯源：实际算了哪些节点、哪些交出去了。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EvaluationProvenance {
    /// 执行器名（如 `atlas.internal`）。
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub evaluator: String,
    /// 实际耗时（毫秒）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elapsed_ms: Option<u64>,
    /// DAG 里的节点总数。
    #[serde(default)]
    pub nodes_total: u64,
    /// 内部求值器实际执行（且产出值）的节点数。
    #[serde(default)]
    pub nodes_evaluated: u64,
    /// 需要外部后端的节点（按 DAG 顺序）。
    #[serde(default)]
    pub needs_backend: Vec<NeedsBackend>,
    /// 外部执行回执；缺失表示结果未被独立执行见证。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receipt: Option<ExecutionReceipt>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// `atlas.computation_result/2`：一盘算术的求值结果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ComputationResult {
    /// schema 标识（必须是 `atlas.computation_result/2`）。
    pub schema: String,
    /// 回显的计算包 id。
    pub computation: String,
    /// 整包状态。
    pub status: ComputeStatus,
    /// 逐输出结果（顺序与计算包一致）。
    pub outputs: Vec<OutputResult>,
    /// 求值溯源。
    #[serde(default)]
    pub provenance: EvaluationProvenance,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

impl ComputationResult {
    /// 由 DAG 与逐输出结果推出整包状态。
    ///
    /// 顺序固定：`error` 优先；全 `ok` 才是 `ok`；有 `ok` 有非 `ok` 是
    /// `partial`；没有 `ok` 时 `needs_backend` 优先于 `missing`。
    pub fn status_of(outputs: &[OutputResult]) -> ComputeStatus {
        let any = |status: BackendStatus| outputs.iter().any(|item| item.status == status);
        let all_ok = !outputs.is_empty() && outputs.iter().all(|item| item.status.is_ok());
        // 未知状态不能被折叠成 missing：那会把「不认识」伪装成「模型没提供」。
        if any(BackendStatus::Error) || outputs.iter().any(|item| item.status.is_open()) {
            ComputeStatus::Error
        } else if all_ok {
            ComputeStatus::Ok
        } else if outputs.iter().any(|item| item.status.is_ok()) {
            ComputeStatus::Partial
        } else if any(BackendStatus::NeedsBackend) {
            ComputeStatus::NeedsBackend
        } else if any(BackendStatus::Undetermined) {
            ComputeStatus::Undetermined
        } else {
            ComputeStatus::Missing
        }
    }
}

#[cfg(test)]
mod tests;
