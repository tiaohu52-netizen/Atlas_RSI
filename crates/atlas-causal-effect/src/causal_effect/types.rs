//! 契约类型与常量：四元组读数、L1 身份、patch 语义与请求 / 产物数据模型。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// 线性/无交互中介不变量。
pub const MEDIATION_INVARIANT: &str = "TE = NDE + NIE (linear/no-interaction)";

/// 本组件不决定的事（ATLAS.md：actions only as proposal）。
pub const NON_AUTHORITIES: &[&str] = &[
    "does not load a model or read tensor payloads (zero model, zero payload)",
    "does not execute a forward pass or an interchange/path patch intervention",
    "does not train, edit, or mutate model weights (read-only intervention on activations)",
    "does not promote synthetic-only reads to real_evidence",
    "does not invent a reference or a 0 uncertainty bound when missing",
    "does not hardcode model/task/head names, layer paths, or significance thresholds",
    "does not aggregate across estimators without an explicit normalisation node",
    "does not decide whether a mechanism is 'the' explanation (user judgement)",
];

// --------------------------------------------------------------------------- //
// 求值失败：三态，携带原因。禁止防御性兜底。
// --------------------------------------------------------------------------- //

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum CausalEffectError {
    /// 必需输入缺失（语义缺测）。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要 forward-with-patch 执行器与真实模型实测。
    NeedsBackend(String),
}

impl CausalEffectError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        CausalEffectError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        CausalEffectError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        CausalEffectError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match self {
            CausalEffectError::Missing(reason)
            | CausalEffectError::Undetermined(reason)
            | CausalEffectError::NeedsBackend(reason) => reason,
        }
    }
}

// --------------------------------------------------------------------------- //
// 四元组读数。`value`/`provenance` 强制；`reference`/`uncertainty` 是比较/精度前提，
// 可以诚实地为 Missing / Undetermined。
// --------------------------------------------------------------------------- //

/// 比较前提。L1 可以诚实地携带 `Missing`；任何 L2/L3 的「超过噪声」判定都需要真实
/// 控制参照（ATLAS.md graph.reference_required）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Reference {
    /// 无控制参照 ⇒ verdict 停在 undetermined，不补 0。
    Missing,
    /// 控制干预参照：读数与零假设半宽（半宽来自控制测量，不是常量）。
    Control {
        /// 控制干预读数。
        value: f64,
        /// 零假设半宽。
        null_half_width: f64,
    },
}

/// 精度前提。无界 ⇒ `Undetermined`；绝不伪造 0 界。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Uncertainty {
    /// 精度界未声明 ⇒ undetermined。
    Undetermined,
    /// 95% 置信区间。
    Ci95 {
        /// 下界。
        lo: f64,
        /// 上界。
        hi: f64,
        /// 区间方法（可选，例如 `bootstrap`）。
        #[serde(default, skip_serializing_if = "Option::is_none")]
        method: Option<String>,
    },
}

/// 读数的来源与口径。所有字段都是输入或实测参照，不是常量。
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
pub struct Provenance {
    /// 估计量名（数据，不是白名单）。
    pub estimator: String,
    /// 通路声明。
    pub pathway: String,
    /// 条件（split/skeleton/alpha/seed/corpus）。
    pub condition: String,
    /// 变量。
    pub variable: String,
    /// 随机种子（输入）。
    #[serde(default)]
    pub seeds: Vec<u64>,
    /// 产物引用（输入）。
    #[serde(default)]
    pub artifacts: Vec<String>,
}

/// 通用 Atlas 输出四元组。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Readout {
    /// 效应值；不可算时缺失。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// 比较前提（控制参照 / 缺失）。
    pub reference: Reference,
    /// 精度前提（CI / 未确定）。
    pub uncertainty: Uncertainty,
    /// 来源与口径。
    pub provenance: Provenance,
}

// --------------------------------------------------------------------------- //
// L1 身份八元组（ATLAS.md §4）。坐标，不是值。
// --------------------------------------------------------------------------- //

/// L1 身份八元组：model × pathway × quantity × condition × variable × estimator ×
/// scope × unit。
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
pub struct Identity {
    /// 模型。
    pub model: String,
    /// 通路。
    pub pathway: String,
    /// 量。
    pub quantity: String,
    /// 条件。
    pub condition: String,
    /// 变量。
    pub variable: String,
    /// 估计量。
    pub estimator: String,
    /// 范围。
    pub scope: String,
    /// 单位。
    pub unit: String,
}


// --------------------------------------------------------------------------- //
// 状态格。`ready != observed`；`synthetic-only` 是独立的槽。
// --------------------------------------------------------------------------- //

/// 状态格。`NeedsBackend` 是延迟态，不是终结态：携带缺什么、解锁什么、已算了什么。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Status {
    /// 已定义。
    Defined,
    /// 已注册。
    Registered,
    /// 已执行。
    Enforced,
    /// 仅合成读数（不升级为 real_evidence）。
    SyntheticOnly,
    /// 真实证据。
    RealEvidence,
    /// 延迟态：携带缺什么、解锁什么、已算了什么（禁止防御性兜底当实现）。
    NeedsBackend {
        /// 缺什么。
        missing: String,
        /// 补什么就能解锁什么。
        reachable: String,
        /// 已经算出的部分。
        #[serde(default)]
        computed: Vec<String>,
    },
    /// 数学不适用 / 前提不成立。
    Undetermined,
    /// 必需输入缺失。
    Missing,
}

// --------------------------------------------------------------------------- //
// 因果估计量（数据）+ 公式语言草图。求值器不按算子分支（禁止手写）；这些字符串是
// 公式源，下面的通用代数是唯一的执行骨架（系数是输入）。
// --------------------------------------------------------------------------- //

/// 因果估计量（开放数据，不是闭合白名单）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Estimand {
    /// 总效应。
    TotalEffect,
    /// 自然直接效应。
    NaturalDirectEffect,
    /// 自然间接效应。
    NaturalIndirectEffect,
    /// 路径特异效应。
    PathSpecific {
        /// 路径上的边。
        #[serde(default)]
        edges: Vec<String>,
    },
    /// 互换干预精度（IIA）。
    InterchangeInterventionAccuracy,
    /// 电路忠实度。
    CircuitFaithfulness,
}


// --------------------------------------------------------------------------- //
// 通用线性中介代数。m = a*x ; y = b*x + c*m。系数 a,b,c 是**输入**（实测/植入），
// 绝不硬编码。这是闭式检验（numpy sim 以 ~1e-15 对照 patching）。
// --------------------------------------------------------------------------- //


// --------------------------------------------------------------------------- //
// patch 语义（数据）：node interchange vs path-specific（patch 哪条边、冻结哪些下游路径）。
// --------------------------------------------------------------------------- //

/// patch 种类。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PatchKind {
    /// 节点互换：替换节点激活到所有下游（interchange intervention）。
    NodeInterchange,
    /// 路径特异：只替换 src 节点对 dst 边的贡献；冻结其它路径。
    PathSpecific,
}

/// 一条有向边 `src -> dst`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PatchEdge {
    /// 起点节点。
    pub src: String,
    /// 终点节点。
    pub dst: String,
}

/// patch 声明。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PatchSpec {
    /// patch 种类。
    pub kind: PatchKind,
    /// 源节点。
    pub source_node: String,
    /// `(src, dst)` 边：PathSpecific 必填；NodeInterchange 为 `None`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edge: Option<PatchEdge>,
    /// clean 输入声明。
    pub base_input: String,
    /// counterfactual 输入声明。
    pub source_input: String,
}

// --------------------------------------------------------------------------- //
// 四元组 verdict 逻辑。无阈值：零假设半宽来自控制测量（Reference::Control），
// 不是 Rust 常量。与 numpy `effect_with_uncertainty` verdict 完全一致。
// --------------------------------------------------------------------------- //

/// 四元组裁定。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// CI 排除 0 且 `|value| - ci_half > null_half`。
    ExceedsNull,
    /// CI 含 0，或精度界未声明。
    Undetermined,
    /// 控制参照缺失。
    MissingReference,
    /// 效应值不可算。
    MissingValue,
}


// --------------------------------------------------------------------------- //
// 请求 / 读数类型（组件端口）。
// --------------------------------------------------------------------------- //

/// 线性电路声明（闭式代数输入）：系数 + 干预量。缺失 ⇒ `needs_backend`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LinearCircuit {
    /// `x -> m` 系数。
    pub a: f64,
    /// `x -> y` 直连系数。
    pub b: f64,
    /// `m -> y` 系数。
    pub c: f64,
    /// 干预量 `dx = x_src - x_base`。
    pub dx: f64,
}

/// 控制参照与不确定度（verdict 前提）。缺失 ⇒ reference/uncertainty 诚实为
/// Missing/Undetermined。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ControlSpec {
    /// 控制干预读数。
    pub control_value: f64,
    /// 零假设半宽（来自控制测量，不是常量）。
    pub null_half_width: f64,
    /// 95% CI 下界。
    pub ci_lo: f64,
    /// 95% CI 上界。
    pub ci_hi: f64,
    /// CI 方法（可选）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<String>,
}

/// 效应三元组（`decompose` 输入）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EffectTriple {
    /// 总效应 `TE`。
    pub total: f64,
    /// 自然直接效应 `NDE`。
    pub direct: f64,
    /// 自然间接效应 `NIE`。
    pub indirect: f64,
    /// 交互余项容差；缺失 ⇒ `undetermined`（不补 0）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interaction_tol: Option<f64>,
}

/// 抽象对齐读数（`abstraction_check` 输入）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AbstractionSpec {
    /// 低层模型对齐干预读数。
    #[serde(default)]
    pub low_readouts: Vec<f64>,
    /// 高层因果模型读数。
    #[serde(default)]
    pub high_readouts: Vec<f64>,
    /// 对齐容差。
    pub tol: f64,
}

/// 忠实度输入（`circuit_faithfulness` 输入）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FaithfulnessSpec {
    /// 完整模型效应 `Y_full(src) - Y_full(base)`。
    pub full_effect: f64,
    /// 电路模型效应 `Y_circuit(src) - Y_circuit(base)`。
    pub circuit_effect: f64,
}

/// 请求（输入端口 `atlas.causal_effect_request/1`）。
///
/// 五个 operation 共用一份请求类型；每个 operation 只消费自己声明的字段，未声明
/// 的字段保持 `None`。L1 身份八元组是任何效应读数的坐标前提，必须显式给出。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CausalEffectRequest {
    /// L1 身份：模型。
    pub model: String,
    /// L1 身份：通路。
    pub pathway: String,
    /// L1 身份：量。
    pub quantity: String,
    /// L1 身份：条件。
    pub condition: String,
    /// L1 身份：变量。
    pub variable: String,
    /// L1 身份：估计量。
    pub estimator: String,
    /// L1 身份：范围。
    pub scope: String,
    /// L1 身份：单位。
    pub unit: String,
    /// 读出节点（patch/path 的读出位置）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub readout_node: Option<String>,
    /// patch 声明（node interchange / path specific）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub patch: Option<PatchSpec>,
    /// 线性电路系数（闭式代数输入；缺失 ⇒ `needs_backend`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub circuit: Option<LinearCircuit>,
    /// 控制参照与不确定度（verdict 前提）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub control: Option<ControlSpec>,
    /// 效应三元组（`decompose` 输入）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effects: Option<EffectTriple>,
    /// 抽象对齐读数（`abstraction_check` 输入）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abstraction: Option<AbstractionSpec>,
    /// 忠实度输入（`circuit_faithfulness` 输入）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub faithfulness: Option<FaithfulnessSpec>,
    /// 随机种子（provenance）。
    #[serde(default)]
    pub seeds: Vec<u64>,
    /// 产物引用（provenance）。
    #[serde(default)]
    pub artifacts: Vec<String>,
}

/// 读数（产物 `atlas.causal_effect/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CausalEffect {
    /// 产物 schema 标识。
    pub schema: String,
    /// 产出该读数的 operation id。
    pub operation: String,
    /// 效应值（不可算时缺失）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// 比较前提（控制参照 / 缺失）。
    pub reference: Reference,
    /// 精度前提（CI / 未确定）。
    pub uncertainty: Uncertainty,
    /// 来源与口径。
    pub provenance: Provenance,
    /// L1 身份八元组。
    pub identity: Identity,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 估计量（estimand）。
    pub estimand: String,
    /// 四元组裁定（`exceeds_null` / `undetermined` / `missing_reference` /
    /// `missing_value`）；不适用于 decompose/abstraction/faithfulness。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verdict: Option<String>,
    /// `decompose`：总效应。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total: Option<f64>,
    /// `decompose`：直接效应。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub direct: Option<f64>,
    /// `decompose`：间接效应。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub indirect: Option<f64>,
    /// `decompose`：交互余项 `TE - NDE - NIE`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residual: Option<f64>,
    /// `abstraction_check`：干预个数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_interventions: Option<u32>,
    /// `abstraction_check`：对齐容差。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tol: Option<f64>,
    /// `circuit_faithfulness`：完整模型效应。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full_effect: Option<f64>,
    /// `circuit_faithfulness`：电路模型效应。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub circuit_effect: Option<f64>,
}
