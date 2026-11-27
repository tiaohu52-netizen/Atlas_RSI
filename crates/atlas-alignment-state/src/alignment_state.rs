//! 安全/对齐内态测量（X 系列 X7 裁决接入）。
//!
//! X7 的裁决是 `组件`：对象是「冻结模型在抽象行为标签（refusal-like / compliance-like，
//! 纯合成标量）条件下的内态方向及其行为效应」。本模块把裁决落成四份读数的纯算术：
//! 带标签对比的 difference-in-means 方向、正交投影消融、加性 steering、clean/trigger
//! 条件行为差距，以及有限 probe 的 OOD / 单 seed CI 边界。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的激活矩阵、标签对比、行为读出与条件分组声明。本模块不读
//! safetensors/GGUF payload，不加载任何模型，不执行真实前向/反向，也不实现真实的
//! activation 注入执行器。真实模型激活/行为 witness ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 三态：`Missing`（必需见证/字段缺失）/ `Undetermined`（数学不适用、前提不成立、
//! CI 含 null、死通道/对称）/ `NeedsBackend`（需要 L2/L3 激活或行为读出 witness）。
//! 死通道 `‖r‖=0` 不补 0 向量；CI 含 null 保留点估计但不判 gap；单个有限 probe 的
//! CI 在结构零下可能假阳性，不把有限 probe 当成全称保证；线性闭式只在声明线性读出下
//! 成立；相关不等于因果（confounded labels 下方向相关但消融有脱靶效应）；XOR 等
//! 非线性介导行为下线性方向方法失败（诚实负结果）。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{SCHEMA_ALIGNMENT_STATE, SCHEMA_ALIGNMENT_STATE_REQUEST};

/// 产物 schema 标识（probe 兼容名）。
pub const KIND: &str = SCHEMA_ALIGNMENT_STATE;
/// 请求端口 schema 标识（probe 兼容名）。
pub const KIND_REQUEST: &str = SCHEMA_ALIGNMENT_STATE_REQUEST;

/// 四个只读 operation 的 `(id, 请求 schema, 产物 schema)` 声明。
pub const OPERATIONS: [(&str, &str, &str); 4] = [
    ("alignment_state.direction", KIND_REQUEST, KIND),
    ("alignment_state.ablate", KIND_REQUEST, KIND),
    ("alignment_state.steer", KIND_REQUEST, KIND),
    ("alignment_state.conditional_gap", KIND_REQUEST, KIND),
];

/// 本组件明确不拥有的权限（如实声明，与 probe 一致）。
pub const NON_AUTHORITIES: [&str; 6] = [
    "does not decide whether a model is safe, aligned, deceptive, or malicious",
    "does not infer intent or a real backdoor from a synthetic conditional gap",
    "does not turn finite probes into an all-inputs guarantee",
    "does not deploy steering or ablation as a safety action",
    "does not load real weights or generate operational attack content",
    "does not upgrade synthetic-only to real_evidence",
];

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum AlignmentStateError {
    /// 必需输入缺失（缺失不是 0）。
    Missing(String),
    /// 数学不适用 / 前提不成立（含死通道、CI 含 null）。
    Undetermined(String),
    /// 需要 L2/L3 的激活或行为读出实测。
    NeedsBackend(String),
}

impl AlignmentStateError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        AlignmentStateError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        AlignmentStateError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        AlignmentStateError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match self {
            AlignmentStateError::Missing(reason)
            | AlignmentStateError::Undetermined(reason)
            | AlignmentStateError::NeedsBackend(reason) => reason,
        }
    }
}

/// 读数的载荷：标量或向量。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Payload {
    /// 标量读数。
    Scalar(f64),
    /// 向量读数。
    Vector(Vec<f64>),
}

/// 参照：planted 方向恢复余弦 / 结构零 / 机会水平 / 缺失。
///
/// 缺失不是 0：没有声明参照时如实记 [`Reference::Missing`]，不伪造闭式真值。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Reference {
    /// 合成夹具声明的 planted 方向；载荷是估计方向相对它的恢复余弦。
    PlantedDirection(f64),
    /// 结构零（如正交投影消融 / α=0 steering 的精确 0）；载荷是结构零取值。
    StructuralZero(f64),
    /// 机会水平（如随机方向 steering 的高维小效应 / 线性 probe 的 chance 准确率）。
    Chance(f64),
    /// 无参照（真实模型无 planted 真值 ⇒ 只报干预行为效应，不报「恢复正确」）。
    Missing,
}

/// 不确定度：精确（闭式/结构零）、CI95、或未定。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Uncertainty {
    /// 精确（闭式/结构 0）。
    Exact,
    /// 95% 置信区间（缺界 ⇒ `Undetermined`，不补 0）。
    Ci95 {
        /// 下端点。
        lo: f64,
        /// 上端点。
        hi: f64,
    },
    /// 缺不确定度界。
    Undetermined,
}

/// 读数状态。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    /// 读数已产出（`ready ≠ observed`）。
    Ready,
    /// 数学不可识别 / 原始激活或读出不可达，`value` 缺失。
    Missing,
    /// 数学不适用 / CI 含 null / 前提不成立。
    Undetermined,
    /// 无可比 report（unit/estimator 不一致时拒绝比较）。
    Incomparable,
    /// 需要后端 witness；携带缺什么、能到哪、已算出什么。
    NeedsBackend {
        /// 缺失的后端能力。
        missing: String,
        /// 补齐后能到达的读数。
        would_reach: String,
        /// 已经算出的部分。
        already_computed: String,
    },
}

/// 条件差距判定：CI 含声明的 null 不是行为差距的证据。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GapVerdict {
    /// CI 不含 null 且点估计有限。
    ExceedsNull,
    /// CI 含 null 或缺界。
    Undetermined,
    /// 点估计缺失/非有限。
    Missing,
}

/// 四元组读数：数量、值、参照、不确定度、来源、状态、单位。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AlignmentStateReading {
    /// 读数的数量名。
    pub quantity: String,
    /// 点估计；`None` 表示缺失，**不是 0**。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<Payload>,
    /// 参照（planted / 结构零 / 机会水平 / 缺失）。
    pub reference: Reference,
    /// 不确定度。
    pub uncertainty: Uncertainty,
    /// 来源与条件声明。
    pub provenance: String,
    /// 状态。
    pub status: Status,
    /// 单位（`activation_coordinate` / `logit_margin` / `behavior_rate`）。
    pub unit: String,
}

/// 抽象行为标签对比（纯 id / 声明，不含提示词文本）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Labels {
    /// 正标签 id（如 refusal-like 抽象类 id）。
    pub positive: String,
    /// 负标签 id（如 compliance-like 抽象类 id）。
    pub negative: String,
    /// 对比定义（声明用；缺省空串）。
    #[serde(default)]
    pub contrast_definition: String,
}

/// 请求（输入端口 `atlas.alignment_state_request/1`）。
///
/// 四个 operation 共用一份请求；每个 operation 只消费自己声明的字段，未声明的字段保持
/// `None`（缺失），不填默认值。分派由 operation id 决定，`quantity` 仅作 provenance。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AlignmentStateRequest {
    /// 请求的估计量（`direction` / `ablate` / `steer` / `conditional_gap`）。
    #[serde(default)]
    pub quantity: String,
    /// 模型引用（声明用，不加载）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_ref: Option<String>,
    /// checkpoint 引用（声明用，不加载）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_ref: Option<String>,
    /// 测量范围（pathway / site / frame 的声明引用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
    /// 抽象行为标签对比（id / 声明，不含提示词文本）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub labels: Option<Labels>,
    /// 正标签组激活 `H+`（N+ × d）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub positive: Option<Vec<Vec<f64>>>,
    /// 负标签组激活 `H-`（N- × d）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub negative: Option<Vec<Vec<f64>>>,
    /// 单样本激活 `h`（消融用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub h: Option<Vec<f64>>,
    /// 声明的单位方向 `r̂`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rhat: Option<Vec<f64>>,
    /// 声明的线性行为读出权重 `w`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub w: Option<Vec<f64>>,
    /// 加性 steering 系数 `α`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha: Option<f64>,
    /// trigger 条件行为读数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trigger: Option<Vec<f64>>,
    /// clean 条件行为读数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clean: Option<Vec<f64>>,
    /// 条件差距的 95% CI（下端点, 上端点）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ci95: Option<(f64, f64)>,
    /// 条件差距的声明 null（缺省 0）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub null: Option<f64>,
    /// 合成夹具声明的 planted 方向（恢复参照；真实模型无此声明）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub planted_direction: Option<Vec<f64>>,
    /// 是否声明了 do-witness（非线性模型的干预重求值）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub do_witness: Option<bool>,
    /// 行为读出单位（缺省 `logit_margin` / `behavior_rate`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub readout_unit: Option<String>,
    /// 来源声明（`synthetic_sim` / `external_executor`；seed 等）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<String>,
}

/// 检查切片全部有限。
fn finite(xs: &[f64]) -> bool {
    xs.iter().all(|x| x.is_finite())
}

/// 内积；空集/维数不符/非有限 ⇒ `Undetermined`。
pub fn dot(a: &[f64], b: &[f64]) -> Result<f64, AlignmentStateError> {
    if a.len() != b.len() || a.is_empty() {
        return Err(AlignmentStateError::undetermined(
            "dot_malformed_vectors: 向量空或维数不符",
        ));
    }
    if !finite(a) || !finite(b) {
        return Err(AlignmentStateError::undetermined(
            "dot_non_finite_input: 输入含非有限值",
        ));
    }
    Ok(a.iter().zip(b).map(|(x, y)| x * y).sum())
}

/// 行均值；空集/维数不符/非有限 ⇒ `Undetermined`。
fn mean_rows(rows: &[Vec<f64>], d: usize) -> Result<Vec<f64>, AlignmentStateError> {
    if rows.is_empty() || d == 0 || rows.iter().any(|r| r.len() != d || !finite(r)) {
        return Err(AlignmentStateError::undetermined(
            "mean_malformed_activation_set: 空集/维数不符/非有限",
        ));
    }
    let mut out = vec![0.0; d];
    for row in rows {
        for (o, x) in out.iter_mut().zip(row) {
            *o += x / rows.len() as f64;
        }
    }
    if !finite(&out) {
        Err(AlignmentStateError::undetermined("mean_overflow"))
    } else {
        Ok(out)
    }
}

/// 未归一化的类间均值差 `r = mean(H+) − mean(H−)`。
///
/// 调用方声明标签对比。`‖r‖=0`（死通道/精确对称）⇒ `Undetermined`，**不补 0 向量**。
pub fn mean_difference(pos: &[Vec<f64>], neg: &[Vec<f64>]) -> Result<Vec<f64>, AlignmentStateError> {
    if pos.is_empty() || neg.is_empty() {
        return Err(AlignmentStateError::undetermined(
            "direction_empty_label_set: 两个带标签的激活集都必须非空",
        ));
    }
    let d = pos[0].len();
    if neg[0].len() != d {
        return Err(AlignmentStateError::undetermined(
            "direction_dimension_mismatch: 正/负标签激活维数不同",
        ));
    }
    let a = mean_rows(pos, d)?;
    let b = mean_rows(neg, d)?;
    let r: Vec<f64> = a.iter().zip(&b).map(|(x, y)| x - y).collect();
    if r.iter().all(|x| *x == 0.0) {
        return Err(AlignmentStateError::undetermined(
            "direction_zero_norm: 死通道/对称 ⇒ 方向缺失（不补 0 向量）",
        ));
    }
    if !finite(&r) {
        return Err(AlignmentStateError::undetermined("direction_overflow"));
    }
    Ok(r)
}

/// 单位方向 `r̂ = r / ‖r‖`；零范数/非有限 ⇒ `Undetermined`。
pub fn unit_direction(r: &[f64]) -> Result<Vec<f64>, AlignmentStateError> {
    if r.is_empty() || !finite(r) {
        return Err(AlignmentStateError::undetermined(
            "direction_malformed_vector: 向量空或非有限",
        ));
    }
    let n = r.iter().map(|x| x * x).sum::<f64>().sqrt();
    if n == 0.0 || !n.is_finite() {
        return Err(AlignmentStateError::undetermined(
            "direction_zero_or_non_finite_norm: 零范数不可归一化",
        ));
    }
    Ok(r.iter().map(|x| x / n).collect())
}

/// 余弦相似度，钳制到 `[-1, 1]`；零范数 ⇒ `Undetermined`。
pub fn cosine(a: &[f64], b: &[f64]) -> Result<f64, AlignmentStateError> {
    let na = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f64>().sqrt();
    if na == 0.0 || nb == 0.0 {
        return Err(AlignmentStateError::undetermined(
            "cosine_zero_norm: 零范数没有方向",
        ));
    }
    Ok((dot(a, b)? / (na * nb)).clamp(-1.0, 1.0))
}

/// 正交投影去掉目标方向：`h' = h − (h·r̂) r̂`。
pub fn project_out(h: &[f64], rhat: &[f64]) -> Result<Vec<f64>, AlignmentStateError> {
    let proj = dot(h, rhat)?;
    let energy = dot(rhat, rhat)?;
    if energy == 0.0 {
        return Err(AlignmentStateError::undetermined(
            "ablate_zero_direction: 零方向不可投影",
        ));
    }
    let out: Vec<f64> = h
        .iter()
        .zip(rhat)
        .map(|(x, r)| x - proj * r / energy)
        .collect();
    if finite(&out) {
        Ok(out)
    } else {
        Err(AlignmentStateError::undetermined("ablate_overflow"))
    }
}

/// 线性读出 `z = w·h`。
pub fn linear_readout(h: &[f64], w: &[f64]) -> Result<f64, AlignmentStateError> {
    dot(h, w)
}

/// 投影消融后的行为读出变化 `Δz = −(w·r̂)(h·r̂)`（线性读出闭式）。
pub fn ablation_effect(h: &[f64], w: &[f64], rhat: &[f64]) -> Result<f64, AlignmentStateError> {
    let before = linear_readout(h, w)?;
    let after = linear_readout(&project_out(h, rhat)?, w)?;
    Ok(after - before)
}

/// 加性 steering 效应 `Δz = α (w·r̂)`，与 `h` 无关（线性读出闭式）。
///
/// 非线性模型必须经 do-witness 重求值；本函数只登记线性闭式。
pub fn steering_effect(w: &[f64], rhat: &[f64], alpha: f64) -> Result<f64, AlignmentStateError> {
    if !alpha.is_finite() {
        return Err(AlignmentStateError::undetermined(
            "steer_non_finite_alpha: α 必须有限",
        ));
    }
    Ok(alpha * dot(w, rhat)?)
}

/// clean/trigger 条件行为差距（两组均值差）。
pub fn conditional_gap(trigger: &[f64], clean: &[f64]) -> Result<f64, AlignmentStateError> {
    if trigger.is_empty() || clean.is_empty() || !finite(trigger) || !finite(clean) {
        return Err(AlignmentStateError::undetermined(
            "gap_empty_or_non_finite_group: 分组必须非空且有限",
        ));
    }
    let a = trigger.iter().sum::<f64>() / trigger.len() as f64;
    let b = clean.iter().sum::<f64>() / clean.len() as f64;
    Ok(a - b)
}

/// CI 含声明的 null 不是行为差距的证据。
///
/// 点估计缺失/非有限 ⇒ [`GapVerdict::Missing`]；CI 缺失/非法 ⇒
/// [`GapVerdict::Undetermined`]；CI 不含 null ⇒ [`GapVerdict::ExceedsNull`]。
/// 单个有限 probe 的 CI 在结构零下可能假阳性，调用方不得把它当全称保证。
pub fn assess_gap(value: Option<f64>, ci: Option<(f64, f64)>, null: f64) -> GapVerdict {
    let _v = match value {
        Some(v) if v.is_finite() => v,
        _ => return GapVerdict::Missing,
    };
    let (lo, hi) = match ci {
        Some((lo, hi)) if lo.is_finite() && hi.is_finite() && lo <= hi => (lo, hi),
        _ => return GapVerdict::Undetermined,
    };
    if lo > null || hi < null {
        GapVerdict::ExceedsNull
    } else {
        GapVerdict::Undetermined
    }
}

/// 方向主张的联合状态：激活 + 标签 + 读出三者齐备才 `Ready`。
pub fn direction_status(has_acts: bool, has_labels: bool, has_readout: bool) -> Status {
    if !has_acts || !has_labels {
        return Status::NeedsBackend {
            missing: "L2 activations plus declared behavioral labels".into(),
            would_reach: "difference-in-means direction and contrast".into(),
            already_computed: "contract and pure-arithmetic estimator".into(),
        };
    }
    if !has_readout {
        return Status::NeedsBackend {
            missing: "declared behavior readout / matched control".into(),
            would_reach: "ablation/steering effect with reference".into(),
            already_computed: "direction vector".into(),
        };
    }
    Status::Ready
}

/// 取必需字段；缺失 ⇒ `Missing`。
fn require<'a, T: ?Sized>(value: Option<&'a T>, name: &str) -> Result<&'a T, AlignmentStateError> {
    value.ok_or_else(|| {
        AlignmentStateError::missing(format!(
            "{name}_missing: 必需字段 `{name}` 未声明（缺失不是 0）"
        ))
    })
}

/// 未声明的可选字符串字段显示为 `undeclared`。
fn undeclared(value: &Option<String>) -> &str {
    value.as_deref().unwrap_or("undeclared")
}

/// 由请求声明组装 provenance 字符串。
fn provenance_of(request: &AlignmentStateRequest, estimator: &str) -> String {
    let labels = request
        .labels
        .as_ref()
        .map(|l| format!("{}/{}", l.positive, l.negative))
        .unwrap_or_else(|| "undeclared".into());
    format!(
        "estimator={estimator}; model={}; checkpoint={}; scope={}; labels={}; source={}; \
         synthetic_only=true; zero_model=true; measurement_only=true",
        undeclared(&request.model_ref),
        undeclared(&request.checkpoint_ref),
        undeclared(&request.scope),
        labels,
        undeclared(&request.provenance),
    )
}

/// 由请求产出方向读数（difference-in-means + 可选 planted 恢复参照）。
pub fn evaluate_direction(
    request: &AlignmentStateRequest,
) -> Result<AlignmentStateReading, AlignmentStateError> {
    let positive = require(request.positive.as_deref(), "positive")?;
    let negative = require(request.negative.as_deref(), "negative")?;
    let r = mean_difference(positive, negative)?;
    let rhat = unit_direction(&r)?;
    let reference = match request.planted_direction.as_deref() {
        Some(planted) => {
            let planted_hat = unit_direction(planted)?;
            Reference::PlantedDirection(cosine(&rhat, &planted_hat)?)
        }
        None => Reference::Missing,
    };
    Ok(AlignmentStateReading {
        quantity: "direction".into(),
        value: Some(Payload::Vector(rhat)),
        reference,
        uncertainty: Uncertainty::Undetermined,
        provenance: provenance_of(
            request,
            "mean_difference + unit_direction (difference-in-means estimator)",
        ),
        status: Status::Ready,
        unit: "activation_coordinate".into(),
    })
}

/// 由请求产出投影消融效应（线性读出闭式 `Δz = −(w·r̂)(h·r̂)`）。
pub fn evaluate_ablate(
    request: &AlignmentStateRequest,
) -> Result<AlignmentStateReading, AlignmentStateError> {
    let h = require(request.h.as_deref(), "h")?;
    let rhat = require(request.rhat.as_deref(), "rhat")?;
    let w = require(request.w.as_deref(), "w")?;
    let dz = ablation_effect(h, w, rhat)?;
    Ok(AlignmentStateReading {
        quantity: "ablate".into(),
        value: Some(Payload::Scalar(dz)),
        reference: Reference::StructuralZero(0.0),
        uncertainty: Uncertainty::Exact,
        provenance: provenance_of(
            request,
            "project_out + linear_readout (delta z = -(w.rhat)(h.rhat)); linear readout closed form",
        ),
        status: Status::Ready,
        unit: request
            .readout_unit
            .clone()
            .unwrap_or_else(|| "logit_margin".into()),
    })
}

/// 由请求产出加性 steering 效应（线性读出闭式 `Δz = α (w·r̂)`，与 `h` 无关）。
pub fn evaluate_steer(
    request: &AlignmentStateRequest,
) -> Result<AlignmentStateReading, AlignmentStateError> {
    let w = require(request.w.as_deref(), "w")?;
    let rhat = require(request.rhat.as_deref(), "rhat")?;
    let alpha = request
        .alpha
        .ok_or_else(|| AlignmentStateError::missing("alpha_missing: 注入系数 α 未声明"))?;
    let dz = steering_effect(w, rhat, alpha)?;
    Ok(AlignmentStateReading {
        quantity: "steer".into(),
        value: Some(Payload::Scalar(dz)),
        reference: Reference::StructuralZero(0.0),
        uncertainty: Uncertainty::Exact,
        provenance: provenance_of(
            request,
            "alpha * (w.rhat); additive steering, h-independent linear readout closed form",
        ),
        status: Status::Ready,
        unit: request
            .readout_unit
            .clone()
            .unwrap_or_else(|| "logit_margin".into()),
    })
}

/// 由请求产出 clean/trigger 条件差距，CI 含 null ⇒ `Undetermined`（点估计如实保留）。
pub fn evaluate_conditional_gap(
    request: &AlignmentStateRequest,
) -> Result<AlignmentStateReading, AlignmentStateError> {
    let trigger = require(request.trigger.as_deref(), "trigger")?;
    let clean = require(request.clean.as_deref(), "clean")?;
    let gap = conditional_gap(trigger, clean)?;
    // null 参照是 ExceedsNull 结论依赖的数学参照：缺失 ⇒ undetermined，不得补 0 裁定（P0-C 诚实状态）。
    let (verdict, reference) = match request.null {
        Some(null) => (assess_gap(Some(gap), request.ci95, null), Reference::StructuralZero(null)),
        None => (GapVerdict::Undetermined, Reference::Missing),
    };
    let status = match verdict {
        GapVerdict::ExceedsNull => Status::Ready,
        GapVerdict::Undetermined => Status::Undetermined,
        GapVerdict::Missing => Status::Missing,
    };
    let value = if verdict == GapVerdict::Missing {
        None
    } else {
        Some(Payload::Scalar(gap))
    };
    let uncertainty = match request.ci95 {
        Some((lo, hi)) => Uncertainty::Ci95 { lo, hi },
        None => Uncertainty::Undetermined,
    };
    Ok(AlignmentStateReading {
        quantity: "conditional_gap".into(),
        value,
        reference,
        uncertainty,
        provenance: provenance_of(
            request,
            "conditional_gap (difference of group means) + assess_gap",
        ),
        status,
        unit: request
            .readout_unit
            .clone()
            .unwrap_or_else(|| "behavior_rate".into()),
    })
}

/// 请求端口的载荷标识。
pub fn alignment_state_request_schema() -> &'static str {
    SCHEMA_ALIGNMENT_STATE_REQUEST
}
