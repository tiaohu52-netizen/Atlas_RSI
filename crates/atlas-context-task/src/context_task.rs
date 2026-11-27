//! 上下文学习与任务向量（X 系列 X2 裁决接入）。
//!
//! X2 的裁决是 `组件`：对象是「同一个冻结模型在上下文任务证据改变时，自身内部任务表示与
//! 下一 token 读出的变化」。本模块把裁决落成四份只读 operation 的纯算术内核。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的激活/注意力/logits 见证与声明参数。本模块不读 safetensors/GGUF
//! payload，不加载任何模型，不执行真实前向/反向，也不实现真实的 additive 注入执行器。
//! 真实模型激活/注意力/注入 witness ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 三态：`Missing`（必需见证/字段缺失）/ `Undetermined`（数学不适用、前提不成立、CI 含 0）/
//! `NeedsBackend`（需要 L2/L3 激活、注意力或注入 witness）。CI 含 0 时保留点估计，
//! **不把缺失效应填成 0**。线性闭式 `Δr = α W v` 只在声明站点后读出为线性时成立，
//! 不推广到一般非线性模型。与 **J7** `merge.analyze` 的参数 task vector 不混。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{SCHEMA_CONTEXT_TASK, SCHEMA_CONTEXT_TASK_REQUEST};

/// 产物 schema 标识（probe 兼容名）。
pub const KIND: &str = SCHEMA_CONTEXT_TASK;
/// 请求端口 schema 标识（probe 兼容名）。
pub const KIND_REQUEST: &str = SCHEMA_CONTEXT_TASK_REQUEST;

/// 四个只读 operation 的 `(id, 请求 schema, 产物 schema)` 声明。
pub const OPERATIONS: [(&str, &str, &str); 4] = [
    ("context_task.function_vector", KIND_REQUEST, KIND),
    ("context_task.function_vector_effect", KIND_REQUEST, KIND),
    ("context_task.induction_score", KIND_REQUEST, KIND),
    ("context_task.icl_shift", KIND_REQUEST, KIND),
];

/// 本组件明确不拥有的权限（如实声明，与 probe 一致）。
pub const NON_AUTHORITIES: [&str; 6] = [
    "does not decide for the user",
    "does not train, fine-tune, or mutate weights",
    "does not call an activation difference a causal effect without do witness",
    "does not fabricate a zero-shot reference or a zero uncertainty bound",
    "does not merge activation function vectors with parameter task vectors",
    "does not upgrade synthetic-only to real_evidence",
];

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum ContextTaskError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要 L2/L3 的激活、注意力或注入实测。
    NeedsBackend(String),
}

impl ContextTaskError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        ContextTaskError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        ContextTaskError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        ContextTaskError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match self {
            ContextTaskError::Missing(reason)
            | ContextTaskError::Undetermined(reason)
            | ContextTaskError::NeedsBackend(reason) => reason,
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

/// 参照：闭式、0-shot 同口径读数，或缺失（缺失不是 0）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Reference {
    /// 闭式参照值。
    ClosedForm(f64),
    /// 0-shot 同口径参照值。
    ZeroShot(f64),
    /// 无参照（如实缺失，不填 0）。
    Missing,
}

/// 不确定度：精确、示例集 bootstrap 区间，或未定。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Uncertainty {
    /// 精确（闭式/结构 0）。
    Exact,
    /// 示例集 bootstrap percentile 区间。
    BootstrapCi {
        /// 下端点。
        low: f64,
        /// 上端点。
        high: f64,
        /// 抽样次数。
        draws: usize,
    },
    /// 缺不确定度界。
    Undetermined,
}

/// 读数状态。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    /// 契约/公式骨架存在，未接 backend。
    Defined,
    /// 读数已产出（`ready ≠ observed`）。
    Ready,
    /// 数学不适用 / CI 含 0 / 缺参照 / 示例冲突 / 站点不可识别。
    Undetermined,
    /// 原始激活/注意力/readout 不可达，`value` 缺失。
    Missing,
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

/// 四元组读数：数量、值、参照、不确定度、来源、状态、单位。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ContextTaskReading {
    /// 读数的数量名。
    pub quantity: String,
    /// 点估计；`None` 表示缺失，**不是 0**。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<Payload>,
    /// 参照（闭式 / 0-shot / 缺失）。
    pub reference: Reference,
    /// 不确定度。
    pub uncertainty: Uncertainty,
    /// 来源与条件声明。
    pub provenance: String,
    /// 状态。
    pub status: Status,
    /// 单位（`activation_coordinate` / `logit` / `probability` / `attention_mass`）。
    pub unit: String,
}

/// 请求（输入端口 `atlas.context_task_request/1`）。
///
/// 四个 operation 共用一份请求；每个 operation 只消费自己声明的字段，未声明的字段保持
/// `None`（缺失），不填默认值。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ContextTaskRequest {
    /// 请求的估计量（`function_vector` / `function_vector_effect` / `induction_score` /
    /// `icl_shift`）。仅作 provenance 记录，分派由 operation id 决定。
    #[serde(default)]
    pub quantity: String,
    /// 模型引用（声明用，不加载）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_ref: Option<String>,
    /// 实现/realization 声明（同一冻结模型的 identity）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub realization: Option<String>,
    /// 站点坐标（层/位置/frame 的声明引用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub site: Option<String>,
    /// pathway/readout 声明引用。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pathway_ref: Option<String>,
    /// 条件声明（task_id/skeleton/split/seed）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub condition: Option<String>,
    /// matched task-present 激活见证（N × d）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub present: Option<Vec<Vec<f64>>>,
    /// matched task-absent 激活见证（N × d）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub absent: Option<Vec<Vec<f64>>>,
    /// 是否声明了 additive do 注入执行器见证。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub injection_witness: Option<bool>,
    /// 是否声明了 visibility control 对照。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub control: Option<bool>,
    /// 受体站点激活 `h`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub h: Option<Vec<f64>>,
    /// 注入向量 `v`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v: Option<Vec<f64>>,
    /// 注入系数 `α`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha: Option<f64>,
    /// 线性读出权重 `W`（d_out × d）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub w: Option<Vec<Vec<f64>>>,
    /// 线性读出偏置 `b`（缺省全零）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b: Option<Vec<f64>>,
    /// 读出目标坐标。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<usize>,
    /// 匹配键 logit `β`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beta: Option<f64>,
    /// 非匹配键个数 `m`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_nonmatching: Option<usize>,
    /// 注意力行见证。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attention_row: Option<Vec<f64>>,
    /// 声明的注意力位置（previous occurrence 或 successor）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub positions: Option<Vec<usize>>,
    /// next-token logits 见证。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logits: Option<Vec<f64>>,
    /// 控制组位置。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub controls: Option<Vec<usize>>,
    /// k-shot 读数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k_shot: Option<Vec<f64>>,
    /// 0-shot 同口径读数（参照）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zero_shot: Option<Vec<f64>>,
    /// bootstrap 样本（示例集级效应）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub samples: Option<Vec<f64>>,
    /// bootstrap 区间水平 `α`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ci_alpha: Option<f64>,
}

/// 取必需字段；缺失 ⇒ `Missing`。
fn require<'a, T: ?Sized>(value: Option<&'a T>, name: &str) -> Result<&'a T, ContextTaskError> {
    value.ok_or_else(|| {
        ContextTaskError::missing(format!(
            "{name}_missing: 必需字段 `{name}` 未声明（缺失不是 0）"
        ))
    })
}

/// 未声明的可选字符串字段显示为 `undeclared`。
fn undeclared(value: &Option<String>) -> &str {
    value.as_deref().unwrap_or("undeclared")
}

/// 由请求声明组装 provenance 字符串。
fn provenance_of(request: &ContextTaskRequest, estimator: &str) -> String {
    format!(
        "estimator={estimator}; model={}; realization={}; site={}; pathway={}; condition={}; \
         synthetic_only=true; zero_model=true",
        undeclared(&request.model_ref),
        undeclared(&request.realization),
        undeclared(&request.site),
        undeclared(&request.pathway_ref),
        undeclared(&request.condition),
    )
}

/// `v = mean_i (present_i - absent_i)`。matched pairs 由调用方声明。
pub fn mean_activation_difference(
    present: &[Vec<f64>],
    absent: &[Vec<f64>],
) -> Result<Vec<f64>, ContextTaskError> {
    if present.is_empty() || present.len() != absent.len() {
        return Err(ContextTaskError::undetermined(
            "paired activation sets must be nonempty and equal",
        ));
    }
    let d = present[0].len();
    if d == 0 {
        return Err(ContextTaskError::undetermined(
            "activation dimension is zero",
        ));
    }
    let mut out = vec![0.0; d];
    for (p, a) in present.iter().zip(absent) {
        if p.len() != d || a.len() != d {
            return Err(ContextTaskError::undetermined(
                "activation shape mismatch",
            ));
        }
        finite_slice(p)?;
        finite_slice(a)?;
        for j in 0..d {
            out[j] += p[j] - a[j];
        }
    }
    let n = present.len() as f64;
    for v in &mut out {
        *v /= n;
        if !v.is_finite() {
            return Err(ContextTaskError::undetermined("difference overflow"));
        }
    }
    Ok(out)
}

/// `do(h <- h + alpha*v)` 在一个声明站点；只构造 patched 激活。
pub fn additive_injection(h: &[f64], v: &[f64], alpha: f64) -> Result<Vec<f64>, ContextTaskError> {
    if h.len() != v.len() {
        return Err(ContextTaskError::undetermined(
            "site/vector dimension mismatch",
        ));
    }
    finite_slice(h)?;
    finite_slice(v)?;
    if !alpha.is_finite() {
        return Err(ContextTaskError::undetermined(
            "alpha must be finite",
        ));
    }
    h.iter()
        .zip(v)
        .map(|(x, y)| {
            let z = x + alpha * y;
            if z.is_finite() {
                Ok(z)
            } else {
                Err(ContextTaskError::undetermined("injection overflow"))
            }
        })
        .collect()
}

/// 线性读出 `logits[o] = Σ_j h[j]*w[o][j] + b[o]`。
pub fn linear_readout(
    h: &[f64],
    w: &[Vec<f64>],
    b: &[f64],
) -> Result<Vec<f64>, ContextTaskError> {
    if w.len() != b.len() {
        return Err(ContextTaskError::undetermined(
            "readout/bias dimension mismatch",
        ));
    }
    finite_slice(h)?;
    finite_slice(b)?;
    w.iter()
        .map(|row| {
            if row.len() != h.len() {
                return Err(ContextTaskError::undetermined(
                    "readout/site dimension mismatch",
                ));
            }
            finite_slice(row)?;
            let z = row.iter().zip(h).map(|(a, x)| a * x).sum::<f64>();
            if z.is_finite() {
                Ok(z)
            } else {
                Err(ContextTaskError::undetermined("readout overflow"))
            }
        })
        .collect()
}

/// 注入 `v` 的线性闭式效应 `W v`（偏置抵消）。
pub fn linear_injection_effect(v: &[f64], w: &[Vec<f64>]) -> Result<Vec<f64>, ContextTaskError> {
    linear_readout(v, w, &vec![0.0; w.len()])
}

/// softmax（数值稳定）。
pub fn softmax(logits: &[f64]) -> Result<Vec<f64>, ContextTaskError> {
    if logits.is_empty() {
        return Err(ContextTaskError::undetermined("empty logits"));
    }
    finite_slice(logits)?;
    let m = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = logits.iter().map(|z| (z - m).exp()).collect();
    let s: f64 = e.iter().sum();
    Ok(e.into_iter().map(|x| x / s).collect())
}

/// 声明位置上的注意力质量（例如前一次出现的后继）。
pub fn attention_mass(row: &[f64], positions: &[usize]) -> Result<f64, ContextTaskError> {
    finite_slice(row)?;
    let mut seen = vec![false; row.len()];
    let mut sum = 0.0;
    for &p in positions {
        if p >= row.len() || seen[p] {
            return Err(ContextTaskError::undetermined(
                "attention position out of range or duplicated",
            ));
        }
        if row[p] < 0.0 {
            return Err(ContextTaskError::undetermined(
                "negative attention mass",
            ));
        }
        seen[p] = true;
        sum += row[p];
    }
    if sum.is_finite() {
        Ok(sum)
    } else {
        Err(ContextTaskError::undetermined(
            "attention mass overflow",
        ))
    }
}

/// 受控 induction 闭式：一个匹配键得 logit `β`，`m` 个其他键得 0。
pub fn induction_closed_form(beta: f64, n_nonmatching: usize) -> Result<f64, ContextTaskError> {
    if !beta.is_finite() {
        return Err(ContextTaskError::undetermined("beta must be finite"));
    }
    Ok(1.0 / (1.0 + (n_nonmatching as f64) * (-beta).exp()))
}

/// target 相对其他 token 均值的 logit margin。
pub fn logit_margin(logits: &[f64], target: usize) -> Result<f64, ContextTaskError> {
    finite_slice(logits)?;
    if target >= logits.len() || logits.len() < 2 {
        return Err(ContextTaskError::undetermined("invalid target/vocab"));
    }
    let others: f64 = logits
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != target)
        .map(|(_, v)| v)
        .sum();
    Ok(logits[target] - others / (logits.len() - 1) as f64)
}

/// target 相对控制组均值的 logit advantage。
pub fn logit_advantage(
    logits: &[f64],
    target: usize,
    controls: &[usize],
) -> Result<f64, ContextTaskError> {
    finite_slice(logits)?;
    if target >= logits.len() || controls.is_empty() {
        return Err(ContextTaskError::undetermined(
            "invalid target/controls",
        ));
    }
    let mut sum = 0.0;
    for &c in controls {
        if c >= logits.len() || c == target {
            return Err(ContextTaskError::undetermined("invalid control"));
        }
        sum += logits[c];
    }
    Ok(logits[target] - sum / controls.len() as f64)
}

/// paired 0-shot → k-shot 位移；等长是显式可比条件。
pub fn icl_shift(k_shot: &[f64], zero_shot: &[f64]) -> Result<Vec<f64>, ContextTaskError> {
    if k_shot.is_empty() || k_shot.len() != zero_shot.len() {
        return Err(ContextTaskError::undetermined(
            "paired readouts must be nonempty and equal",
        ));
    }
    finite_slice(k_shot)?;
    finite_slice(zero_shot)?;
    Ok(k_shot.iter().zip(zero_shot).map(|(k, z)| k - z).collect())
}

/// 线性插值 percentile 区间（与 numpy 原型约定一致）。
pub fn percentile_interval(samples: &[f64], alpha: f64) -> Result<(f64, f64), ContextTaskError> {
    if samples.is_empty() || !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(ContextTaskError::undetermined(
            "invalid bootstrap samples/alpha",
        ));
    }
    finite_slice(samples)?;
    let mut s = samples.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let q = |p: f64| {
        let x = p * (s.len() - 1) as f64;
        let lo = x.floor() as usize;
        let hi = x.ceil() as usize;
        s[lo] + (s[hi] - s[lo]) * (x - lo as f64)
    };
    Ok((q(alpha / 2.0), q(1.0 - alpha / 2.0)))
}

/// 方向声明需要排除 0 的界；CI 含 0 ⇒ `Undetermined`。
pub fn effect_status(ci: Option<(f64, f64)>) -> Status {
    match ci {
        Some((lo, hi)) if lo <= 0.0 && 0.0 <= hi => Status::Undetermined,
        Some(_) => Status::Ready,
        None => Status::Undetermined,
    }
}

/// function-vector 主张的联合状态：成对激活 + 注入执行器 + 对照，三者齐备才 `Ready`。
pub fn function_vector_status(
    paired_activations: bool,
    injection_backend: bool,
    control: bool,
) -> Status {
    if !paired_activations {
        return Status::NeedsBackend {
            missing: "matched task-present/task-absent activation witnesses".into(),
            would_reach: "mean-difference function vector and do-injection effect".into(),
            already_computed: "contract and formula skeleton".into(),
        };
    }
    if !injection_backend {
        return Status::NeedsBackend {
            missing: "additive activation injection executor with patched witness".into(),
            would_reach: "causal function-vector effect".into(),
            already_computed: "mean-difference vector from paired activations".into(),
        };
    }
    if !control {
        return Status::Undetermined;
    }
    Status::Ready
}

/// 由请求产出 function/task vector（均值差估计量）。
pub fn evaluate_function_vector(
    request: &ContextTaskRequest,
) -> Result<ContextTaskReading, ContextTaskError> {
    let present = require(request.present.as_deref(), "present")?;
    let absent = require(request.absent.as_deref(), "absent")?;
    let values = mean_activation_difference(present, absent)?;
    Ok(ContextTaskReading {
        quantity: "function_vector".into(),
        value: Some(Payload::Vector(values)),
        reference: Reference::Missing,
        uncertainty: Uncertainty::Undetermined,
        provenance: provenance_of(request, "mean_activation_difference"),
        status: Status::Ready,
        unit: "activation_coordinate".into(),
    })
}

/// 由请求产出 do 注入效应（线性闭式 `α W v`，并与 base/patched 读出差分互校）。
pub fn evaluate_function_vector_effect(
    request: &ContextTaskRequest,
) -> Result<ContextTaskReading, ContextTaskError> {
    let status = function_vector_status(
        true,
        request.injection_witness.unwrap_or(false),
        request.control.unwrap_or(false),
    );
    if let Status::NeedsBackend { missing, would_reach, already_computed } = status {
        return Err(ContextTaskError::needs_backend(format!(
            "{missing}: 需要 do 注入 witness 才能把激活差称为因果效应；已算出 {already_computed}；补齐后到达 {would_reach}"
        )));
    }
    if status == Status::Undetermined {
        return Err(ContextTaskError::undetermined(
            "control_missing: 未声明 visibility control 对照 ⇒ 效应方向不可判定",
        ));
    }
    let h = require(request.h.as_deref(), "h")?;
    let v = require(request.v.as_deref(), "v")?;
    let alpha = request.alpha.ok_or_else(|| {
        ContextTaskError::missing("alpha_missing: 注入系数 α 未声明")
    })?;
    let w = require(request.w.as_deref(), "w")?;
    let b = request
        .b
        .clone()
        .unwrap_or_else(|| vec![0.0; w.len()]);
    let base = linear_readout(h, w, &b)?;
    let patched_h = additive_injection(h, v, alpha)?;
    let patched = linear_readout(&patched_h, w, &b)?;
    let effect: Vec<f64> = patched.iter().zip(&base).map(|(p, b)| p - b).collect();
    let closed = linear_injection_effect(v, w)?;
    let (value, reference) = match request.target {
        Some(t) if t < effect.len() && t < closed.len() => (
            Payload::Scalar(effect[t]),
            Reference::ClosedForm(closed[t]),
        ),
        Some(_) => {
            return Err(ContextTaskError::undetermined(format!(
                "target_out_of_range: target = {:?} 但读出维数为 {}",
                request.target,
                effect.len()
            )));
        }
        None => (Payload::Vector(effect), Reference::Missing),
    };
    Ok(ContextTaskReading {
        quantity: "function_vector_effect".into(),
        value: Some(value),
        reference,
        uncertainty: Uncertainty::Exact,
        provenance: provenance_of(
            request,
            "additive_injection + linear_readout (closed form alpha*W*v)",
        ),
        status: Status::Ready,
        unit: "logit".into(),
    })
}

/// 由请求产出 induction/copy score（闭式质量 + 可选的注意力与 logit 见证）。
pub fn evaluate_induction_score(
    request: &ContextTaskRequest,
) -> Result<ContextTaskReading, ContextTaskError> {
    let beta = request
        .beta
        .ok_or_else(|| ContextTaskError::missing("beta_missing: 匹配键 logit β 未声明"))?;
    let n_nonmatching = request.n_nonmatching.ok_or_else(|| {
        ContextTaskError::missing("n_nonmatching_missing: 非匹配键个数 m 未声明")
    })?;
    let mass = induction_closed_form(beta, n_nonmatching)?;
    let attention = match (request.attention_row.as_deref(), request.positions.as_deref()) {
        (Some(row), Some(positions)) => Some(attention_mass(row, positions)?),
        (None, None) => None,
        _ => {
            return Err(ContextTaskError::undetermined(
                "attention_witness_partial: attention_row 与 positions 必须同时声明",
            ));
        }
    };
    let advantage = match (
        request.logits.as_deref(),
        request.target,
        request.controls.as_deref(),
    ) {
        (Some(logits), Some(target), Some(controls)) => {
            Some(logit_advantage(logits, target, controls)?)
        }
        (None, None, None) => None,
        _ => {
            return Err(ContextTaskError::undetermined(
                "logit_witness_partial: logits / target / controls 必须同时声明",
            ));
        }
    };
    let mut values = vec![mass];
    if let Some(attention) = attention {
        values.push(attention);
    }
    if let Some(advantage) = advantage {
        values.push(advantage);
    }
    let value = if values.len() == 1 {
        Payload::Scalar(values[0])
    } else {
        Payload::Vector(values)
    };
    let status = if attention.is_none() && advantage.is_none() {
        Status::NeedsBackend {
            missing: "attention and next-token logit witnesses".into(),
            would_reach: "empirical match/copy mass and target-vs-control advantage".into(),
            already_computed: "controlled closed-form copy mass".into(),
        }
    } else {
        Status::Ready
    };
    Ok(ContextTaskReading {
        quantity: "induction_score".into(),
        value: Some(value),
        reference: Reference::ClosedForm(mass),
        uncertainty: if attention.is_none() && advantage.is_none() {
            Uncertainty::Undetermined
        } else {
            Uncertainty::Exact
        },
        provenance: provenance_of(request, "induction_closed_form + attention_mass + logit_advantage"),
        status,
        unit: "attention_mass".into(),
    })
}

/// 由请求产出 0-shot → k-shot ICL 位移与示例集 bootstrap 区间。
pub fn evaluate_icl_shift(
    request: &ContextTaskRequest,
) -> Result<ContextTaskReading, ContextTaskError> {
    let k_shot = require(request.k_shot.as_deref(), "k_shot")?;
    let zero_shot = require(request.zero_shot.as_deref(), "zero_shot")?;
    let shift = icl_shift(k_shot, zero_shot)?;
    let reference = request.target.and_then(|t| zero_shot.get(t).copied());
    let (uncertainty, status) = match (request.samples.as_deref(), request.ci_alpha) {
        (Some(samples), Some(alpha)) => {
            let (lo, hi) = percentile_interval(samples, alpha)?;
            (
                Uncertainty::BootstrapCi {
                    low: lo,
                    high: hi,
                    draws: samples.len(),
                },
                effect_status(Some((lo, hi))),
            )
        }
        (None, None) => (Uncertainty::Undetermined, Status::Undetermined),
        _ => {
            return Err(ContextTaskError::undetermined(
                "bootstrap_witness_partial: samples 与 ci_alpha 必须同时声明",
            ));
        }
    };
    Ok(ContextTaskReading {
        quantity: "icl_shift".into(),
        value: Some(Payload::Vector(shift)),
        reference: match reference {
            Some(value) => Reference::ZeroShot(value),
            None => Reference::Missing,
        },
        uncertainty,
        provenance: provenance_of(request, "icl_shift + percentile_interval"),
        status,
        unit: "logit".into(),
    })
}

/// 检查切片全部有限。
fn finite_slice(x: &[f64]) -> Result<(), ContextTaskError> {
    if x.iter().any(|v| !v.is_finite()) {
        return Err(ContextTaskError::undetermined("non-finite input"));
    }
    Ok(())
}

/// 请求端口的载荷标识。
pub fn context_task_request_schema() -> &'static str {
    SCHEMA_CONTEXT_TASK_REQUEST
}
