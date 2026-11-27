//! MoE 路由负载分布与容量算术（K 系列 K69 裁决接入）。
//!
//! K69 的裁决是 `边`：对象是「由显式 router logits（KA0）经 top-k 组合 → 每专家负载向量 →
//! 容量—丢弃曲线 / 最小零丢弃容量 / iid-null 参照 / aux-loss」这组闭式函数。
//! 本模块把裁决落成：
//!
//! - 一组**纯函数**：[`top_k_loads`]（top-k 组合）、[`load_stats`]（熵 / CV / 死专家）、
//!   [`capacity`] / [`drop_rate`] / [`min_zero_drop_capacity`]（容量算术）、
//!   [`null_cv`] / [`null_dead_expectation`] / [`null_drop_expectation`]（iid-null 参照）、
//!   [`aux_loss`]（Switch 型 aux-loss 精确值）与 [`token_level_drop_rate`]；
//! - 一个**读数为数据**的 [`MoeLoad`] 产物，含 `routestat_projection`
//!   （可**逐字段**喂进既有 `routestat.report`，无需适配层）；
//! - 三态 [`MoeError`]。
//!
//! # 零模型、零 payload
//!
//! 输入是**已给定**的显式 router logits 矩阵、显式负载向量或显式 `(T,E,k,c)` 声明。
//! 本模块不读 safetensors/GGUF payload，不加载任何模型，不执行前向。
//! 真实模型的 router logits ⇒ `needs_backend`（缺 L2 前向）。
//!
//! # 诚实边界（两条负结果）
//!
//! 1. **`token 级丢弃率不能由负载向量确定`**：负载向量只决定**分配级**丢弃
//!   （[`drop_rate`]）；token 级丢弃依赖联合选择矩阵，只有负载向量时
//!   ⇒ `undetermined(token_level_drop_underdetermined)`。要算它必须给出
//!   [`MoeRequest::selections`]。
//! 2. **`α·k` 不是 aux-loss 的下界**：它只是**均匀路由的参照值**。存在合法
//!   `(R,k)` 使 `Σ_e f_e·P_e < k/E`（kernel.md 定理 4.4），故本模块只报精确值与
//!   均匀参照，**不报下界**。
//!
//! # 公式单一实现（P0-B）
//!
//! 可登记的闭式读数经 `atlas_compute::exec` 公共执行切片取值，失败如实 `undetermined`，
//! **不回退手写算式**；provenance 记 `evaluator = atlas_formula` 与逐量
//! `formula_bindings`。绑定表：
//!
//! - 负载占比 → `moe_load_share`；熵 → `moe_entropy_nats` / `moe_entropy_norm`；
//!   有效专家数 → `moe_effective_experts`；死专家 → `moe_dead_experts` /
//!   `moe_dead_fraction`；CV → `moe_load_cv_clamped`（完整登记定义
//!   `sqrt(max(0, E·Σq²−1))`，含浮点护栏；`moe_load_cv` 是精确算术严格形式）；
//!   最大/最小占比 → `moe_max_share` / `moe_min_share`（按登记公式以
//!   `sum(loads)` 归一，count 负载下 Σ_e L_e = T·k，与 total 相同）；
//! - 最大负载比 → `moe_max_load_ratio`；最小零丢弃容量 → `moe_min_zero_drop_capacity`；
//!   实容量 → `moe_capacity_per_expert`；丢弃分配数 → `moe_dropped_assignments`；
//!   分配级丢弃率 → `moe_drop_rate_total`（T·k 显式进入公式）；
//! - iid-null：`moe_null_cv` / `moe_null_dead_expectation`（exp∘log 形式）/
//!   `moe_null_drop_expectation`（外层换算）；均匀 aux 参照 → `moe_aux_uniform_reference`。
//!
//! **未登记项（唯一实现在 Rust，不冒充已登记）**：
//!
//! - [`top_k_loads`]：逐 token argmax 选择（组合算术，需要逐行排序）；
//! - `binomial_expectation_excess`：二项 PMF 对数空间递推循环（语言无循环）；
//! - [`aux_loss`]：逐 token 概率平均（矩阵算术）；`softmax_rows` 同；
//! - [`token_level_drop_rate`]：联合选择矩阵上的组合计数（只有负载向量时不可识别）；
//! - `per_expert_floor` / `global_floor` 容量约定：需要 `floor` 内核，公式语言没有；
//! - `n_tokens * top_k`、`balanced = T·k/E` 等整数/形状算术；
//! - 域分支：`E = 1` 时 `ln_e := 1` 的归一化熵约定、`k ≥ E` 时死专家期望精确 0、
//!   以及全部输入域校验（缺失 / 越界 / 非有限 ⇒ `missing` / `undetermined`）。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_MOE_LOAD, SCHEMA_MOE_LOAD_REQUEST};

/// 公共执行切片是闭式算术的唯一实现：失败如实报 undetermined，不回退手写算式。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, MoeError> {
    atlas_compute::eval_scalar(name, args).map_err(MoeError::from)
}

/// 数组量公式经公共执行切片取值，返回秩 1 数组。
fn eval_vector(name: &str, args: &[atlas_formula::Value]) -> Result<Vec<f64>, MoeError> {
    atlas_compute::eval_vector(name, args).map_err(MoeError::from)
}

/// 熵公式 `clamp` 下限的显式口径参数（公式以 `floor` 为 argument，不是实现私货）：
/// `q_e = 0` 的项由 clamp 归零；取值与 `atlas-formula/tests/moe.rs` 及本 crate
/// 一致性测试钉住的值一致。
const ENTROPY_FLOOR: f64 = 1e-300;

/// 求值失败：三态，携带原因（禁止项 5 的代码级落实）。
#[derive(Debug, Clone, PartialEq)]
pub enum MoeError {
    /// 必需输入缺失（缺哪个字段、谁能生产）。
    Missing(String),
    /// 数学不适用 / 输入非法（哪个前提不成立，已算出的部分保留）。
    Undetermined(String),
    /// 需要 L2 前向的 router logits。
    NeedsBackend(String),
}

impl From<atlas_compute::ExecFailure> for MoeError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        MoeError::Undetermined(failure.reason().to_string())
    }
}

impl MoeError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        MoeError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        MoeError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        MoeError::NeedsBackend(reason.into())
    }
    /// 原因字符串（供 adapter 写进 issue）。
    pub fn reason(&self) -> &str {
        match self {
            MoeError::Missing(reason)
            | MoeError::Undetermined(reason)
            | MoeError::NeedsBackend(reason) => reason,
        }
    }
}

/// 容量约定（**必须显式声明，不得默认**）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CapacityConvention {
    /// `C(c) = c·T·k/E`（实数，理论分析主口径）。
    PerExpertReal,
    /// `C(c) = ⌊c·T·k/E⌋`（工程惯例，GShard / Switch）。
    PerExpertFloor,
    /// `C(c) = ⌊c·T·k⌋`（全局共享容量桶）。
    GlobalFloor,
}

impl CapacityConvention {
    /// 解析声明值；未知 ⇒ `None`（调用方据此报 `missing` / `undetermined`）。
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "per_expert_real" => Some(Self::PerExpertReal),
            "per_expert_floor" => Some(Self::PerExpertFloor),
            "global_floor" => Some(Self::GlobalFloor),
            _ => None,
        }
    }
}

/// 负载加权方式（**必须显式声明，不得默认**）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LoadWeighting {
    /// 每个 token 对选中的专家计 1（`L_e = Σ_i 1[e ∈ S_i]`）。
    Count,
    /// 按 gate 概率加权（需要 router 概率，直方图与 `count` 不同）。
    GateWeight,
}

impl LoadWeighting {
    /// 解析声明值。
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "count" => Some(Self::Count),
            "gate_weight" => Some(Self::GateWeight),
            _ => None,
        }
    }
}

/// 负载统计（`q_e = L_e/(T·k)` 基础上的读数）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LoadStats {
    /// 负载占比 `q_e`。
    pub shares: Vec<f64>,
    /// 使用熵 `H = −Σ q_e ln q_e`（nat）。
    pub entropy_nats: f64,
    /// 归一化熵 `H / ln E`。
    pub entropy_norm: f64,
    /// 有效专家数 `exp(H)`。
    pub effective_experts: f64,
    /// 死专家数 `#{e : L_e = 0}`。
    pub dead_experts: u32,
    /// 死专家占比。
    pub dead_fraction: f64,
    /// `CV = sqrt(max(0, E·Σ q_e² − 1))`（与 routestat `load_cv` 同公式）。
    pub load_cv: f64,
    /// 最大占比。
    pub max_share: f64,
    /// 最小占比。
    pub min_share: f64,
}

/// 证书请求（输入端口 `atlas.moe_load_request/1`）。
///
/// 每个字段都是显式输入；`None` 表示缺失并被如实报告，绝不用默认值顶替。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MoeRequest {
    /// 显式 router logits 矩阵 `R ∈ R^{T×E}`（行 = token，列 = 专家）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logits: Option<Vec<Vec<f64>>>,
    /// 显式负载直方图 `L ∈ N^E`；与 `logits` 同时给出时须一致。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loads: Option<Vec<f64>>,
    /// 显式 token→专家下标集合（token 级丢弃率用；只有负载向量时该率不可识别）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selections: Option<Vec<Vec<u32>>>,
    /// 专家数 `E`；缺 `logits` 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_experts: Option<u32>,
    /// token 数 `T`；缺 `logits` 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_tokens: Option<u32>,
    /// top-k；`> E` ⇒ `undetermined`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    /// 容量因子 `c`；`≤ 0` ⇒ `undetermined`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capacity_factor: Option<f64>,
    /// 容量约定（`per_expert_real` / `per_expert_floor` / `global_floor`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capacity_convention: Option<String>,
    /// 负载加权方式（`count` / `gate_weight`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_weighting: Option<String>,
    /// aux-loss 系数 `α`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha: Option<f64>,
    /// 层号（供 routestat 投影）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer: Option<u32>,
    /// 模型 / 实验对象（供 routestat 投影）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// run 名（供 routestat 投影）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<String>,
    /// 实例化目标：`declared`（默认）或 `real_weights`（真实权重矩阵，需 L2 logits）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
}

/// MoE 负载读数（产物 `atlas.moe_load/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MoeLoad {
    /// 产物 schema 标识。
    pub schema: String,
    /// 层号。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer: Option<u32>,
    /// 专家数。
    pub n_experts: u32,
    /// token 数。
    pub n_tokens: u32,
    /// top-k。
    pub top_k: u32,
    /// 负载向量 `L_e`。
    pub loads: Vec<f64>,
    /// 负载占比 `q_e`。
    pub shares: Vec<f64>,
    /// 使用熵（nat）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entropy_nats: Option<f64>,
    /// 归一化熵。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entropy_norm: Option<f64>,
    /// 有效专家数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_experts: Option<f64>,
    /// 死专家数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dead_experts: Option<u32>,
    /// 死专家占比。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dead_fraction: Option<f64>,
    /// 负载 CV。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_cv: Option<f64>,
    /// 最大占比。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_share: Option<f64>,
    /// 最小占比。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_share: Option<f64>,
    /// 最大负载相对均衡负载的比值 `max L / (T·k/E)`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_load_ratio: Option<f64>,
    /// 最小零丢弃容量因子 `E·max L/(T·k)`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_zero_drop_capacity: Option<f64>,
    /// 每专家容量 `C(c)`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capacity: Option<f64>,
    /// 丢弃的分配数 `D(c)`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dropped_assignments: Option<f64>,
    /// 分配级丢弃率 `D(c)/(T·k)`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drop_rate: Option<f64>,
    /// iid-null 参照 `CV_null = sqrt((E−k)/(T·k))`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub null_cv: Option<f64>,
    /// iid-null 参照 `E[dead] = E·(1−k/E)^T`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub null_dead_expectation: Option<f64>,
    /// iid-null 参照 `E[δ(c)]`（精确二项有限和）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub null_drop_expectation: Option<f64>,
    /// Switch 型 aux-loss 精确值。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aux_loss: Option<f64>,
    /// 均匀路由参照 `α·k`（**不是下界**）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aux_loss_uniform_reference: Option<f64>,
    /// token 级丢弃率（需 `selections`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_level_drop_rate: Option<f64>,
    /// token 级丢弃率的不可识别原因（负结果，不影响整体 `status`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_level_drop_reason: Option<String>,
    /// routestat 投影（可直接喂进 `routestat.report`）。
    pub routestat_projection: Value,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 公式 id + 输入来源（恒不写「来自模型测量」）。
    pub provenance: Value,
}

/// 证书请求端口的载荷标识。
pub fn moe_load_request_schema() -> &'static str {
    SCHEMA_MOE_LOAD_REQUEST
}

/// top-k 负载：每行取最大的 `k` 个分量，按**指标升序**打破并列（确定性，不随机）。
pub fn top_k_loads(logits: &[Vec<f64>], k: usize) -> Result<Vec<f64>, MoeError> {
    if logits.is_empty() {
        return Err(MoeError::missing("logits: 空矩阵"));
    }
    let n_experts = logits[0].len();
    if n_experts == 0 {
        return Err(MoeError::undetermined("n_experts_zero: 专家数为 0"));
    }
    if k == 0 || k > n_experts {
        return Err(MoeError::undetermined(format!(
            "top_k_exceeds_experts: k={k} 不在 [1,{n_experts}]"
        )));
    }
    let mut loads = vec![0.0f64; n_experts];
    let mut order: Vec<usize> = (0..n_experts).collect();
    for row in logits {
        if row.len() != n_experts {
            return Err(MoeError::undetermined(format!(
                "ragged_logits: 某行宽度 {} ≠ {n_experts}",
                row.len()
            )));
        }
        order.sort_by(|&a, &b| {
            row[b]
                .partial_cmp(&row[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        for &index in order.iter().take(k) {
            loads[index] += 1.0;
        }
    }
    Ok(loads)
}

/// 由负载向量与总分配数算负载统计。
///
/// 全部闭式读数经公式求值器取值（公式单一实现，绑定表见模块文档）；
/// 输入域校验（长度、`E = 0`、`T·k ≤ 0`）仍由本 crate 产出 `undetermined`。
pub fn load_stats(
    loads: &[f64],
    n_experts: usize,
    total_assignments: f64,
) -> Result<LoadStats, MoeError> {
    if loads.len() != n_experts {
        return Err(MoeError::undetermined(format!(
            "loads_length_mismatch: loads 长度 {} ≠ n_experts {n_experts}",
            loads.len()
        )));
    }
    if n_experts == 0 {
        return Err(MoeError::undetermined("n_experts_zero: 专家数为 0"));
    }
    if total_assignments <= 0.0 {
        return Err(MoeError::undetermined("total_assignments_zero: T·k ≤ 0"));
    }
    let e = n_experts as f64;
    let shares = eval_vector(
        "moe_load_share",
        &[
            atlas_formula::Value::Vector(loads.to_vec()),
            atlas_formula::Value::Scalar(total_assignments),
        ],
    )?;
    let entropy_nats = eval_scalar(
        "moe_entropy_nats",
        &[
            atlas_formula::Value::Vector(shares.clone()),
            atlas_formula::Value::Scalar(ENTROPY_FLOOR),
        ],
    )?;
    // E = 1 的域约定：ln E = 0 使 H/ln E 无定义，本 crate 约定 ln_e := 1 ⇒ H_norm = H。
    // 这是域分支不是第二份算式；E > 1 一律经公式取值。
    let entropy_norm = if n_experts > 1 {
        eval_scalar(
            "moe_entropy_norm",
            &[
                atlas_formula::Value::Vector(shares.clone()),
                atlas_formula::Value::Scalar(e),
                atlas_formula::Value::Scalar(ENTROPY_FLOOR),
            ],
        )?
    } else {
        entropy_nats
    };
    let effective_experts = eval_scalar(
        "moe_effective_experts",
        &[
            atlas_formula::Value::Vector(shares.clone()),
            atlas_formula::Value::Scalar(ENTROPY_FLOOR),
        ],
    )?;
    let dead = eval_scalar(
        "moe_dead_experts",
        &[atlas_formula::Value::Vector(loads.to_vec())],
    )?;
    // 整数端口校验：计数读数必须有限、非负、整值（端口校验，不是第二份算式）。
    if !dead.is_finite() || dead < 0.0 || dead.fract() != 0.0 || dead > u32::MAX as f64 {
        return Err(MoeError::undetermined(format!(
            "formula_moe_dead_experts_not_count: 死专家数必须有限非负整值，得到 {dead}"
        )));
    }
    let dead_fraction = eval_scalar(
        "moe_dead_fraction",
        &[atlas_formula::Value::Vector(loads.to_vec())],
    )?;
    let load_cv = eval_scalar(
        "moe_load_cv_clamped",
        &[
            atlas_formula::Value::Vector(shares.clone()),
            atlas_formula::Value::Scalar(e),
        ],
    )?;
    let max_share = eval_scalar(
        "moe_max_share",
        &[atlas_formula::Value::Vector(loads.to_vec())],
    )?;
    let min_share = eval_scalar(
        "moe_min_share",
        &[atlas_formula::Value::Vector(loads.to_vec())],
    )?;
    Ok(LoadStats {
        shares,
        entropy_nats,
        entropy_norm,
        effective_experts,
        dead_experts: dead as u32,
        dead_fraction,
        load_cv,
        max_share,
        min_share,
    })
}

/// 每专家容量 `C(c)`（口径由 [`CapacityConvention`] 决定）。
///
/// 实容量口径经公式 `moe_capacity_per_expert` 取值；两个 floor 口径
/// （`per_expert_floor` / `global_floor`）需要 `floor` 内核，公式语言没有，
/// 留在 Rust（模块文档具名的未登记项，不冒充已登记）。
pub fn capacity(
    c: f64,
    convention: CapacityConvention,
    n_tokens: f64,
    top_k: f64,
    n_experts: f64,
) -> Result<f64, MoeError> {
    if !c.is_finite() || !n_tokens.is_finite() || !top_k.is_finite() || !n_experts.is_finite() {
        return Err(MoeError::undetermined(format!(
            "capacity_invalid: c={c}、T={n_tokens}、k={top_k}、E={n_experts} 必须有限"
        )));
    }
    if n_experts <= 0.0 {
        return Err(MoeError::undetermined("capacity_undefined: E ≤ 0"));
    }
    match convention {
        CapacityConvention::PerExpertReal => eval_scalar(
            "moe_capacity_per_expert",
            &[
                atlas_formula::Value::Scalar(c),
                atlas_formula::Value::Scalar(n_tokens),
                atlas_formula::Value::Scalar(top_k),
                atlas_formula::Value::Scalar(n_experts),
            ],
        ),
        // floor 不在公式语言里：这两条口径是 Rust 唯一实现（未登记项）。
        CapacityConvention::PerExpertFloor => Ok((c * n_tokens * top_k / n_experts).floor()),
        CapacityConvention::GlobalFloor => Ok((c * n_tokens * top_k).floor()),
    }
}

/// 丢弃的分配数 `D(c) = Σ_e max(0, L_e − C(c))`：数学定义唯一来源是公式
/// `moe_dropped_assignments`（均匀容量数组是逐专家容量的特例），生产路径经求值器取值。
pub fn dropped_assignments(loads: &[f64], capacity: f64) -> Result<f64, MoeError> {
    eval_scalar(
        "moe_dropped_assignments",
        &[
            atlas_formula::Value::Vector(loads.to_vec()),
            atlas_formula::Value::Vector(vec![capacity; loads.len()]),
        ],
    )
}

/// 分配级丢弃率 `δ(c) = D(c)/(T·k)`：数学定义唯一来源是公式 `moe_drop_rate_total`
/// （总分配数 T·k 显式进入公式），生产路径经求值器取值。
pub fn drop_rate(
    loads: &[f64],
    c: f64,
    convention: CapacityConvention,
    n_tokens: f64,
    top_k: f64,
    n_experts: f64,
) -> Result<f64, MoeError> {
    let total = n_tokens * top_k;
    if !(total > 0.0) {
        return Err(MoeError::undetermined("drop_rate_undefined: T·k ≤ 0"));
    }
    let capacity = capacity(c, convention, n_tokens, top_k, n_experts)?;
    eval_scalar(
        "moe_drop_rate_total",
        &[
            atlas_formula::Value::Vector(loads.to_vec()),
            atlas_formula::Value::Vector(vec![capacity; loads.len()]),
            atlas_formula::Value::Scalar(total),
        ],
    )
}

/// 最小零丢弃容量因子 `c* = E·max_e L_e/(T·k)`（实容量口径，精确）：数学定义唯一
/// 来源是公式 `moe_min_zero_drop_capacity`，生产路径经求值器取值；`balanced = T·k/E`
/// 是形状算术，留在 Rust。
pub fn min_zero_drop_capacity(
    loads: &[f64],
    n_tokens: f64,
    top_k: f64,
    n_experts: f64,
) -> Result<f64, MoeError> {
    if !n_tokens.is_finite() || !top_k.is_finite() || !n_experts.is_finite() {
        return Err(MoeError::undetermined(format!(
            "min_zero_drop_invalid: T={n_tokens}、k={top_k}、E={n_experts} 必须有限"
        )));
    }
    if n_experts <= 0.0 || n_tokens * top_k <= 0.0 {
        return Err(MoeError::undetermined(
            "min_zero_drop_undefined: 需要 E > 0 且 T·k > 0",
        ));
    }
    let balanced = n_tokens * top_k / n_experts;
    eval_scalar(
        "moe_min_zero_drop_capacity",
        &[
            atlas_formula::Value::Vector(loads.to_vec()),
            atlas_formula::Value::Scalar(balanced),
        ],
    )
}

/// iid-null 参照 `CV_null = sqrt((E−k)/(T·k))`（精确恒等式对**平方**成立）：
/// 数学定义唯一来源是公式 `moe_null_cv`，生产路径经求值器取值；域校验留在本 crate。
pub fn null_cv(n_experts: f64, top_k: f64, n_tokens: f64) -> Result<f64, MoeError> {
    let denominator = n_tokens * top_k;
    if denominator <= 0.0 {
        return Err(MoeError::undetermined("null_cv_undefined: T·k ≤ 0"));
    }
    if top_k > n_experts {
        return Err(MoeError::undetermined(format!(
            "null_cv_undefined: E−k < 0（k={top_k} > E={n_experts}）"
        )));
    }
    eval_scalar(
        "moe_null_cv",
        &[
            atlas_formula::Value::Scalar(n_experts),
            atlas_formula::Value::Scalar(top_k),
            atlas_formula::Value::Scalar(n_tokens),
        ],
    )
}

/// iid-null 参照 `E[dead] = E·(1−k/E)^T`：数学定义唯一来源是公式
/// `moe_null_dead_expectation`（exp∘log 形式防下溢），生产路径经求值器取值。
/// `k ≥ E` 的域边界：每个专家都被每个 token 选中，死专家期望精确为 0
/// （ln 0 不在公式定义域），由本 crate 的域分支给出，不是第二份算式。
pub fn null_dead_expectation(n_experts: f64, top_k: f64, n_tokens: f64) -> Result<f64, MoeError> {
    if n_experts <= 0.0 {
        return Err(MoeError::undetermined("null_dead_undefined: E ≤ 0"));
    }
    if top_k >= n_experts {
        return Ok(0.0);
    }
    eval_scalar(
        "moe_null_dead_expectation",
        &[
            atlas_formula::Value::Scalar(n_experts),
            atlas_formula::Value::Scalar(top_k),
            atlas_formula::Value::Scalar(n_tokens),
        ],
    )
}

/// iid-null 参照 `E[δ(c)] = (E/(T·k))·E[max(0, L − C)]`，`L ~ Bin(T, k/E)`。
///
/// 外层标量换算的唯一来源是公式 `moe_null_drop_expectation`，经求值器取值；
/// 二项有限和 `E[max(0, L − C)]` 需要循环与对数空间递推，公式语言无循环，
/// `binomial_expectation_excess` 是 Rust 唯一实现（模块文档具名的未登记项）。
pub fn null_drop_expectation(
    n_experts: f64,
    top_k: f64,
    n_tokens: u32,
    c: f64,
    convention: CapacityConvention,
) -> Result<f64, MoeError> {
    if n_tokens > 100_000 {
        return Err(MoeError::undetermined(format!(
            "binomial_sum_too_large: T={n_tokens} > 100000 ⇒ 精确有限和超出本线自限"
        )));
    }
    let total = n_tokens as f64 * top_k;
    if !(total > 0.0) {
        return Err(MoeError::undetermined("null_drop_undefined: T·k ≤ 0"));
    }
    let capacity = capacity(c, convention, n_tokens as f64, top_k, n_experts)?;
    let excess = binomial_expectation_excess(n_tokens, top_k / n_experts, capacity)?;
    eval_scalar(
        "moe_null_drop_expectation",
        &[
            atlas_formula::Value::Scalar(n_experts),
            atlas_formula::Value::Scalar(total),
            atlas_formula::Value::Scalar(excess),
        ],
    )
}

/// `E[max(0, L − C)]`，`L ~ Bin(T, p)`，用对数空间递推算精确有限和。
fn binomial_expectation_excess(
    t: u32,
    p: f64,
    capacity: f64,
) -> Result<f64, MoeError> {
    if !(0.0..=1.0).contains(&p) {
        return Err(MoeError::undetermined(format!(
            "binomial_p_out_of_range: p = {p} 不在 [0,1]"
        )));
    }
    if p == 0.0 {
        return Ok(0.0);
    }
    if p == 1.0 {
        return Ok((t as f64 - capacity).max(0.0));
    }
    let start = capacity.floor().max(-1.0) as i64 + 1;
    let start = start.max(0) as u32;
    if start > t {
        return Ok(0.0);
    }
    let ln_1mp = (1.0 - p).ln();
    let ln_p = p.ln();
    let mut ln_pmf = t as f64 * ln_1mp;
    let mut sum = 0.0f64;
    for l in 0..=t {
        if l >= start {
            sum += (l as f64 - capacity).max(0.0) * ln_pmf.exp();
        }
        ln_pmf += ((t - l) as f64).ln() - ((l + 1) as f64).ln() + ln_p - ln_1mp;
    }
    Ok(sum)
}

mod auxiliary;
pub use auxiliary::{aux_loss, aux_loss_uniform_reference, token_level_drop_rate};
use auxiliary::{softmax_rows, validate_loads};

/// 由请求产出 MoE 负载读数。
pub fn evaluate_moe_load(request: &MoeRequest) -> Result<MoeLoad, MoeError> {
    // 1. 确定负载向量与维数。
    let (loads, n_experts, n_tokens, top_k, probs) = if let Some(logits) = &request.logits {
        let t = logits.len() as u32;
        let e = logits.first().map(|row| row.len()).unwrap_or(0) as u32;
        let k = request
            .top_k
            .ok_or_else(|| MoeError::missing("top_k: 缺 top_k 声明"))?;
        let derived = top_k_loads(logits, k as usize)?;
        // 显式 loads 与派生负载须一致。
        if let Some(declared) = &request.loads {
            validate_loads(declared, e)?;
            let mismatch = declared
                .iter()
                .zip(derived.iter())
                .any(|(a, b)| (a - b).abs() > 1e-9);
            if mismatch {
                return Err(MoeError::undetermined(
                    "logits_loads_mismatch: 显式 loads 与 logits 派生负载不一致",
                ));
            }
        }
        let probs = softmax_rows(logits);
        (derived, e, t, k, Some(probs))
    } else if let Some(declared) = &request.loads {
        let e = request
            .n_experts
            .ok_or_else(|| MoeError::missing("n_experts: 仅有 loads 时必填"))?;
        let t = request
            .n_tokens
            .ok_or_else(|| MoeError::missing("n_tokens: 仅有 loads 时必填"))?;
        let k = request
            .top_k
            .ok_or_else(|| MoeError::missing("top_k: 缺 top_k 声明"))?;
        validate_loads(declared, e)?;
        (declared.clone(), e, t, k, None)
    } else {
        return Err(MoeError::missing(
            "logits_or_loads: logits 与 loads 同时缺失",
        ));
    };

    if n_experts == 0 {
        return Err(MoeError::undetermined("n_experts_zero: 专家数为 0"));
    }
    if top_k == 0 {
        return Err(MoeError::undetermined("top_k_zero: k=0 不在 [1,E]"));
    }
    if top_k > n_experts {
        return Err(MoeError::undetermined(format!(
            "top_k_exceeds_experts: k={top_k} > E={n_experts}"
        )));
    }
    if n_tokens == 0 {
        return Err(MoeError::undetermined("n_tokens_zero: token 数为 0"));
    }

    let total = n_tokens as f64 * top_k as f64;
    let mut reasons: Vec<String> = Vec::new();
    let mut undetermined = false;

    // 2. 负载统计（需要 load_weighting 解释直方图）。
    let weighting = match &request.load_weighting {
        Some(value) => match LoadWeighting::parse(value) {
            Some(weighting) => Some(weighting),
            None => {
                reasons.push(format!("load_weighting_unknown: {value} 不是已登记口径"));
                undetermined = true;
                None
            }
        },
        None => {
            reasons.push("load_weighting: 未声明负载加权方式（count / gate_weight）".into());
            None
        }
    };
    let stats = if weighting.is_some() {
        match load_stats(&loads, n_experts as usize, total) {
            Ok(stats) => Some(stats),
            Err(error) => {
                reasons.push(error.reason().to_string());
                undetermined = true;
                None
            }
        }
    } else {
        None
    };

    // 3. 容量算术。
    let convention = match &request.capacity_convention {
        Some(value) => match CapacityConvention::parse(value) {
            Some(convention) => Some(convention),
            None => {
                reasons.push(format!("capacity_convention_unknown: {value} 不是已登记口径"));
                undetermined = true;
                None
            }
        },
        None => {
            reasons.push(
                "capacity_convention: 未声明容量约定（per_expert_real / per_expert_floor / global_floor）"
                    .into(),
            );
            None
        }
    };
    let c = match request.capacity_factor {
        Some(value) => {
            if value <= 0.0 {
                reasons.push(format!(
                    "nonpositive_capacity_factor: c = {value} ≤ 0 ⇒ 容量无定义"
                ));
                undetermined = true;
                None
            } else {
                Some(value)
            }
        }
        None => {
            reasons.push("capacity_factor: 未声明容量因子".into());
            None
        }
    };
    let capacity_readings = match (c, convention) {
        (Some(c), Some(convention)) => {
            let readings = (|| -> Result<(f64, f64, f64), MoeError> {
                let cap = capacity(
                    c,
                    convention,
                    n_tokens as f64,
                    top_k as f64,
                    n_experts as f64,
                )?;
                let dropped = dropped_assignments(&loads, cap)?;
                let rate = drop_rate(
                    &loads,
                    c,
                    convention,
                    n_tokens as f64,
                    top_k as f64,
                    n_experts as f64,
                )?;
                Ok((cap, dropped, rate))
            })();
            match readings {
                Ok(readings) => Some(readings),
                Err(error) => {
                    reasons.push(error.reason().to_string());
                    undetermined = true;
                    None
                }
            }
        }
        _ => None,
    };
    // balanced = T·k/E 是形状算术（Rust）；两个读数各经自己的登记公式取值。
    let balanced = n_tokens as f64 * top_k as f64 / n_experts as f64;
    let max_load_ratio = match eval_scalar(
        "moe_max_load_ratio",
        &[
            atlas_formula::Value::Vector(loads.clone()),
            atlas_formula::Value::Scalar(balanced),
        ],
    ) {
        Ok(value) => Some(value),
        Err(error) => {
            reasons.push(error.reason().to_string());
            undetermined = true;
            None
        }
    };
    let min_zero_drop =
        match min_zero_drop_capacity(&loads, n_tokens as f64, top_k as f64, n_experts as f64) {
            Ok(value) => Some(value),
            Err(error) => {
                reasons.push(error.reason().to_string());
                undetermined = true;
                None
            }
        };

    // 4. iid-null 参照（域内恒可算；失败具名进 reasons，不静默丢读数）。
    let null_cv = match null_cv(n_experts as f64, top_k as f64, n_tokens as f64) {
        Ok(value) => Some(value),
        Err(error) => {
            reasons.push(error.reason().to_string());
            undetermined = true;
            None
        }
    };
    let null_dead = match null_dead_expectation(n_experts as f64, top_k as f64, n_tokens as f64) {
        Ok(value) => Some(value),
        Err(error) => {
            reasons.push(error.reason().to_string());
            undetermined = true;
            None
        }
    };
    let null_drop = match (c, convention) {
        (Some(c), Some(convention)) => {
            match null_drop_expectation(n_experts as f64, top_k as f64, n_tokens, c, convention) {
                Ok(value) => Some(value),
                Err(error) => {
                    reasons.push(error.reason().to_string());
                    undetermined = true;
                    None
                }
            }
        }
        _ => None,
    };

    // 5. aux-loss（需 logits 概率 + α；精确值是未登记的矩阵算术，参照经公式）。
    let (aux, aux_reference) = match (&probs, request.alpha) {
        (Some(probs), Some(alpha)) => {
            let value = aux_loss(&loads, probs, n_tokens as f64, n_experts as usize, alpha).ok();
            let reference = match aux_loss_uniform_reference(top_k as f64, alpha) {
                Ok(value) => Some(value),
                Err(error) => {
                    reasons.push(error.reason().to_string());
                    undetermined = true;
                    None
                }
            };
            (value, reference)
        }
        (Some(_), None) => {
            reasons.push("alpha: 未声明 aux-loss 系数".into());
            (None, None)
        }
        (None, _) => (None, None),
    };

    // 6. token 级丢弃率（需显式 selections）。这是**负结果**：只有负载向量时
    // 该率不可识别，原因单独携带，不把整体读数降级。
    let mut token_level_reason: Option<String> = None;
    let token_level = match (request.selections.as_ref(), c, convention) {
        (Some(selections), Some(c), Some(convention)) => token_level_drop_rate(
            selections,
            &loads,
            c,
            convention,
            n_tokens as f64,
            top_k as f64,
            n_experts as f64,
        )
        .ok(),
        (None, Some(_), Some(_)) => {
            token_level_reason = Some(
                "token_level_drop_underdetermined: token 级丢弃率不能由负载向量确定（需 selections）"
                    .into(),
            );
            None
        }
        _ => None,
    };

    // 7. routestat 投影（恒可算：直方图部分无损，容量/null 读数是 K69 独有的）。
    let projection = json!({
        "schema": "atlas.routestat_snapshot/1",
        "model": request.model.clone().unwrap_or_default(),
        "run": request.run.clone().unwrap_or_default(),
        "layers": [{
            "layer": request.layer.unwrap_or(0),
            "n_experts": n_experts,
            "n_tokens": n_tokens,
            "assignments": (n_tokens as f64 * top_k as f64) as u64,
            "usage": loads,
        }],
    });

    // 8. 真实权重矩阵目标 ⇒ needs_backend。
    let real_weights = request.target.as_deref() == Some("real_weights");
    let mut status = if undetermined {
        "undetermined"
    } else if reasons.is_empty() {
        "ready"
    } else {
        "missing"
    };
    if real_weights && status == "ready" {
        status = "needs_backend";
        reasons.push(
            "logits_unmeasured: 真实权重矩阵的 router logits 需 L2 前向（本线只接显式矩阵）".into(),
        );
    }
    let reason = if status == "ready" {
        None
    } else {
        Some(reasons.join("；"))
    };

    // 9. 逐量公式绑定：只记实际经求值器取值的量；域分支与未登记项不冒充绑定。
    let mut formula_bindings = serde_json::Map::new();
    if stats.is_some() {
        formula_bindings.insert("shares".into(), json!("moe_load_share"));
        formula_bindings.insert("entropy_nats".into(), json!("moe_entropy_nats"));
        if n_experts > 1 {
            formula_bindings.insert("entropy_norm".into(), json!("moe_entropy_norm"));
        }
        formula_bindings.insert("effective_experts".into(), json!("moe_effective_experts"));
        formula_bindings.insert("dead_experts".into(), json!("moe_dead_experts"));
        formula_bindings.insert("dead_fraction".into(), json!("moe_dead_fraction"));
        formula_bindings.insert("load_cv".into(), json!("moe_load_cv_clamped"));
        formula_bindings.insert("max_share".into(), json!("moe_max_share"));
        formula_bindings.insert("min_share".into(), json!("moe_min_share"));
    }
    if max_load_ratio.is_some() {
        formula_bindings.insert("max_load_ratio".into(), json!("moe_max_load_ratio"));
    }
    if min_zero_drop.is_some() {
        formula_bindings.insert(
            "min_zero_drop_capacity".into(),
            json!("moe_min_zero_drop_capacity"),
        );
    }
    if capacity_readings.is_some() {
        // floor 口径的容量是未登记的 Rust 实现，不记公式绑定。
        if matches!(convention, Some(CapacityConvention::PerExpertReal)) {
            formula_bindings.insert("capacity".into(), json!("moe_capacity_per_expert"));
        }
        formula_bindings.insert(
            "dropped_assignments".into(),
            json!("moe_dropped_assignments"),
        );
        formula_bindings.insert("drop_rate".into(), json!("moe_drop_rate_total"));
    }
    if null_cv.is_some() {
        formula_bindings.insert("null_cv".into(), json!("moe_null_cv"));
    }
    // k ≥ E 时读数是域分支的精确 0，不是公式取值，不记绑定。
    if null_dead.is_some() && top_k < n_experts {
        formula_bindings.insert(
            "null_dead_expectation".into(),
            json!("moe_null_dead_expectation"),
        );
    }
    if null_drop.is_some() {
        formula_bindings.insert(
            "null_drop_expectation".into(),
            json!("moe_null_drop_expectation"),
        );
    }
    if aux_reference.is_some() {
        formula_bindings.insert(
            "aux_loss_uniform_reference".into(),
            json!("moe_aux_uniform_reference"),
        );
    }

    Ok(MoeLoad {
        schema: SCHEMA_MOE_LOAD.into(),
        layer: request.layer,
        n_experts,
        n_tokens,
        top_k,
        shares: stats.as_ref().map(|s| s.shares.clone()).unwrap_or_default(),
        loads,
        entropy_nats: stats.as_ref().map(|s| s.entropy_nats),
        entropy_norm: stats.as_ref().map(|s| s.entropy_norm),
        effective_experts: stats.as_ref().map(|s| s.effective_experts),
        dead_experts: stats.as_ref().map(|s| s.dead_experts),
        dead_fraction: stats.as_ref().map(|s| s.dead_fraction),
        load_cv: stats.as_ref().map(|s| s.load_cv),
        max_share: stats.as_ref().map(|s| s.max_share),
        min_share: stats.as_ref().map(|s| s.min_share),
        max_load_ratio,
        min_zero_drop_capacity: min_zero_drop,
        capacity: capacity_readings.as_ref().map(|r| r.0),
        dropped_assignments: capacity_readings.as_ref().map(|r| r.1),
        drop_rate: capacity_readings.as_ref().map(|r| r.2),
        null_cv,
        null_dead_expectation: null_dead,
        null_drop_expectation: null_drop,
        aux_loss: aux,
        aux_loss_uniform_reference: aux_reference,
        token_level_drop_rate: token_level,
        token_level_drop_reason: token_level_reason,
        routestat_projection: projection,
        status: status.into(),
        reason,
        provenance: json!({
            "estimator": "analytic_moe_load",
            "source": "declared_inputs",
            "evaluator": "atlas_formula",
            "formula_bindings": Value::Object(formula_bindings.clone()),
            "formulas": formula_bindings
                .values()
                .filter_map(|value| value.as_str())
                .collect::<Vec<_>>(),
            "inputs": {
                "n_experts": n_experts,
                "n_tokens": n_tokens,
                "top_k": top_k,
                "capacity_factor": c,
                "capacity_convention": request.capacity_convention,
                "load_weighting": request.load_weighting,
                "alpha": request.alpha,
            },
            "note": "显式 logits / 显式负载 / 显式声明算术（synthetic-only / 零模型）；不读 payload、不执行前向。\
                     闭式读数经公式求值器取值（公式单一实现，失败不回退手写算式）；\
                     top-k 组合、二项有限和、aux-loss 概率平均、token 级丢弃与 floor 容量约定是未登记项，由本 crate 单一实现",
        }),
    })
}
