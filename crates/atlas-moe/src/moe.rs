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
//!
//! # 模块地图
//!
//! 本模块按职责拆成下列子模块（**公开路径 `atlas_moe::moe::*` 一字不变**：原有公开名字
//! 全部由本模块 re-export）：
//!
//! - [`errors`]：错误类型（缺输入 / 未定 / 需要后端）；
//! - [`contracts`]：容量约定、负载加权方式与负载统计产物；
//! - [`request`]：请求与读数产物对象；
//! - [`load_stats`]：top-k 组合与负载统计（熵 / CV / 死专家）；
//! - [`capacity_curve`]：容量算术（容量 / 丢弃数 / 丢弃率 / 最小零丢弃容量）；
//! - [`null_model`]：iid-null 参照；
//! - [`auxiliary`]：aux-loss 与 token 级丢弃的组合算术。
//!
//! 拆分只搬代码：公式绑定、错误信息、常量与既有断言一律未改。

use serde_json::{json, Value};

use crate::SCHEMA_MOE_LOAD;

mod auxiliary;
mod capacity_curve;
mod contracts;
mod errors;
mod load_stats;
mod null_model;
mod request;

pub use auxiliary::{aux_loss, aux_loss_uniform_reference, token_level_drop_rate};
pub use capacity_curve::{capacity, dropped_assignments, drop_rate, min_zero_drop_capacity};
pub use contracts::{CapacityConvention, LoadStats, LoadWeighting};
pub use errors::MoeError;
pub use load_stats::{load_stats, top_k_loads};
pub use null_model::{null_cv, null_dead_expectation, null_drop_expectation};
pub use request::{moe_load_request_schema, MoeLoad, MoeRequest};

use auxiliary::{softmax_rows, validate_loads};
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
