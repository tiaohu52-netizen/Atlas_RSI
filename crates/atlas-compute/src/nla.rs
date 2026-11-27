//! 数值线性代数方法谱系与稳定性证书（K 系列 K1 裁决接入）。
//!
//! K1 的裁决是 `改现有实现`：对象是「方法 → 后向误差界 → 成立条件」这张表本身，
//! 加上把它在给定（问题类、结构声明、dtype、维数、条件数/增长因子声明值）上
//! **实例化**的算术。本模块把裁决落成：
//!
//! - 一张**数据表** [`METHOD_TABLE`]：每行 = (问题类, 所需结构, 后向界单项式,
//!   范数, flops 多项式, 文献出处, 诚实注记)。加方法 = 加数据行，不加求值器分支；
//! - 一个**通用单项式求值器** [`eval_monomial`] / [`eval_poly`]：一条代码路径服务所有行；
//! - 一个**证书实例化** [`evaluate_certificate_request`]：产出 `(η_bound, forward_bound,
//!   flops_estimate, status, reason, conditions, provenance)`；
//! - KA0 显式矩阵算术（[`gepp_growth`] / [`cholesky_upper`] / [`condition_number_2`]）：
//!   在**显式给定的数学矩阵**上实测 ρ / SPD / κ，不读任何权重 payload。
//!
//! # 零模型、零 payload
//!
//! 输入是**已给定**的声明字段与显式矩阵。本模块不读 safetensors/GGUF payload，
//! 不加载任何模型，不执行前向/反向；真实权重矩阵的 κ/ρ ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! `k·u ≥ 1` ⇒ `undetermined(gamma_undefined)`；`κ·η ≥ 1` ⇒ `undetermined(forward_bound_vacuous)`；
//! 结构谓词为假 ⇒ `undetermined(structure_false)`；结构/κ/ρ 缺失 ⇒ `missing`（已算出的
//! flops 与不依赖该输入的界保留）；未知方法行 / dtype ⇒ `Missing`；真实矩阵上的实例化 ⇒ `needs_backend`。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{
    SCHEMA_NLA_CERTIFICATE_REQUEST, SCHEMA_NLA_METHOD_TABLE, SCHEMA_NLA_STABILITY_CERTIFICATE,
};

/// 求值失败：三态，携带原因（禁止项 5 的代码级落实）。
#[derive(Debug, Clone, PartialEq)]
pub enum NlaError {
    /// 必需输入缺失（缺哪个字段、谁能生产）。
    Missing(String),
    /// 数学不适用（哪个定理条件不成立，已算出的部分保留）。
    Undetermined(String),
    /// 需要 L1 payload 侧的谱 / 结构测量。
    NeedsBackend(String),
}

impl NlaError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        NlaError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        NlaError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        NlaError::NeedsBackend(reason.into())
    }
    /// 原因字符串（供 adapter 写进 issue）。
    pub fn reason(&self) -> &str {
        match self {
            NlaError::Missing(reason)
            | NlaError::Undetermined(reason)
            | NlaError::NeedsBackend(reason) => reason,
        }
    }
}

/// γ_k 的索引 `k = n_mul·n + m_mul·m + add`：数据，不是分支。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GammaIndex {
    /// `n` 的系数。
    pub n_mul: u32,
    /// `m` 的系数。
    pub m_mul: u32,
    /// 常数项。
    pub add: u32,
}

/// 后向界单项式 `coeff · n^n_pow · m^m_pow · ρ^rho_pow · κ^kappa_pow · γ_k(u)`。
///
/// 每个指数与系数都是**文献定理内容**，登记为数据行并注明出处，不是求值器逻辑。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Monomial {
    /// 定理常数。
    pub coeff: f64,
    /// `n` 的指数。
    pub n_pow: u32,
    /// `m` 的指数。
    pub m_pow: u32,
    /// `ρ` 的指数。
    pub rho_pow: u32,
    /// `κ` 的指数。
    pub kappa_pow: u32,
    /// γ 的索引（`n, m` 的仿射函数）。
    pub gamma: GammaIndex,
}

/// flops 的稀疏多项式 `Σ coeff · n^a · m^b`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Poly {
    /// `(系数, n 指数, m 指数)` 项。
    pub terms: Vec<(f64, u32, u32)>,
}

/// 方法行的结构要求（对**声明**或**实测**结构字段做谓词判定，绝不按名字猜）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum StructureReq {
    /// 无结构要求。
    None,
    /// 要求 SPD。
    Spd,
    /// 要求行对角占优。
    RowDiagDominant,
}

/// 方法谱系表的一行（数据资产，同 `patterns/*.json` 的地位，非执行契约）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MethodRow {
    /// 行键。
    pub id: String,
    /// 问题类（开放枚举输入）。
    pub problem_class: String,
    /// 所需结构。
    pub requires: StructureReq,
    /// 后向界单项式（`‖ΔA‖ ≤ η·‖A‖`）。
    pub backward: Monomial,
    /// 定理声明所在的范数。
    pub norm: String,
    /// flops 多项式。
    pub flops: Poly,
    /// 文献出处（含 DOI）。
    pub citation: String,
    /// 诚实注记（保守常数 / 阶形式 / 前提语义）。
    pub note: String,
}

/// 方法谱系表：加方法 = 加数据行，不加求值器代码。
pub fn method_table() -> Vec<MethodRow> {
    vec![
        MethodRow {
            id: "lu_gepp".into(),
            problem_class: "linear_system".into(),
            requires: StructureReq::None,
            // ‖ΔA‖_∞ ≤ γ_{3n}·n²·ρ·‖A‖_∞（Higham 2002 Thm 9.3 分量式放松到 γ_{3n}；
            // ‖L̂‖_∞ ≤ n，‖Û‖_∞ ≤ n·ρ·‖A‖_∞）。
            backward: Monomial {
                coeff: 1.0,
                n_pow: 2,
                m_pow: 0,
                rho_pow: 1,
                kappa_pow: 0,
                gamma: GammaIndex { n_mul: 3, m_mul: 0, add: 0 },
            },
            norm: "inf".into(),
            flops: Poly { terms: vec![(2.0 / 3.0, 3, 0)] },
            citation: "Higham 2002 Thm 9.3 (10.1137/1.9780898718027); Wilkinson 1961".into(),
            note: "rho must be measured or structurally bounded; never substituted by 1".into(),
        },
        MethodRow {
            id: "lu_gepp_row_diag_dominant".into(),
            problem_class: "linear_system".into(),
            requires: StructureReq::RowDiagDominant,
            // 行对角占优 ⇒ GEPP 不换行且 ρ ≤ 2（Wilkinson；Golub–Van Loan §3.4）。
            // 定理常数 2 折进 coeff，是数据。
            backward: Monomial {
                coeff: 2.0,
                n_pow: 2,
                m_pow: 0,
                rho_pow: 0,
                kappa_pow: 0,
                gamma: GammaIndex { n_mul: 3, m_mul: 0, add: 0 },
            },
            norm: "inf".into(),
            flops: Poly { terms: vec![(2.0 / 3.0, 3, 0)] },
            citation: "Wilkinson 1961 (10.1145/321075.321076); Golub-Van Loan 2013 §3.4".into(),
            note: "pivoting provably inert under the declared structure".into(),
        },
        MethodRow {
            id: "cholesky".into(),
            problem_class: "spd_factorization".into(),
            requires: StructureReq::Spd,
            // |ΔA| ≤ γ_{n+1}|R̂ᵀ||R̂|（Higham 2002 Thm 10.3）放松：
            // ‖ΔA‖_F ≤ γ_{n+1}·‖R̂‖_F² = γ_{n+1}·trace(A) ≤ γ_{n+1}·n·‖A‖_F。
            backward: Monomial {
                coeff: 1.0,
                n_pow: 1,
                m_pow: 0,
                rho_pow: 0,
                kappa_pow: 0,
                gamma: GammaIndex { n_mul: 1, m_mul: 0, add: 1 },
            },
            norm: "F".into(),
            flops: Poly { terms: vec![(1.0 / 3.0, 3, 0)] },
            citation: "Higham 2002 Thm 10.3 (10.1137/1.9780898718027)".into(),
            note: "success <=> SPD in exact arithmetic; breakdown is an observable symptom".into(),
        },
        MethodRow {
            id: "householder_qr_ls".into(),
            problem_class: "least_squares".into(),
            requires: StructureReq::None,
            // 阶形式登记：m 步 Householder，每步在 O(n) 工作量上累积 γ 型误差。
            // 保守包络 η = γ_{2m}·n；紧常数待按 Higham 2002 §19–20 / Björck 1996 收紧。
            backward: Monomial {
                coeff: 1.0,
                n_pow: 1,
                m_pow: 0,
                rho_pow: 0,
                kappa_pow: 0,
                gamma: GammaIndex { n_mul: 0, m_mul: 2, add: 0 },
            },
            norm: "F".into(),
            flops: Poly { terms: vec![(2.0, 2, 1), (-2.0 / 3.0, 3, 0)] },
            citation: "Bjorck 1996 (10.1137/1.9781611971484); Higham 2002 §20".into(),
            note: "conservative order-form constant; forward order kappa^1*u".into(),
        },
        MethodRow {
            id: "normal_equations_ls".into(),
            problem_class: "least_squares".into(),
            requires: StructureReq::None,
            // 派生阶形式：AᵀA 上的 GEPP 后向误差 ~ n²·γ·u；换算成 A 的有效扰动再乘 κ
            // （Björck 1996 §1.4）。故 η 带 κ¹，前向界 κη/(1−κη) 为 κ²·u 阶。
            backward: Monomial {
                coeff: 1.0,
                n_pow: 2,
                m_pow: 0,
                rho_pow: 0,
                kappa_pow: 1,
                gamma: GammaIndex { n_mul: 3, m_mul: 0, add: 0 },
            },
            norm: "2(order-form)".into(),
            flops: Poly { terms: vec![(1.0, 2, 1), (2.0 / 3.0, 3, 0)] },
            citation: "Bjorck 1996 §1.4 (10.1137/1.9781611971484)".into(),
            note: "condition number squared: registered to make the method contrast computable".into(),
        },
    ]
}

/// 结构声明：各字段可缺失；读不到记 `missing`，不按矩阵名字或来源猜。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StructureDeclaration {
    /// 对称性（声明或实测）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symmetric: Option<bool>,
    /// 对称正定（声明或实测）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spd: Option<bool>,
    /// 行对角占优（声明或实测）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diag_dominant: Option<bool>,
    /// 带宽（声明或实测）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bandwidth: Option<u32>,
}

/// 证书请求（输入端口 `atlas.nla_certificate_request/1`）。
///
/// 每个字段都是显式输入；`None` 表示缺失并被如实报告，绝不用默认值顶替。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CertificateRequest {
    /// 问题类（开放枚举）；与表行不一致 ⇒ `undetermined(problem_class_mismatch)`。
    pub problem_class: String,
    /// 表行键；未知 ⇒ `Missing`。
    pub method_id: String,
    /// 结构声明。
    pub structure_decl: StructureDeclaration,
    /// 维数 `n`。
    pub n: u32,
    /// 维数 `m`（最小二乘等问题需要）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub m: Option<u32>,
    /// dtype 名（IEEE 754）；`u` 由定义换算，非常量。
    pub dtype: String,
    /// 条件数 κ（声明或实测）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kappa: Option<f64>,
    /// growth factor ρ（实测或结构界）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rho: Option<f64>,
    /// 实测后向误差（若有）；前向界优先用它。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eta_measured: Option<f64>,
    /// 实例化目标：`declared`（声明显式矩阵，默认）或 `real_weights`（真实权重矩阵）。
    ///
    /// 只有**显式声明** `real_weights` 且 κ/ρ 未测时才产出 `needs_backend`；
    /// Atlas 不按矩阵名字或来源猜目标（禁止项 4）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
}

/// 稳定性证书（读数产物 `atlas.nla_stability_certificate/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StabilityCertificate {
    /// 产物 schema 标识。
    pub schema: String,
    /// 实例化的表行键。
    pub method_id: String,
    /// 问题类。
    pub problem_class: String,
    /// 后向界 `η`（表行单项式实例化）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eta_bound: Option<f64>,
    /// 前向界 `κη/(1−κη)`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forward_bound: Option<f64>,
    /// flops 估计（不依赖 κ/ρ，缺失路径下仍产出）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flops_estimate: Option<f64>,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填（缺哪个输入 / 哪个定理条件不成立）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 定理成立条件的真值表。
    pub conditions: Value,
    /// 表行 id + 文献 DOI + 输入来源。
    pub provenance: Value,
}

/// 方法谱系数据资产（`atlas.nla_method_table/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MethodTable {
    /// 产物 schema 标识。
    pub schema: String,
    /// 表行（数据）。
    pub methods: Vec<MethodRow>,
}

/// 构造方法谱系数据资产。
pub fn method_table_asset() -> MethodTable {
    MethodTable {
        schema: SCHEMA_NLA_METHOD_TABLE.into(),
        methods: method_table(),
    }
}

/// 证书请求端口的载荷标识。
pub fn certificate_request_schema() -> &'static str {
    SCHEMA_NLA_CERTIFICATE_REQUEST
}

/// 由 dtype 名换算单位舍入 `u = 2^-p`（IEEE 754 定义，不是实验常数）。
pub fn unit_roundoff(dtype: &str) -> Result<f64, NlaError> {
    match dtype {
        "f64" | "float64" | "double" => Ok(2.0f64.powi(-53)),
        "f32" | "float32" | "float" => Ok(2.0f64.powi(-24)),
        "f16" | "float16" | "half" => Ok(2.0f64.powi(-11)),
        "bf16" | "bfloat16" => Ok(2.0f64.powi(-8)),
        other => Err(NlaError::missing(format!(
            "dtype_unknown: {other} 不是已登记的 IEEE 754 dtype 名（u 无法由定义换算）"
        ))),
    }
}

/// `γ_k(u) = ku/(1−ku)`（Higham 2002 §3.4）。`ku ≥ 1` ⇒ `undetermined`，不 clamp。
pub fn gamma(k: u32, u: f64) -> Result<f64, NlaError> {
    let ku = k as f64 * u;
    if ku >= 1.0 {
        return Err(NlaError::undetermined(format!(
            "gamma_undefined: k*u = {ku} >= 1 (k={k}, u={u}) ⇒ γ 无定义"
        )));
    }
    Ok(ku / (1.0 - ku))
}

/// 通用单项式求值：一条代码路径服务所有表行。
pub fn eval_monomial(
    m: &Monomial,
    n: u32,
    m_dim: Option<u32>,
    u: f64,
    rho: Option<f64>,
    kappa: Option<f64>,
) -> Result<f64, NlaError> {
    let mv = if m.m_pow > 0 || m.gamma.m_mul > 0 {
        match m_dim {
            None => return Err(NlaError::missing("m: 该行需要 m 维数")),
            Some(v) => v as f64,
        }
    } else {
        0.0
    };
    let k = m.gamma.n_mul * n + m.gamma.m_mul * (mv as u32) + m.gamma.add;
    let g = gamma(k, u)?;
    let rho_part = pow_input(rho, m.rho_pow, "rho")?;
    let kappa_part = pow_input(kappa, m.kappa_pow, "kappa")?;
    Ok(m.coeff * (n as f64).powi(m.n_pow as i32) * mv.powi(m.m_pow as i32) * rho_part * kappa_part * g)
}

/// 通用稀疏多项式求值（flops）。
pub fn eval_poly(p: &Poly, n: u32, m_dim: Option<u32>) -> Result<f64, NlaError> {
    let mut acc = 0.0f64;
    for &(c, a, b) in &p.terms {
        let mv = if b > 0 {
            match m_dim {
                None => return Err(NlaError::missing("m: 该 flops 多项式需要 m 维数")),
                Some(v) => v as f64,
            }
        } else {
            0.0
        };
        acc += c * (n as f64).powi(a as i32) * mv.powi(b as i32);
    }
    Ok(acc)
}

fn pow_input(base: Option<f64>, exp: u32, field: &str) -> Result<f64, NlaError> {
    if exp == 0 {
        return Ok(1.0);
    }
    match base {
        None => Err(NlaError::missing(format!("{field}: 该定理需要 {field} 在位"))),
        Some(v) => Ok(v.powi(exp as i32)),
    }
}

/// 结构谓词：对**声明**字段判定；缺失 ⇒ `missing`，为假 ⇒ `undetermined`。
pub fn structure_satisfied(
    req: StructureReq,
    decl: &StructureDeclaration,
) -> Result<(), NlaError> {
    match req {
        StructureReq::None => Ok(()),
        StructureReq::Spd => match decl.spd {
            None => Err(NlaError::missing("structure_spd: 未声明 SPD，Cholesky 适用性不可判定")),
            Some(true) => Ok(()),
            Some(false) => Err(NlaError::undetermined(
                "structure_false: 声明 spd=false ⇒ Cholesky 定理不适用",
            )),
        },
        StructureReq::RowDiagDominant => match decl.diag_dominant {
            None => Err(NlaError::missing(
                "structure_diag_dominant: 未声明行对角占优，ρ≤2 定理不可用",
            )),
            Some(true) => Ok(()),
            Some(false) => Err(NlaError::undetermined(
                "structure_false: 声明 diag_dominant=false ⇒ ρ≤2 定理不适用",
            )),
        },
    }
}

/// 前向界 `κη/(1−κη)`（Higham 2002 §7.2）。`κη ≥ 1` ⇒ `undetermined`（界空洞），不 clamp。
pub fn forward_bound(kappa: f64, eta: f64) -> Result<f64, NlaError> {
    let ke = kappa * eta;
    if ke >= 1.0 {
        return Err(NlaError::undetermined(format!(
            "forward_bound_vacuous: κη = {ke} >= 1 ⇒ 前向界空洞"
        )));
    }
    Ok(ke / (1.0 - ke))
}

/// 由请求产出稳定性证书。
///
/// 除结构性错误（未知方法行 / 未知 dtype / 退化维数）返回 `Err` 外，
/// 一律返回带 `status` 的证书：`missing` / `undetermined` / `needs_backend`
/// 时**已算出的部分保留**（flops 与不依赖该输入的界照常产出）。
pub fn evaluate_certificate_request(
    request: &CertificateRequest,
) -> Result<StabilityCertificate, NlaError> {
    let row = method_table()
        .into_iter()
        .find(|row| row.id == request.method_id)
        .ok_or_else(|| {
            NlaError::missing(format!(
                "method_id_unknown: {} 不在方法谱系表里",
                request.method_id
            ))
        })?;
    let u = unit_roundoff(&request.dtype)?;
    if request.n == 0 {
        return Err(NlaError::undetermined("n_zero: 维数 n=0 ⇒ 问题退化"));
    }

    let mut conditions = serde_json::Map::new();
    let mut status = "ready".to_string();
    let mut reason: Option<String> = None;

    // 问题类一致性（开放枚举：空请求不检查，不一致 ⇒ undetermined）。
    if !request.problem_class.is_empty() && request.problem_class != row.problem_class {
        status = "undetermined".into();
        reason = Some(format!(
            "problem_class_mismatch: 请求 {} ≠ 表行 {}",
            request.problem_class, row.problem_class
        ));
    }
    conditions.insert(
        "problem_class_match".into(),
        json!(request.problem_class.is_empty() || request.problem_class == row.problem_class),
    );

    // 结构谓词。
    let structure = structure_satisfied(row.requires, &request.structure_decl);
    conditions.insert(
        "structure_spd".to_string(),
        json!(request.structure_decl.spd),
    );
    conditions.insert(
        "structure_diag_dominant".to_string(),
        json!(request.structure_decl.diag_dominant),
    );
    conditions.insert("structure_satisfied".to_string(), json!(structure.is_ok()));
    if let Err(error) = &structure {
        if status == "ready" {
            status = status_of_error(error);
            reason = Some(error.reason().to_string());
        }
    }

    // flops 不依赖 κ/ρ，任何路径下都先产出。
    let flops = eval_poly(&row.flops, request.n, request.m).ok();
    if flops.is_none() && status == "ready" {
        status = "missing".into();
        reason = Some("flops_unavailable: m 缺失且该行 flops 多项式需要 m".into());
    }

    // 真实权重矩阵目标（显式声明）：行需要 ρ 但未测 ⇒ needs_backend。
    // 放在单项式求值之前，以免被 `missing(rho)` 抢先；结构谓词为假时状态已是
    // `undetermined`，不会被升级。
    let real_weights = request.target.as_deref() == Some("real_weights");
    if real_weights && request.rho.is_none() && row.backward.rho_pow > 0 && status == "ready" {
        status = "needs_backend".into();
        reason = Some(
            "rho_unmeasured: 真实权重矩阵的 growth factor 需 L1 payload 侧测量（J1 weights.spectrum）"
                .into(),
        );
    }

    // 后向界。
    let eta = eval_monomial(
        &row.backward,
        request.n,
        request.m,
        u,
        request.rho,
        request.kappa,
    );
    let eta_bound = match eta {
        Ok(value) => Some(value),
        Err(error) => {
            if status == "ready" {
                status = status_of_error(&error);
                reason = Some(error.reason().to_string());
            }
            None
        }
    };
    let k = row.backward.gamma.n_mul * request.n
        + row.backward.gamma.m_mul * request.m.unwrap_or(0)
        + row.backward.gamma.add;
    conditions.insert("gamma_defined".to_string(), json!(k as f64 * u < 1.0));
    conditions.insert(
        "rho_source".into(),
        json!(if request.rho.is_some() { "declared" } else { "absent" }),
    );
    conditions.insert(
        "eta_source".into(),
        json!(if request.eta_measured.is_some() {
            "measured"
        } else {
            "analytic_bound"
        }),
    );

    // 真实权重矩阵目标：κ 未测 ⇒ 前向界需要 L1 payload 侧谱测量。
    if real_weights && request.kappa.is_none() && status == "ready" {
        status = "needs_backend".into();
        reason =
            Some("kappa_unmeasured: 真实权重矩阵的条件数需 L1 payload 侧测量（J1 weights.spectrum）"
                .into());
    }

    // 前向界：η 取实测后向误差（若有）或解析后向界。
    let eta_for_forward = request.eta_measured.or(eta_bound);
    let mut forward = None;
    if let (Some(kappa), Some(eta)) = (request.kappa, eta_for_forward) {
        conditions.insert("kappa_eta_below_one".to_string(), json!(kappa * eta < 1.0));
        match forward_bound(kappa, eta) {
            Ok(value) => forward = Some(value),
            Err(error) => {
                if status == "ready" {
                    status = status_of_error(&error);
                    reason = Some(error.reason().to_string());
                }
            }
        }
    } else if request.kappa.is_none() {
        conditions.insert("kappa_eta_below_one".to_string(), json!(null));
        if status == "ready" {
            status = "missing".into();
            reason = Some("kappa: 未声明条件数 ⇒ 前向界不可实例化".into());
        }
    }

    // 真实权重矩阵上的实例化路径已在上面逐条判定（ρ / κ）；
    // `declared` 目标下缺 ρ/κ 一律 `missing`，绝不自动升级为 `needs_backend`。

    let provenance = json!({
        "estimator": "nla.monomial_bound_instantiate",
        "source": "declared_inputs",
        "table_row": row.id,
        "citation": row.citation,
        "doi": doi_of(&row.citation),
        "norm": row.norm,
        "inputs": {
            "n": request.n,
            "m": request.m,
            "dtype": request.dtype,
            "u": u,
            "kappa": request.kappa,
            "rho": request.rho,
            "eta_measured": request.eta_measured,
        },
        "note": "显式声明输入算术（synthetic-only / 零模型）；不读 payload、不执行两条实现路径",
    });

    Ok(StabilityCertificate {
        schema: SCHEMA_NLA_STABILITY_CERTIFICATE.into(),
        method_id: row.id,
        problem_class: row.problem_class,
        eta_bound,
        forward_bound: forward,
        flops_estimate: flops,
        status,
        reason,
        conditions: Value::Object(conditions),
        provenance,
    })
}

fn status_of_error(error: &NlaError) -> String {
    match error {
        NlaError::Missing(_) => "missing".into(),
        NlaError::Undetermined(_) => "undetermined".into(),
        NlaError::NeedsBackend(_) => "needs_backend".into(),
    }
}

fn doi_of(citation: &str) -> &'static str {
    if citation.contains("10.1137/1.9780898718027") {
        "10.1137/1.9780898718027"
    } else if citation.contains("10.1145/321075.321076") {
        "10.1145/321075.321076"
    } else if citation.contains("10.1137/1.9781611971484") {
        "10.1137/1.9781611971484"
    } else {
        ""
    }
}

mod matrix;
pub use matrix::*;

#[cfg(test)]
mod tests;
