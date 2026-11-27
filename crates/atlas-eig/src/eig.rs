//! 特征值条件数、伪谱与非正规性（K 系列 K11 裁决接入）。
//!
//! K11 的裁决是 `边`：对象是「给定显式矩阵 `A` 与特征向量矩阵 `X`，特征值条件数（Wilkinson）、
//! 伪谱 `Λ_ε(A) = {z : ‖(A−zI)⁻¹‖ ≥ 1/ε}` 与 resolvent 增长能否闭式/可算给出，并据此判定
//! 特征值扰动是否受控（Bauer–Fike、Kreiss 定理、幂有界性）」。
//! 本模块把裁决落成：
//!
//! - 一份请求 [`EigenConditionRequest`]（显式矩阵 + 右/左特征向量 + 扰动范数）；
//! - 一份产物 [`EigenCondition`]（逐特征值条件数、Bauer–Fike 界、离开正规性的距离、
//!   预解范数与伪谱成员判定、幂有界性读数）；
//! - 三态 [`EigError`]。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的矩阵与特征向量。本模块不读 safetensors/GGUF payload，不加载任何模型，
//! 不执行前向；真实模型的特征系统 ⇒ `needs_backend`（缺 L1 权重构造 `A`）。
//!
//! # 诚实边界
//!
//! 伪谱是**范数相关**的：本模块显式声明用 **Frobenius 范数**（`‖·‖_F`）与**谱范数**
//! （[`spectral_norm`]，单侧 Jacobi SVD）两种，并在产物里点名所用的范数；不混用、不冒充
//! 「伪谱本身」。`z` 是奇点（`A−zI` 奇异）⇒ `undetermined(resolvent_singular)`；
//! 特征向量矩阵奇异（`κ(X)` 无定义）⇒ `undetermined(singular_eigenvector_basis)`。
//!
//! # 公式单一实现
//!
//! 三个标量闭式量（Wilkinson 条件数 `1/|yᵀx|`、Bauer–Fike 界 `κ(X)·‖E‖`、Henrici 离开
//! 正规性的距离 `sqrt(‖A‖_F²−Σ|λ|²)`）的数学定义唯一来源是公式 `eig_condition_number` /
//! `eig_bauers_fike_bound` / `eig_departure_from_normality`，生产路径经 `atlas_compute::eval_scalar` 取值，
//! 失败如实 `undetermined`，不回退手写算式。
//! **刻意未登记**（`atlas-formula/tests/eig.rs` 钉住）：预解范数、伪谱成员判定、幂有界性
//! 扫描；矩阵求逆（Gauss-Jordan）、共享 SVD 内核（`svd.rs`，T1-04）与特征向量内积、
//! `κ(X) = max_i κ_i`、`Σ|λ|²` 都是真算法 / 向量归约，由本 crate 单一实现。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_EIGEN_CONDITION, SCHEMA_EIGEN_CONDITION_REQUEST};

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, EigError> {
    atlas_compute::eval_scalar(name, args).map_err(EigError::from)
}

impl From<atlas_compute::ExecFailure> for EigError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        EigError::Undetermined(failure.reason().to_string())
    }
}

/// 求值失败：三态，携带原因（禁止项 5 的代码级落实）。
#[derive(Debug, Clone, PartialEq)]
pub enum EigError {
    /// 必需输入缺失（缺哪个字段、谁能生产）。
    Missing(String),
    /// 数学不适用 / 前提不成立（已算出的部分保留）。
    Undetermined(String),
    /// 需要 L1 权重构造矩阵 `A`。
    NeedsBackend(String),
}

impl EigError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        EigError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        EigError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        EigError::NeedsBackend(reason.into())
    }
    /// 原因字符串（供 adapter 写进 issue）。
    pub fn reason(&self) -> &str {
        match self {
            EigError::Missing(reason)
            | EigError::Undetermined(reason)
            | EigError::NeedsBackend(reason) => reason,
        }
    }
}

/// 稠密行主序矩阵（KA0 对象，元素是实数；复数特征值以其实部/虚部对另列）。
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    /// 阶数。
    pub n: usize,
    /// 行主序元素。
    pub data: Vec<f64>,
}

impl Matrix {
    /// 构造零矩阵。
    pub fn zeros(n: usize) -> Self {
        Self { n, data: vec![0.0; n * n] }
    }
    /// 读元素。
    pub fn at(&self, i: usize, j: usize) -> f64 {
        self.data[i * self.n + j]
    }
    /// 写元素。
    pub fn set(&mut self, i: usize, j: usize, v: f64) {
        self.data[i * self.n + j] = v;
    }
    /// Frobenius 范数平方 `‖A‖_F² = Σ a_ij²`。
    pub fn frobenius_sq(&self) -> f64 {
        self.data.iter().map(|v| v * v).sum()
    }
    /// 矩阵乘 `A·B`。
    pub fn mul(&self, other: &Matrix) -> Result<Matrix, EigError> {
        if self.n != other.n {
            return Err(EigError::undetermined(format!(
                "shape_mismatch: {} ≠ {}",
                self.n, other.n
            )));
        }
        let n = self.n;
        let mut out = Matrix::zeros(n);
        for i in 0..n {
            for j in 0..n {
                let mut sum = 0.0f64;
                for k in 0..n {
                    sum += self.at(i, k) * other.at(k, j);
                }
                out.set(i, j, sum);
            }
        }
        Ok(out)
    }
}

/// Gauss-Jordan 求逆（部分主元）。奇异 ⇒ `Err`。
pub fn invert(a: &Matrix) -> Result<Matrix, EigError> {
    let n = a.n;
    let mut m = a.clone();
    let mut inv = Matrix::zeros(n);
    for i in 0..n {
        inv.set(i, i, 1.0);
    }
    for k in 0..n {
        let mut piv = k;
        let mut best = m.at(k, k).abs();
        for i in (k + 1)..n {
            let v = m.at(i, k).abs();
            if v > best {
                best = v;
                piv = i;
            }
        }
        if best == 0.0 {
            return Err(EigError::undetermined(
                "resolvent_singular: A−zI 奇异 ⇒ 预解无定义",
            ));
        }
        if piv != k {
            for j in 0..n {
                let t = m.at(k, j);
                m.set(k, j, m.at(piv, j));
                m.set(piv, j, t);
                let ti = inv.at(k, j);
                inv.set(k, j, inv.at(piv, j));
                inv.set(piv, j, ti);
            }
        }
        let d = m.at(k, k);
        for j in 0..n {
            m.set(k, j, m.at(k, j) / d);
            inv.set(k, j, inv.at(k, j) / d);
        }
        for i in 0..n {
            if i == k {
                continue;
            }
            let f = m.at(i, k);
            if f == 0.0 {
                continue;
            }
            for j in 0..n {
                m.set(i, j, m.at(i, j) - f * m.at(k, j));
                inv.set(i, j, inv.at(i, j) - f * inv.at(k, j));
            }
        }
    }
    Ok(inv)
}

/// 谱范数 `‖A‖₂ = σ_max`：单侧 Jacobi SVD（共享内核 `atlas_eig::svd`）。
///
/// T1-04：与 `atlas-weights` 的权重谱共用同一份稳定内核；未收敛 / 非有限输入
/// 以 `Undetermined` 返回，不把近似谱当读数。
pub fn spectral_norm(a: &Matrix) -> Result<f64, EigError> {
    if a.n == 0 {
        return Ok(0.0);
    }
    let svd = crate::svd::singular_values(&a.data, a.n, a.n)
        .map_err(|error| EigError::undetermined(format!("svd: {error}")))?;
    match svd.values.first() {
        Some(value) => Ok(*value),
        None => Err(EigError::undetermined(
            "svd: 非空矩阵没有返回奇异值，谱范数不可读（空谱不冒充 0）",
        )),
    }
}

/// Wilkinson 特征值条件数 `κ_i = 1/|y_iᵀ x_i|`（右/左特征向量均已单位化）。
///
/// 标量闭式 `1/|yᵀx|` 的数学定义唯一来源是公式 `eig_condition_number`，生产路径经求值器取值；
/// 内积 `yᵀx` 是**向量归约**（语言无矩阵-向量乘），由本函数单一实现。
pub fn eigenvalue_condition_numbers(
    right: &[Vec<f64>],
    left: &[Vec<f64>],
) -> Result<Vec<f64>, EigError> {
    if right.len() != left.len() {
        return Err(EigError::undetermined(format!(
            "eigenvector_count_mismatch: 右 {} ≠ 左 {}",
            right.len(),
            left.len()
        )));
    }
    let mut out = Vec::with_capacity(right.len());
    for (x, y) in right.iter().zip(left.iter()) {
        if x.len() != y.len() {
            return Err(EigError::undetermined(
                "eigenvector_dimension_mismatch: 右/左特征向量维数不同",
            ));
        }
        let inner: f64 = x.iter().zip(y.iter()).map(|(a, b)| a * b).sum();
        if inner.abs() < 1e-300 {
            return Err(EigError::undetermined(
                "singular_eigenvector_basis: yᵀx = 0 ⇒ 条件数无定义",
            ));
        }
        out.push(eval_scalar(
            "eig_condition_number",
            &[atlas_formula::Value::Scalar(inner)],
        )?);
    }
    Ok(out)
}

/// Bauer–Fike 界 `‖λ̂ − λ‖ ≤ κ(X)·‖E‖`（`κ(X)` 为特征向量矩阵的条件数）：
/// 数学定义唯一来源是公式 `eig_bauers_fike_bound`，生产路径经求值器取值。
pub fn bauers_fike_bound(kappa_x: f64, e_norm: f64) -> Result<f64, EigError> {
    if !(kappa_x > 0.0 && kappa_x.is_finite()) {
        return Err(EigError::undetermined(format!(
            "kappa_x_invalid: κ(X)={kappa_x} 必须为正有限"
        )));
    }
    if !(e_norm >= 0.0 && e_norm.is_finite()) {
        return Err(EigError::undetermined(format!(
            "e_norm_invalid: ‖E‖={e_norm} 必须非负有限"
        )));
    }
    eval_scalar(
        "eig_bauers_fike_bound",
        &[
            atlas_formula::Value::Scalar(kappa_x),
            atlas_formula::Value::Scalar(e_norm),
        ],
    )
}

/// 离开正规性的距离（Henrici）`D_F = sqrt(‖A‖_F² − Σ_i |λ_i|²)`：
/// 数学定义唯一来源是公式 `eig_departure_from_normality`，生产路径经求值器取值。
///
/// 负内值只在浮点舍入容差内视为「正规矩阵的真值 0」：此时把 `Σ|λ|²` 夹到 `‖A‖_F²`
/// 后仍由公式给出 `sqrt(0)`，不手写 0 顶替；超出容差 ⇒ `undetermined(departure_negative)`。
pub fn departure_from_normality(frobenius_sq: f64, eigenvalue_sq_sum: f64) -> Result<f64, EigError> {
    let inner = frobenius_sq - eigenvalue_sq_sum;
    let mut eigenvalue_sq_sum = eigenvalue_sq_sum;
    if inner < 0.0 {
        if inner > -1e-9 * frobenius_sq.max(1.0) {
            eigenvalue_sq_sum = frobenius_sq;
        } else {
            return Err(EigError::undetermined(format!(
                "departure_negative: ‖A‖_F² − Σ|λ|² = {inner} < 0（特征值列表不完整或含重复）"
            )));
        }
    }
    eval_scalar(
        "eig_departure_from_normality",
        &[
            atlas_formula::Value::Scalar(frobenius_sq),
            atlas_formula::Value::Scalar(eigenvalue_sq_sum),
        ],
    )
}

/// 预解范数 `‖(A − zI)⁻¹‖_F`。`z` 为奇点 ⇒ `undetermined`。
pub fn resolvent_norm_frobenius(a: &Matrix, z: f64) -> Result<f64, EigError> {
    let mut shifted = a.clone();
    for i in 0..a.n {
        shifted.set(i, i, shifted.at(i, i) - z);
    }
    let inv = invert(&shifted)?;
    Ok(inv.frobenius_sq().sqrt())
}

/// 预解范数 `‖(A − zI)⁻¹‖₂`（谱范数）。
pub fn resolvent_norm_spectral(a: &Matrix, z: f64) -> Result<f64, EigError> {
    let mut shifted = a.clone();
    for i in 0..a.n {
        shifted.set(i, i, shifted.at(i, i) - z);
    }
    let inv = invert(&shifted)?;
    spectral_norm(&inv)
}

/// 伪谱成员判定 `z ∈ Λ_ε(A) ⇔ ‖(A−zI)⁻¹‖ ≥ 1/ε`（范数由调用方选定）。
///
/// 这是**判定**而不是标量读数：`eig_pseudospectrum_member` 刻意未登记为公式
/// （`atlas-formula/tests/eig.rs` 钉住），阈值 `1/ε` 与比较都由本函数单一实现；
/// 范数本身来自上面的矩阵求逆 / SVD 内核。
pub fn pseudospectrum_contains(a: &Matrix, z: f64, eps: f64, spectral: bool) -> Result<bool, EigError> {
    if !(eps > 0.0 && eps.is_finite()) {
        return Err(EigError::undetermined(format!(
            "eps_invalid: ε={eps} 必须为正有限"
        )));
    }
    let norm = if spectral {
        resolvent_norm_spectral(a, z)?
    } else {
        resolvent_norm_frobenius(a, z)?
    };
    Ok(norm >= 1.0 / eps)
}

/// 幂有界性读数：`max_{0 ≤ k ≤ n_max} ‖A^k‖_F`（Kreiss 矩阵定理的离散对照）。
pub fn power_boundedness(a: &Matrix, n_max: u32) -> Result<Vec<f64>, EigError> {
    let mut out = Vec::with_capacity(n_max as usize + 1);
    let mut power = Matrix::zeros(a.n);
    for i in 0..a.n {
        power.set(i, i, 1.0);
    }
    out.push(power.frobenius_sq().sqrt());
    for _ in 0..n_max {
        power = power.mul(a)?;
        out.push(power.frobenius_sq().sqrt());
    }
    Ok(out)
}

/// 特征系统条件请求（输入端口 `atlas.eigen_condition_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EigenConditionRequest {
    /// 显式矩阵 `A`（行主序）。
    pub a: Vec<Vec<f64>>,
    /// 右特征向量（每行一个，单位化）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub right: Option<Vec<Vec<f64>>>,
    /// 左特征向量（每行一个，单位化）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub left: Option<Vec<Vec<f64>>>,
    /// 特征值（复数对以 `[re, im]` 给；只用于离开正规性的距离）。
    #[serde(default)]
    pub eigenvalues: Vec<Vec<f64>>,
    /// 扰动范数 `‖E‖`（Bauer–Fike 用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub e_norm: Option<f64>,
    /// 伪谱查询点 `z`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub z: Option<f64>,
    /// 伪谱参数 `ε`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eps: Option<f64>,
    /// 伪谱范数：`true` 用谱范数，`false` 用 Frobenius。
    #[serde(default)]
    pub spectral_norm: bool,
    /// 幂有界性扫描长度。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_max: Option<u32>,
}

/// 特征系统条件读数（产物 `atlas.eigen_condition/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EigenCondition {
    /// 产物 schema 标识。
    pub schema: String,
    /// 逐特征值 Wilkinson 条件数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub condition_numbers: Option<Vec<f64>>,
    /// Bauer–Fike 界。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bauers_fike_bound: Option<f64>,
    /// 离开正规性的距离 `D_F`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub departure_from_normality: Option<f64>,
    /// 预解范数（所声明的范数）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolvent_norm: Option<f64>,
    /// 伪谱成员判定。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pseudospectrum_member: Option<bool>,
    /// 幂有界性读数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power_growth: Option<Vec<f64>>,
    /// 实际使用的范数。
    pub norm: String,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}

/// 把行主序 `Vec<Vec<f64>>` 转成 [`Matrix`]。
fn to_matrix(rows: &[Vec<f64>]) -> Result<Matrix, EigError> {
    if rows.is_empty() {
        return Err(EigError::missing("a: 空矩阵"));
    }
    let n = rows.len();
    for row in rows {
        if row.len() != n {
            return Err(EigError::undetermined(format!(
                "not_square: 某行宽度 {} ≠ {}",
                row.len(),
                n
            )));
        }
    }
    let mut m = Matrix::zeros(n);
    for (i, row) in rows.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            m.set(i, j, v);
        }
    }
    Ok(m)
}

/// 由请求产出特征系统条件读数。
pub fn evaluate_eigen_condition(
    request: &EigenConditionRequest,
) -> Result<EigenCondition, EigError> {
    let a = to_matrix(&request.a)?;
    let norm = if request.spectral_norm {
        "2 (spectral)"
    } else {
        "F"
    }
    .to_string();

    let mut conditions = serde_json::Map::new();
    let mut reasons: Vec<String> = Vec::new();
    let mut status = "ready".to_string();
    let mut reason: Option<String> = None;

    // 1. 特征值条件数 + Bauer–Fike。
    let condition_numbers = match (&request.right, &request.left) {
        (Some(right), Some(left)) => match eigenvalue_condition_numbers(right, left) {
            Ok(values) => {
                let kappa_x = values.iter().copied().fold(0.0f64, f64::max);
                conditions.insert("kappa_x".into(), json!(kappa_x));
                if let Some(e_norm) = request.e_norm {
                    match bauers_fike_bound(kappa_x, e_norm) {
                        Ok(bound) => {
                            conditions.insert("bauers_fike_bound".into(), json!(bound));
                        }
                        Err(error) => {
                            status = "undetermined".into();
                            reason = Some(error.reason().to_string());
                        }
                    }
                }
                Some(values)
            }
            Err(error) => {
                status = "undetermined".into();
                reason = Some(error.reason().to_string());
                None
            }
        },
        _ => {
            reasons.push("right/left: 未提供特征向量 ⇒ 条件数不可算".into());
            None
        }
    };

    // 2. 离开正规性的距离。
    let departure = if request.eigenvalues.is_empty() {
        reasons.push("eigenvalues: 未提供特征值 ⇒ 离开正规性的距离不可算".into());
        None
    } else {
        let sq_sum: f64 = request
            .eigenvalues
            .iter()
            .map(|pair| pair.first().copied().unwrap_or(0.0).powi(2) + pair.get(1).copied().unwrap_or(0.0).powi(2))
            .sum();
        match departure_from_normality(a.frobenius_sq(), sq_sum) {
            Ok(value) => Some(value),
            Err(error) => {
                status = "undetermined".into();
                reason = Some(error.reason().to_string());
                None
            }
        }
    };

    // 3. 预解范数与伪谱成员判定。
    let mut resolvent = None;
    let mut member = None;
    if let (Some(z), Some(eps)) = (request.z, request.eps) {
        match if request.spectral_norm {
            resolvent_norm_spectral(&a, z)
        } else {
            resolvent_norm_frobenius(&a, z)
        } {
            Ok(value) => {
                resolvent = Some(value);
                match pseudospectrum_contains(&a, z, eps, request.spectral_norm) {
                    Ok(inside) => member = Some(inside),
                    Err(error) => {
                        status = "undetermined".into();
                        reason = Some(error.reason().to_string());
                    }
                }
            }
            Err(error) => {
                status = "undetermined".into();
                reason = Some(error.reason().to_string());
            }
        }
    } else {
        reasons.push("z/eps: 未提供伪谱查询点 ⇒ 伪谱成员判定不可算".into());
    }
    conditions.insert("resolvent_norm".into(), json!(resolvent));
    conditions.insert("pseudospectrum_member".into(), json!(member));

    // 4. 幂有界性读数。
    let power_growth = match request.n_max {
        Some(n_max) => match power_boundedness(&a, n_max) {
            Ok(values) => Some(values),
            Err(error) => {
                status = "undetermined".into();
                reason = Some(error.reason().to_string());
                None
            }
        },
        None => {
            reasons.push("n_max: 未提供幂有界性扫描长度 ⇒ 幂读数不可算".into());
            None
        }
    };

    if status == "ready" && !reasons.is_empty() {
        status = "missing".into();
        reason = Some(reasons.join("；"));
    }

    Ok(EigenCondition {
        schema: SCHEMA_EIGEN_CONDITION.into(),
        condition_numbers,
        bauers_fike_bound: conditions
            .get("bauers_fike_bound")
            .and_then(|v| v.as_f64()),
        departure_from_normality: departure,
        resolvent_norm: resolvent,
        pseudospectrum_member: member,
        power_growth,
        norm,
        status,
        reason,
        provenance: json!({
            "estimator": "eigen_condition",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "condition_numbers": "eig_condition_number",
                "bauers_fike_bound": "eig_bauers_fike_bound",
                "departure_from_normality": "eig_departure_from_normality",
            },
            "note": "显式矩阵与特征向量上的闭式算术；不读 payload、不构造模型。\
                     矩阵求逆 / 谱范数（共享 SVD 内核）/ 预解范数 / 伪谱成员判定 / 幂有界性扫描\
                     是真算法或向量归约，公式语言未登记，由本 crate 单一实现",
        }),
    })
}

/// 请求端口的载荷标识。
pub fn eigen_condition_request_schema() -> &'static str {
    SCHEMA_EIGEN_CONDITION_REQUEST
}

