//! `atlas.weight_edit_program/1`：权重空间编辑程序（方向 × α + 保留约束 + 回滚锚点）。
//!
//! 编辑是**数据**：一条编辑 = 一个低秩方向（外积和）乘一个显式缩放 α，作用在
//! 声明的张量坐标上。程序把编辑按顺序组合，并携带：
//!
//! - **保留约束**：受保护输入行（行向量）。方向被投影到这些行张成空间的
//!   正交补上，使 `ΔW·x = 0` 对每条受保护行成立（闭式，非搜索）。
//! - **回滚锚点**：编辑前权重矩阵的内容摘要。执行方在应用前必须核对锚点，
//!   应用后保存逆程序（α 取负即逆，浮点求和次序差异由容差声明）。
//! - **漂移证书**：对每条受保护行给出 `‖ΔW·x‖₂` 的闭式上界与实算值；
//!   对任意输入给出 `‖ΔW·x‖₂ ≤ ‖ΔW‖_F·‖x‖₂` 的 Frobenius 界。
//!
//! # 权限与边界
//!
//! 本模块只**求值提案**：输出编辑后的矩阵数值、漂移证书与逆程序，全部
//! `authority = proposal`。它不写任何模型文件、不加载模型、不执行前向。
//! 把编辑后的矩阵写回工件是调用方（外部执行器）的动作，且必须先核对
//! `parent_digest` 与工件实际内容一致。
//!
//! 输入矩阵由调用方显式提供（row-major），与 `weights.spectrum` 同一纪律：
//! 不从 weight_index 推造 payload。缺矩阵 ⇒ 请求解析失败，不补 0。
//!
//! # 数学
//!
//! 方向 `D = Σₖ cₖ·uₖ vₖᵀ`（`u ∈ R^rows`，`v ∈ R^cols`）。保留投影用
//! 改进 Gram–Schmidt（两遍）把每个 `vₖ` 投影到受保护行的正交补：
//! `vₖ' = vₖ − Σⱼ (vₖ·qⱼ) qⱼ`，`{qⱼ}` 是受保护行的标准正交基。
//! 投影后 `ΔW = α·Σₖ cₖ·uₖ vₖ'ᵀ`，对每条受保护行 `x`：
//! `ΔW·x = α·Σₖ cₖ·uₖ (vₖ'·x) = 0`（浮点误差由证书实算值给出）。
//!
//! 组合语义：程序内编辑按声明顺序依次应用（后一条的 parent 是前一条的
//! 结果）。任务向量加减 = 同一张量上多条编辑的 α 符号与系数；逆程序 =
//! 全部编辑 α 取负、顺序颠倒。逐条编辑的 `delta_digest` 绑定方向与 α，
//! 不同父态的编辑不可混用（检查规则重算摘要）。

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::schema::{
    SCHEMA_WEIGHT_EDIT_DRIFT, SCHEMA_WEIGHT_EDIT_PROGRAM, SCHEMA_WEIGHT_EDIT_REQUEST,
    SCHEMA_WEIGHT_EDIT_RESULT,
};

/// 一条低秩外积项：`c · u vᵀ`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct RankOneTerm {
    /// 系数 c（可为负；任务向量减法用负系数）。
    pub coefficient: f64,
    /// 左向量 u，长度 = 目标张量行数。
    pub u: Vec<f64>,
    /// 右向量 v，长度 = 目标张量列数。
    pub v: Vec<f64>,
}

/// 一条编辑：方向（外积和）× 显式缩放 α，作用在一个张量坐标。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct WeightEdit {
    /// 编辑 id（程序内唯一，供步骤引用与逆程序定位）。
    pub id: String,
    /// 目标张量名（HF 命名定位符；语义由寻址证书背书，不靠名字猜）。
    pub target: String,
    /// 缩放 α。0 是合法的空编辑（证书仍要成立）。
    pub alpha: f64,
    /// 方向项。空列表 ⇒ ΔW = 0（合法，证书为 0）。
    pub terms: Vec<RankOneTerm>,
    /// 提出者（可选，记录由哪个 Agent/人提出）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actor: Option<String>,
    /// 理由（可选，记录为什么做这条编辑）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// 保留约束：受保护输入行（每行长度 = 目标张量列数）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct PreservationConstraint {
    /// 约束 id。
    pub id: String,
    /// 这些行属于哪个张量坐标（必须与某条编辑的 target 一致才有意义）。
    pub target: String,
    /// 受保护行，row-major 扁平存储。
    pub rows: Vec<f64>,
    /// 行数。
    pub row_count: usize,
    /// 行宽（= 目标张量列数）。
    pub row_width: usize,
    /// 行的来源说明（测量 session / 夹具指针；不解释语义）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<String>,
}

/// 编辑程序请求：父矩阵 + 编辑序列 + 保留约束 + 数值口径。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct WeightEditRequest {
    /// 固定为 [`SCHEMA_WEIGHT_EDIT_REQUEST`]。
    pub schema: String,
    /// 程序 id。
    pub id: String,
    /// 目标张量名（单张量程序；多张量程序由调用方拆成多个请求）。
    pub target: String,
    /// 父矩阵，row-major。
    pub parent_matrix: Vec<f64>,
    /// 行数。
    pub rows: usize,
    /// 列数。
    pub cols: usize,
    /// 父矩阵内容摘要（`sha256:<hex>`，由调用方对工件实际字节计算）。
    /// 本模块重算 row-major f64 字节的摘要并核对；不一致 ⇒ 拒绝求值。
    pub parent_digest: String,
    /// 编辑序列（按声明顺序应用）。
    pub edits: Vec<WeightEdit>,
    /// 保留约束（可选；缺省 = 无保留要求，证书只给 Frobenius 界）。
    #[serde(default)]
    pub preservation: Vec<PreservationConstraint>,
    /// 漂移证书容差（绝对值；由调用方声明，不写默认）。
    pub drift_tolerance: f64,
    /// 浮点比较容差（摘要核对之外的数值一致性；由调用方声明）。
    pub numeric_tolerance: f64,
}

/// 一条编辑的漂移证书。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct DriftCertificate {
    /// 对应的编辑 id。
    pub edit_id: String,
    /// 目标张量名。
    pub target: String,
    /// `‖ΔW‖_F`（投影后、乘 α 后的实际 Frobenius 范数）。
    pub delta_frobenius: f64,
    /// 每条受保护行的 `‖ΔW·x‖₂` 实算值（顺序与约束行一致）。
    pub protected_row_drifts: Vec<f64>,
    /// 受保护行漂移上界（闭式：`|α|·Σ|cₖ|·‖uₖ‖₂·|vₖ'·x|` 的逐行最大值；
    /// 投影正确时该值为浮点残量级）。
    pub protected_drift_bound: f64,
    /// 任意输入的全局界系数：`‖ΔW·x‖₂ ≤ delta_frobenius·‖x‖₂`。
    pub global_bound_coefficient: f64,
    /// 证书是否满足声明容差。
    pub within_tolerance: bool,
}

/// 编辑程序求值结果（authority = proposal）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct WeightEditResult {
    /// 固定为 [`SCHEMA_WEIGHT_EDIT_RESULT`]。
    pub schema: String,
    /// 权限：永远是 proposal。执行由调用方决定。
    pub authority: String,
    /// 程序 id（与请求一致）。
    pub id: String,
    /// 目标张量名。
    pub target: String,
    /// 父矩阵摘要（重算核对后的值）。
    pub parent_digest: String,
    /// 编辑后矩阵摘要（row-major f64 字节）。
    pub result_digest: String,
    /// 编辑后矩阵，row-major。
    pub result_matrix: Vec<f64>,
    /// 行数。
    pub rows: usize,
    /// 列数。
    pub cols: usize,
    /// 逐编辑漂移证书。
    pub certificates: Vec<DriftCertificate>,
    /// 全部证书是否满足容差。
    pub all_within_tolerance: bool,
    /// 逆程序（α 取负、顺序颠倒；parent 换成本结果的摘要）。
    pub inverse: WeightEditProgram,
    /// 实际应用的编辑数。
    pub applied_edits: usize,
    /// 投影消耗的受保护行数（去重后进入正交基的行数）。
    pub preserved_rows_used: usize,
    /// 源请求（完整回嵌，使产物可被 `atlas check` 独立重放，不依赖调用现场）。
    pub source_request: WeightEditRequest,
    /// 正向程序（与逆程序同形；跨任务引用 `result --value` 导出后可直接
    /// `to_request` 重放，口径随程序走）。
    pub program: WeightEditProgram,
}

/// 可回滚的编辑程序（逆程序与跨任务引用共用此形状）。
///
/// 程序携带完整数值口径，因此可以**直接**转成 [`WeightEditRequest`]：
/// 调用方只需补上当前矩阵数值（`parent_matrix`），即可重放或回滚，
/// 不需要重新声明容差——口径随程序走，跨 Agent 交接不丢。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct WeightEditProgram {
    /// 固定为 [`SCHEMA_WEIGHT_EDIT_PROGRAM`]。
    pub schema: String,
    /// 程序 id。
    pub id: String,
    /// 目标张量名。
    pub target: String,
    /// 应用前的父矩阵摘要（回滚锚点）。
    pub parent_digest: String,
    /// 编辑序列。
    pub edits: Vec<WeightEdit>,
    /// 保留约束（逆程序继承原约束：零空间投影对 −α 同样成立）。
    pub preservation: Vec<PreservationConstraint>,
    /// 漂移证书容差（随程序携带）。
    pub drift_tolerance: f64,
    /// 浮点比较容差（随程序携带）。
    pub numeric_tolerance: f64,
}

impl WeightEditProgram {
    /// 用当前矩阵数值把程序转成可求值请求。摘要必须与程序锚点一致，
    /// 否则求值会拒绝（回滚锚点核对）。
    pub fn to_request(&self, parent_matrix: Vec<f64>, rows: usize, cols: usize) -> WeightEditRequest {
        WeightEditRequest {
            schema: SCHEMA_WEIGHT_EDIT_REQUEST.into(),
            id: self.id.clone(),
            target: self.target.clone(),
            parent_matrix,
            rows,
            cols,
            parent_digest: self.parent_digest.clone(),
            edits: self.edits.clone(),
            preservation: self.preservation.clone(),
            drift_tolerance: self.drift_tolerance,
            numeric_tolerance: self.numeric_tolerance,
        }
    }
}

/// 求值失败（结构化原因，不吞错）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct EditError {
    /// 错误类别。
    pub kind: String,
    /// 具体说明。
    pub detail: String,
}

/// 漂移证书的独立产物形状（供 `atlas check` 单独消费）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct WeightEditDrift {
    /// 固定为 [`SCHEMA_WEIGHT_EDIT_DRIFT`]。
    pub schema: String,
    /// 程序 id。
    pub id: String,
    /// 目标张量名。
    pub target: String,
    /// 父矩阵摘要。
    pub parent_digest: String,
    /// 结果矩阵摘要。
    pub result_digest: String,
    /// 逐编辑证书。
    pub certificates: Vec<DriftCertificate>,
    /// 声明容差。
    pub drift_tolerance: f64,
    /// 全部证书是否满足容差。
    pub all_within_tolerance: bool,
}

// ---------------------------------------------------------------------------
// 求值
// ---------------------------------------------------------------------------

/// row-major f64 矩阵的内容摘要（与执行方对工件张量的摘要口径一致：
/// 小端 f64 字节序列的 SHA-256，前缀 `sha256:`）。
pub fn matrix_digest(matrix: &[f64]) -> String {
    let mut bytes = Vec::with_capacity(matrix.len() * 8);
    for value in matrix {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    atlas_digest::sha256_prefixed(&bytes)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// 改进 Gram–Schmidt（两遍）：把受保护行变成标准正交基。
/// 零行与数值秩亏行被跳过（计入 `skipped`），不产生 NaN。
fn orthonormal_basis(rows: &[f64], row_count: usize, width: usize, tol: f64) -> (Vec<Vec<f64>>, usize) {
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let mut skipped = 0usize;
    for r in 0..row_count {
        let mut v = rows[r * width..(r + 1) * width].to_vec();
        let initial = norm(&v);
        if initial <= tol {
            skipped += 1;
            continue;
        }
        for _ in 0..2 {
            for q in &basis {
                let c = dot(&v, q);
                for (vi, qi) in v.iter_mut().zip(q) {
                    *vi -= c * qi;
                }
            }
        }
        let n = norm(&v);
        if n <= tol * initial.max(1.0) {
            skipped += 1;
            continue;
        }
        for vi in &mut v {
            *vi /= n;
        }
        basis.push(v);
    }
    (basis, skipped)
}

/// 把方向项的右向量投影到受保护行正交补。
fn project_terms(terms: &[RankOneTerm], basis: &[Vec<f64>]) -> Vec<RankOneTerm> {
    terms
        .iter()
        .map(|term| {
            let mut v = term.v.clone();
            for q in basis {
                let c = dot(&v, q);
                for (vi, qi) in v.iter_mut().zip(q) {
                    *vi -= c * qi;
                }
            }
            RankOneTerm { coefficient: term.coefficient, u: term.u.clone(), v }
        })
        .collect()
}

/// 求值一个编辑程序。失败返回结构化 [`EditError`]，不产生部分结果。
pub fn evaluate_edit_program(request: &WeightEditRequest) -> Result<WeightEditResult, EditError> {
    let err = |kind: &str, detail: String| EditError { kind: kind.into(), detail };

    if request.schema != SCHEMA_WEIGHT_EDIT_REQUEST {
        return Err(err("schema", format!("期望 {SCHEMA_WEIGHT_EDIT_REQUEST}，得到 {}", request.schema)));
    }
    if request.rows == 0 || request.cols == 0 {
        return Err(err("shape", "rows/cols 必须为正".into()));
    }
    if request.parent_matrix.len() != request.rows * request.cols {
        return Err(err("shape", format!(
            "parent_matrix 长度 {} 与 {}×{} 不一致",
            request.parent_matrix.len(), request.rows, request.cols
        )));
    }
    if !request.drift_tolerance.is_finite() || request.drift_tolerance < 0.0 {
        return Err(err("caliber", "drift_tolerance 必须是非负有限值".into()));
    }
    if !request.numeric_tolerance.is_finite() || request.numeric_tolerance <= 0.0 {
        return Err(err("caliber", "numeric_tolerance 必须是正有限值".into()));
    }
    let recomputed = matrix_digest(&request.parent_matrix);
    if recomputed != request.parent_digest {
        return Err(err("digest", format!(
            "parent_digest 与矩阵内容不一致：声明 {}，重算 {recomputed}",
            request.parent_digest
        )));
    }
    if request.edits.is_empty() {
        return Err(err("program", "编辑序列为空；空程序不构成提案".into()));
    }
    let mut seen_ids = std::collections::BTreeSet::new();
    for edit in &request.edits {
        if edit.target != request.target {
            return Err(err("target", format!("编辑 {} 的 target {} 与程序 target {} 不一致", edit.id, edit.target, request.target)));
        }
        if !seen_ids.insert(edit.id.clone()) {
            return Err(err("program", format!("编辑 id 重复：{}", edit.id)));
        }
        if !edit.alpha.is_finite() {
            return Err(err("numeric", format!("编辑 {} 的 α 非有限", edit.id)));
        }
        for (k, term) in edit.terms.iter().enumerate() {
            if term.u.len() != request.rows || term.v.len() != request.cols {
                return Err(err("shape", format!(
                    "编辑 {} 第 {k} 项向量长度与 {}×{} 不一致", edit.id, request.rows, request.cols
                )));
            }
            if !term.coefficient.is_finite()
                || term.u.iter().any(|x| !x.is_finite())
                || term.v.iter().any(|x| !x.is_finite())
            {
                return Err(err("numeric", format!("编辑 {} 第 {k} 项含非有限值", edit.id)));
            }
        }
    }
    for constraint in &request.preservation {
        if constraint.target != request.target {
            return Err(err("target", format!("约束 {} 的 target 与程序不一致", constraint.id)));
        }
        if constraint.row_width != request.cols {
            return Err(err("shape", format!("约束 {} 行宽 {} ≠ 列数 {}", constraint.id, constraint.row_width, request.cols)));
        }
        if constraint.rows.len() != constraint.row_count * constraint.row_width {
            return Err(err("shape", format!("约束 {} 行数与存储长度不一致", constraint.id)));
        }
        if constraint.rows.iter().any(|x| !x.is_finite()) {
            return Err(err("numeric", format!("约束 {} 含非有限值", constraint.id)));
        }
    }

    // 合并全部受保护行，建一次正交基（共享分解，不逐编辑重复）。
    let total_rows: usize = request.preservation.iter().map(|c| c.row_count).sum();
    let mut all_rows = Vec::with_capacity(total_rows * request.cols);
    for constraint in &request.preservation {
        all_rows.extend_from_slice(&constraint.rows);
    }
    let (basis, _skipped) = orthonormal_basis(&all_rows, total_rows, request.cols, request.numeric_tolerance);

    let mut matrix = request.parent_matrix.clone();
    let mut certificates = Vec::new();
    let mut inverse_edits = Vec::new();

    for edit in &request.edits {
        let projected = project_terms(&edit.terms, &basis);
        // ΔW 显式装配（rows×cols），证书与结果共用同一份数值。
        let mut delta = vec![0.0f64; request.rows * request.cols];
        for term in &projected {
            let scale = edit.alpha * term.coefficient;
            for i in 0..request.rows {
                let ui = scale * term.u[i];
                for j in 0..request.cols {
                    delta[i * request.cols + j] += ui * term.v[j];
                }
            }
        }
        let delta_frobenius = norm(&delta);

        // 逐受保护行实算漂移 + 闭式上界。
        let mut row_drifts = Vec::with_capacity(total_rows);
        let mut bound: f64 = 0.0;
        for r in 0..total_rows {
            let x = &all_rows[r * request.cols..(r + 1) * request.cols];
            let mut drift = 0.0f64;
            for i in 0..request.rows {
                let s: f64 = delta[i * request.cols..(i + 1) * request.cols]
                    .iter().zip(x).map(|(d, xv)| d * xv).sum();
                drift += s * s;
            }
            let drift = drift.sqrt();
            row_drifts.push(drift);
            // 闭式界：|α|·Σ|cₖ|·‖uₖ‖·|vₖ'·x|（三角不等式，逐项）。
            let mut term_bound = 0.0f64;
            for term in &projected {
                term_bound += edit.alpha.abs() * term.coefficient.abs() * norm(&term.u) * dot(&term.v, x).abs();
            }
            bound = bound.max(term_bound);
        }
        let within = delta_frobenius.is_finite()
            && row_drifts.iter().all(|d| d.is_finite() && *d <= request.drift_tolerance)
            && bound <= request.drift_tolerance;
        certificates.push(DriftCertificate {
            edit_id: edit.id.clone(),
            target: edit.target.clone(),
            delta_frobenius,
            protected_row_drifts: row_drifts,
            protected_drift_bound: bound,
            global_bound_coefficient: delta_frobenius,
            within_tolerance: within,
        });

        for (m, d) in matrix.iter_mut().zip(&delta) {
            *m += d;
        }
        let mut inverse_edit = edit.clone();
        inverse_edit.alpha = -edit.alpha;
        inverse_edits.push(inverse_edit);
    }

    if matrix.iter().any(|x| !x.is_finite()) {
        return Err(err("numeric", "编辑后矩阵含非有限值；提案被拒绝".into()));
    }

    let result_digest = matrix_digest(&matrix);
    let all_within = certificates.iter().all(|c| c.within_tolerance);
    inverse_edits.reverse();
    let inverse = WeightEditProgram {
        schema: SCHEMA_WEIGHT_EDIT_PROGRAM.into(),
        id: format!("{}-inverse", request.id),
        target: request.target.clone(),
        parent_digest: result_digest.clone(),
        edits: inverse_edits,
        preservation: request.preservation.clone(),
        drift_tolerance: request.drift_tolerance,
        numeric_tolerance: request.numeric_tolerance,
    };

    Ok(WeightEditResult {
        schema: SCHEMA_WEIGHT_EDIT_RESULT.into(),
        authority: "proposal".into(),
        id: request.id.clone(),
        target: request.target.clone(),
        parent_digest: recomputed,
        result_digest,
        result_matrix: matrix,
        rows: request.rows,
        cols: request.cols,
        certificates,
        all_within_tolerance: all_within,
        inverse,
        applied_edits: request.edits.len(),
        preserved_rows_used: basis.len(),
        source_request: request.clone(),
        program: WeightEditProgram {
            schema: SCHEMA_WEIGHT_EDIT_PROGRAM.into(),
            id: request.id.clone(),
            target: request.target.clone(),
            parent_digest: request.parent_digest.clone(),
            edits: request.edits.clone(),
            preservation: request.preservation.clone(),
            drift_tolerance: request.drift_tolerance,
            numeric_tolerance: request.numeric_tolerance,
        },
    })
}

/// 从求值结果提取独立漂移证书产物。
pub fn drift_artifact(request: &WeightEditRequest, result: &WeightEditResult) -> WeightEditDrift {
    WeightEditDrift {
        schema: SCHEMA_WEIGHT_EDIT_DRIFT.into(),
        id: result.id.clone(),
        target: result.target.clone(),
        parent_digest: result.parent_digest.clone(),
        result_digest: result.result_digest.clone(),
        certificates: result.certificates.clone(),
        drift_tolerance: request.drift_tolerance,
        all_within_tolerance: result.all_within_tolerance,
    }
}

/// 检查规则核：重算程序求值并核对结果自洽（供 `weights.edit_sound` 调用）。
/// 返回违例列表；空 = 通过。规则不信任结果里的手填字段。
pub fn edit_result_violations(request: &WeightEditRequest, result: &WeightEditResult) -> Vec<String> {
    let mut violations = Vec::new();
    if result.authority != "proposal" {
        violations.push(format!("authority 必须是 proposal，得到 {}", result.authority));
    }
    match evaluate_edit_program(request) {
        Err(error) => violations.push(format!("请求重算失败：{}: {}", error.kind, error.detail)),
        Ok(recomputed) => {
            if recomputed.result_digest != result.result_digest {
                violations.push("result_digest 与重算不一致".into());
            }
            if recomputed.parent_digest != result.parent_digest {
                violations.push("parent_digest 与重算不一致".into());
            }
            if recomputed.applied_edits != result.applied_edits {
                violations.push("applied_edits 与重算不一致".into());
            }
            if recomputed.all_within_tolerance != result.all_within_tolerance {
                violations.push("all_within_tolerance 与重算不一致".into());
            }
            if recomputed.certificates.len() != result.certificates.len() {
                violations.push("证书数量与编辑数不一致".into());
            } else {
                for (a, b) in recomputed.certificates.iter().zip(&result.certificates) {
                    if a.edit_id != b.edit_id {
                        violations.push(format!("证书 edit_id 次序不一致：{} vs {}", a.edit_id, b.edit_id));
                    }
                    if (a.delta_frobenius - b.delta_frobenius).abs() > request.numeric_tolerance {
                        violations.push(format!("编辑 {} 的 delta_frobenius 与重算不一致", a.edit_id));
                    }
                    if a.within_tolerance != b.within_tolerance {
                        violations.push(format!("编辑 {} 的 within_tolerance 与重算不一致", a.edit_id));
                    }
                }
            }
            if recomputed.inverse != result.inverse {
                violations.push("inverse 程序与重算不一致（α 取负、顺序颠倒、锚点换结果摘要）".into());
            }
            let max_diff = recomputed.result_matrix.iter().zip(&result.result_matrix)
                .map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
            if max_diff > request.numeric_tolerance {
                violations.push(format!("result_matrix 与重算最大差 {max_diff} 超过容差"));
            }
        }
    }
    violations
}

/// 把结果转成 JSON Value（装配序列化共用）。
pub fn result_value(result: &WeightEditResult) -> Value {
    serde_json::to_value(result).expect("weight edit result is JSON serializable")
}

#[cfg(test)]
mod tests;