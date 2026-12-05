//! 公式求值的唯一入口：公式 id → 公共执行切片 [`atlas_compute::eval_scalar`]。
//!
//! 本 crate 的闭式读数（`μ*` / `σ` / PCE 方差 / 截断残差 / Sobol 份额）不在这里做算术：
//! 每个值都按 `crates/atlas-formula/formulas/uq.atlas` 的登记行，经公共执行切片取出。
//! `ExecFailure` → [`UqError`] 的映射在本 crate 只写这一次（与 `atlas-spectral` 的 W88 同一条路径）。

use atlas_formula::Value as FormulaValue;

use crate::uq::UqError;

/// 公共执行切片的路径标识：写进 `provenance.formula_eval.path`，便于对账。
pub(crate) const EVAL_PATH: &str = "atlas_compute::eval_scalar";

impl From<atlas_compute::ExecFailure> for UqError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        // 五个可区分原因接到本 crate 的三态：缺值 / 需后端原样保留；
        // 调用不成立、数学域外、非有限读数都落到 `undetermined`（本 crate 没有第四个状态）。
        match failure.kind() {
            "missing" => UqError::Missing(failure.reason().to_string()),
            "needs_backend" => UqError::NeedsBackend(failure.reason().to_string()),
            _ => UqError::Undetermined(failure.reason().to_string()),
        }
    }
}

/// 按公式 id 取标量（实参由调用方按登记行的形参顺序装配）。
pub(crate) fn scalar(name: &str, args: &[FormulaValue]) -> Result<f64, UqError> {
    atlas_compute::eval_scalar(name, args).map_err(UqError::from)
}

/// 全体标量实参 → 公式库实参（`sobol_share` / `pce_truncation_residual` 的形状）。
pub(crate) fn scalars(name: &str, args: &[f64]) -> Result<f64, UqError> {
    let values: Vec<FormulaValue> = args.iter().copied().map(FormulaValue::Scalar).collect();
    scalar(name, &values)
}

/// 一个秩 1 载荷 + 其余标量实参（`pce_variance` / `morris_mu_star` / `morris_sigma` 的形状）。
pub(crate) fn vector_with_scalars(
    name: &str,
    values: &[f64],
    tail: &[f64],
) -> Result<f64, UqError> {
    let mut args = Vec::with_capacity(1 + tail.len());
    args.push(FormulaValue::Vector(values.to_vec()));
    args.extend(tail.iter().copied().map(FormulaValue::Scalar));
    scalar(name, &args)
}

/// 一条读数来源回执：`(读数名, 公式 id, 值)` → `{reading, formula, value_bits}`。
///
/// 回执是**声明**：它记录这个字是从哪条登记行取出的、取出的位型是什么。与绑定表一起进
/// `provenance`，测试据此区分「经公式库求值」与「本地同式」——本地实现的回执不存在。
#[derive(Debug, Default)]
pub(crate) struct EvalReceipts {
    calls: Vec<serde_json::Value>,
}

impl EvalReceipts {
    /// 空回执。
    pub(crate) fn new() -> Self {
        Self { calls: Vec::new() }
    }

    /// 追加一条：读数名、公式 id、该读数的位型（十六进制，避免 JSON 数字丢位）。
    pub(crate) fn record(&mut self, reading: &str, formula: &str, value: f64) {
        self.calls.push(serde_json::json!({
            "reading": reading,
            "formula": formula,
            "value_bits": format!("{:016x}", value.to_bits()),
        }));
    }

    /// 回执载荷：路径 + 全部调用。
    pub(crate) fn into_value(self) -> serde_json::Value {
        serde_json::json!({
            "path": EVAL_PATH,
            "calls": self.calls,
        })
    }
}
