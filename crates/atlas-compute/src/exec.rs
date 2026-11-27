//! 使用公共公式求值器计算操作结果。
//!
//! 迁移到公式求值器的每个模板 crate 都各自抄过一份「`library().eval` 的四分支映射 +
//! 三条原因码」，于是同一个执行语义有几十份实现，改一处要改几十处。本模块是那份语义的
//! **唯一实现**：模板 crate 只把自己的错误类型接上来（一个 `From`），不再重写分支。
//!
//! 边界（不做什么）：
//! - **不新增每个 operation 一个业务入口**：这里只有「绑定端口 → 取公式值」这一条公共路径，
//!   operation 身份仍由 assembly 的 catalog 声明。
//! - **不替调用方判定域**：`n=0`、`δ∉(0,1)` 这类事实仍由 crate 自己校验并产
//!   `missing`/`undetermined`；本模块只把调用方**声明**的端口状态翻译成可区分原因。
//! - **不悄悄改读数**：[`eval_scalar`] 原样交出求值器的值（含非有限），与迁移前的
//!   逐 crate 助手逐字同口径；要有限性守卫的调用点显式用 [`eval_finite_scalar`]。
//!
//! 五类原因（[`ExecFailure::kind`]）各有真实生产者，不是摆设：
//! `invalid_input` ← 公式未登记 / 元数·轴·单位·语法错；`missing` ← 端口声明缺值；
//! `needs_backend` ← 端口声明需要外部内核；`undetermined` ← 公式求值域外失败；
//! `numerical_failure` ← 显式有限性守卫下的非有限读数。

use std::fmt;

use atlas_formula::{library, Value};

/// 公共执行失败：五个**可区分**原因，不把所有失败压成一个字符串。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecFailure {
    /// 调用本身不成立：公式未登记、元数/轴/单位/语法错。
    InvalidInput(String),
    /// 必需输入端口没有值（调用方声明的事实，不是猜的 0）。
    Missing(String),
    /// 该端口需要外部内核/后端才能取值。
    NeedsBackend(String),
    /// 数学不适用：公式在域外求值失败，读数不可给。
    Undetermined(String),
    /// 求值给出了非有限读数，而调用点要求有限。
    NumericalFailure(String),
}

impl ExecFailure {
    /// 原因类别（开放词表的五个固定名，供 provenance 与 CLI 分诊）。
    pub fn kind(&self) -> &'static str {
        match self {
            Self::InvalidInput(_) => "invalid_input",
            Self::Missing(_) => "missing",
            Self::NeedsBackend(_) => "needs_backend",
            Self::Undetermined(_) => "undetermined",
            Self::NumericalFailure(_) => "numerical_failure",
        }
    }

    /// 具名说明（保留迁移前逐 crate 助手的原因码原文，便于既有断言与日志对账）。
    pub fn reason(&self) -> &str {
        match self {
            Self::InvalidInput(text)
            | Self::Missing(text)
            | Self::NeedsBackend(text)
            | Self::Undetermined(text)
            | Self::NumericalFailure(text) => text,
        }
    }
}

impl fmt::Display for ExecFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "[{}] {}", self.kind(), self.reason())
    }
}

impl std::error::Error for ExecFailure {}

/// 端口取值状态：由调用方**声明**，本模块不替它猜。
#[derive(Debug, Clone, PartialEq)]
pub enum PortValue {
    /// 已有读数（原样交出，不做换算）。
    Read(Value),
    /// 必需端口缺值。
    Missing,
    /// 该端口要靠外部内核/后端才能取值。
    NeedsBackend(String),
}

/// 输入端口到公式变量的绑定（替代模板 crate 的重复解码代码）。
#[derive(Debug, Clone, PartialEq)]
pub struct PortBinding {
    /// 请求侧端口名（调用方的口径）。
    pub port: String,
    /// 公式侧变量名（登记行的形参名）。
    pub variable: String,
    /// 该端口的取值状态。
    pub value: PortValue,
}

/// 把求值器结果映射成公共执行失败——**这份映射只在这里实现一次**。
///
/// 分类按 `FormulaError.kind`：`unknown_name`/`arity`/`axis`/`unit`/`syntax` 是调用不成立
/// （`invalid_input`）；`value` 是数学域外（`undetermined`）。原因码原文与迁移前逐 crate
/// 助手一致（`formula_{name}_eval: {error:?}`），不为了分类改日志口径。
fn classify(name: &str, error: &atlas_formula::FormulaError) -> ExecFailure {
    let reason = format!("formula_{name}_eval: {error:?}");
    match error.kind {
        "unknown_name" | "arity" | "axis" | "unit" | "syntax" => ExecFailure::InvalidInput(reason),
        _ => ExecFailure::Undetermined(reason),
    }
}

/// 按公式 id 取值（任意秩）。公式未登记是 `invalid_input`，不是「大概是 0」。
pub fn eval_value(name: &str, args: &[Value]) -> Result<Value, ExecFailure> {
    match library().eval(name, args) {
        Some(Ok(value)) => Ok(value),
        Some(Err(error)) => Err(classify(name, &error)),
        None => Err(ExecFailure::InvalidInput(format!(
            "formula_{name}_unregistered: 公式未登记"
        ))),
    }
}

/// 按公式 id 取标量。返回非标量是 `invalid_input`（绑定与登记行形状不符）。
///
/// 公式库先拒绝非有限结果；本函数保留求值器返回的失败原因。
pub fn eval_scalar(name: &str, args: &[Value]) -> Result<f64, ExecFailure> {
    match eval_value(name, args)? {
        Value::Scalar(value) => Ok(value),
        other => Err(ExecFailure::InvalidInput(format!(
            "formula_{name}_not_scalar: 公式返回非标量 {other:?}"
        ))),
    }
}

/// 取标量并要求有限：非有限读数具名 `numerical_failure`，不冒充可用值。
pub fn eval_finite_scalar(name: &str, args: &[Value]) -> Result<f64, ExecFailure> {
    let value = eval_scalar(name, args)?;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(ExecFailure::NumericalFailure(format!(
            "formula_{name}_non_finite: 读数 {value} 非有限"
        )))
    }
}

/// 取一维数组（秩 1）。返回其他秩是 `invalid_input`。
pub fn eval_vector(name: &str, args: &[Value]) -> Result<Vec<f64>, ExecFailure> {
    match eval_value(name, args)? {
        Value::Vector(values) => Ok(values),
        other => Err(ExecFailure::InvalidInput(format!(
            "formula_{name}_not_vector: 公式返回非一维数组 {other:?}"
        ))),
    }
}

/// 按绑定顺序装配公式实参：缺值/需后端在此具名失败，**不补 0、不跳过端口**。
///
/// 顺序即公式登记行的形参顺序；端口名与变量名都来自调用方声明，本模块不硬编码词表。
pub fn bind_args(bindings: &[PortBinding]) -> Result<Vec<Value>, ExecFailure> {
    let mut args = Vec::with_capacity(bindings.len());
    for binding in bindings {
        if binding.port.trim().is_empty() || binding.variable.trim().is_empty() {
            return Err(ExecFailure::InvalidInput(format!(
                "port_binding_empty: 端口 `{}` → 变量 `{}` 不得为空名",
                binding.port, binding.variable
            )));
        }
        match &binding.value {
            PortValue::Read(value) => args.push(value.clone()),
            PortValue::Missing => {
                return Err(ExecFailure::Missing(format!(
                    "port_{}_missing: 端口 `{}`（公式变量 `{}`）缺值",
                    binding.port, binding.port, binding.variable
                )))
            }
            PortValue::NeedsBackend(backend) => {
                return Err(ExecFailure::NeedsBackend(format!(
                    "port_{}_needs_backend: 端口 `{}`（公式变量 `{}`）需要 {backend}",
                    binding.port, binding.port, binding.variable
                )))
            }
        }
    }
    Ok(args)
}

/// 公共执行路径：绑定端口 → 经求值器取公式值。一次调用，不分业务入口。
pub fn execute(name: &str, bindings: &[PortBinding]) -> Result<Value, ExecFailure> {
    eval_value(name, &bind_args(bindings)?)
}

#[cfg(test)]
mod tests;
