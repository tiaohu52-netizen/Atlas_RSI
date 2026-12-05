//! 求值：通用 AST 解释器 + 数学原语内核。
//!
//! 这里**没有任何具体算子名**（不出现 `slice_norm` 之类）：具体量由公式库定义，
//! 本模块只认识加法、除法、点积、范数所需的通用原语，以及设计 §2.1 的张量原语
//! （按轴归约、softmax / log_softmax、命名轴缩并、gather / argmax、where、索引切片）。
//! 零分母、负数开方、非有限结果、越界索引一律报错，不把 NaN / Inf 当读数、不钳位、
//! 不补默认值。
//!
//! 形状口径：所有秩 ≥ 1 的内核经 [`crate::Value::to_tensor`] 走同一条行主序实现，
//! 结果在轴数 ≤ 2 且全部匿名时降回 `Scalar` / `Vector` / `Matrix`——旧调用点拿到的
//! 载荷形态不变；全体归约的求和顺序与旧逐元素实现逐位一致。命名轴按运行时
//! `Tensor.axes` 查找，查不到是 `axis` 类错误，不按位置猜。

use std::collections::BTreeMap;

use crate::ast::{BinOp, Expr};
use crate::check::AXIS_KERNELS;
use crate::tensor;
use crate::{Compiled, FormulaError, Library, Rank, Tensor, Value};

mod kernels;

use self::kernels::builtin;

/// 原语名不能被用户公式遮蔽，否则检查与求值可能选择不同的定义。
///
/// 这里是**数学原语内核集合**，不是算子白名单：`sum` / `mean` / `median` 是同一条
/// 类型规则（数组归约为元素单位）下的三个内核归约；`min` / `max` 兼作二元标量
/// 选择与单数组归约；`softmax` / `contract` / `gather` 等是对任意秩与命名轴成立的
/// 数学原语。具体算子（估计量、熵、NLL……）的名字一律住在公式数据里
/// （`formulas/*.atlas`），不在这里。
pub(crate) const BUILTINS: &[&str] = &[
    "sum", "mean", "median", "dot", "sqrt", "abs", "min", "max", "clamp", "size",
    "norm_rows", "norm_cols", "mean_axis0", "var_axis0", "count_zero", "count_true", "eigvalsh", "sort_desc",
    "svdvals", "row_span_residual",
    "prod", "log", "log1p", "exp", "sin", "cos",
    "pow", "softmax", "log_softmax", "norm", "contract", "matmul", "gather", "argmax", "where",
];

/// 数组 / 核原语：区间与 AD 没有秩标量规则，但仍必须在 BUILTINS 内。
///
/// 这是 `interval` 与 `ad` 的**唯一**来源；新增数组原语只改这里和求值内核，
/// 不再各抄一份 `matches!` 名单。
pub(crate) const ARRAY_KERNELS: &[&str] = &[
    "sum", "mean", "median", "dot", "size", "count_zero", "count_true", "prod", "norm",
    "sort_desc", "eigvalsh", "svdvals", "row_span_residual", "norm_rows", "norm_cols", "mean_axis0", "var_axis0", "softmax",
    "log_softmax", "contract", "matmul", "gather", "argmax", "where",
];

/// 求值一条已编译公式。
pub fn eval_compiled(
    compiled: &Compiled,
    args: &[Value],
    lib: &Library,
) -> Result<Value, FormulaError> {
    // 顶层调用与公式内调用共用同一套提升规则。
    if lifts(compiled, args) {
        return lift_call(compiled, args, lib);
    }
    let env = bind_args(compiled, args)?;
    eval_expr(&compiled.formula.body, &env, lib)
}

/// 是否需要按元素提升：所有参数都是标量、而实参里有数组。
fn lifts(compiled: &Compiled, args: &[Value]) -> bool {
    compiled
        .formula
        .params
        .iter()
        .all(|param| param.ty.rank == crate::Rank::Scalar)
        && args
            .iter()
            .any(|value| value.rank() != crate::Rank::Scalar)
}

/// 把实参绑进环境；命名轴声明在这里落到运行时载荷上：
/// 参数声明了轴名而载荷是匿名 `Vector` / `Matrix` 时，按声明顺序补上名字
/// （外部执行器说不出名字的载荷，由公式自己的声明提供名字）。
fn bind_args<'a>(
    compiled: &'a Compiled,
    args: &[Value],
) -> Result<BTreeMap<&'a str, Value>, FormulaError> {
    let params = &compiled.formula.params;
    if args.len() != params.len() {
        return Err(FormulaError::new(
            "arity",
            usize::MAX,
            format!(
                "公式 `{}` 需要 {} 个参数，收到 {}",
                compiled.formula.name,
                params.len(),
                args.len()
            ),
        ));
    }
    for (index, (param, value)) in params.iter().zip(args).enumerate() {
        if (param.ty.rank == crate::Rank::Scalar && value.rank() != crate::Rank::Scalar)
            || !param.ty.rank.accepts(value.rank())
        {
            return Err(FormulaError::new(
                "value",
                usize::MAX,
                format!(
                    "公式 `{}` 的第 {index} 个参数需要{}，收到{}",
                    compiled.formula.name,
                    param.ty.rank.label(),
                    value.rank_label()
                ),
            ));
        }
        if let Value::Matrix { rows, cols, data } = value {
            if rows.checked_mul(*cols) != Some(data.len()) {
                return Err(FormulaError::new("value", usize::MAX, "矩阵声明形状与元素数不一致"));
            }
        }
        if let Value::Tensor(tensor) = value {
            tensor::check_tensor(tensor, "张量载荷")?;
        }
        if !is_finite(value) {
            return Err(FormulaError::new(
                "value",
                usize::MAX,
                format!("公式 `{}` 的第 {index} 个参数含 NaN / Inf，不能当作读数", compiled.formula.name),
            ));
        }
    }
    Ok(params
        .iter()
        .map(|param| (param.name.as_str(), param))
        .zip(args.iter().cloned())
        .map(|((name, param), value)| (name, name_axes(value, &param.ty.axes)))
        .collect())
}

/// 参数声明了命名轴、载荷还没有名字时，按声明顺序贴名字（不改任何数值与形状）。
fn name_axes(value: Value, declared: &[String]) -> Value {
    if declared.iter().all(|name| name.is_empty()) || matches!(value, Value::Scalar(_)) {
        return value;
    }
    let tensor = value.to_tensor();
    if tensor.axes.len() != declared.len() || tensor.axes.iter().any(|axis| axis.name.is_some()) {
        return Value::Tensor(tensor);
    }
    Value::Tensor(Tensor {
        axes: tensor
            .axes
            .iter()
            .zip(declared)
            .map(|(axis, name)| crate::Axis {
                name: if name.is_empty() { None } else { Some(name.clone()) },
                len: axis.len,
            })
            .collect(),
        data: tensor.data,
    })
}

/// 求值时的实参槽位：值或轴名（与检查端同一形态）。
enum EvalArg {
    Value(Value),
    Axis(String),
}

impl EvalArg {
    fn value(&self, name: &str, position: usize) -> Result<&Value, FormulaError> {
        match self {
            Self::Value(value) => Ok(value),
            Self::Axis(axis) => Err(FormulaError::new(
                "axis",
                usize::MAX,
                format!(
                    "`{name}` 第 {position} 参数需要值，收到轴名 `{axis}`；轴名只作为归约 / 缩并的轴实参"
                ),
            )),
        }
    }

    /// 该槽位是轴名则取出；是值则按 `axis` 类错误拒绝（轴名不能由值代替）。
    fn axis(&self, name: &str, position: usize) -> Result<Option<&str>, FormulaError> {
        match self {
            Self::Axis(axis) => Ok(Some(axis)),
            Self::Value(_) => Err(FormulaError::new(
                "axis",
                usize::MAX,
                format!(
                    "`{name}` 第 {position} 参数需要轴名（公式形状里绑定的名字）；\
                     不接受值或数字位置代替，匿名轴也不按位置猜"
                ),
            )),
        }
    }
}

/// 可选轴槽位：槽位不存在 = 省略（全体归约）；轴名 = 取出；值 = 错误。
fn axis_of<'a>(args: &'a [EvalArg], name: &str, position: usize) -> Result<Option<&'a str>, FormulaError> {
    match args.get(position) {
        Some(arg) => arg.axis(name, position),
        None => Ok(None),
    }
}

fn eval_expr(
    expr: &Expr,
    env: &BTreeMap<&str, Value>,
    lib: &Library,
) -> Result<Value, FormulaError> {
    match expr {
        Expr::Number(value, _) => Ok(Value::Scalar(*value)),
        Expr::Var(name) => env.get(name.as_str()).cloned().ok_or_else(|| {
            FormulaError::new(
                "unknown_name",
                usize::MAX,
                format!("引用了未绑定的名字 `{name}`"),
            )
        }),
        Expr::Neg(inner) => Ok(negate(eval_expr(inner, env, lib)?)),
        Expr::Binary(op, left, right) => {
            let left = eval_expr(left, env, lib)?;
            let right = eval_expr(right, env, lib)?;
            binary(*op, left, right)
        }
        Expr::Let(name, value, body) => {
            if env.contains_key(name.as_str()) {
                return Err(FormulaError::new(
                    "value",
                    usize::MAX,
                    format!("`let {name}` 遮蔽了外层同名名字；求值端与检查端同一口径拒绝"),
                ));
            }
            let value = eval_expr(value, env, lib)?;
            let mut inner_env = env.clone();
            inner_env.insert(name.as_str(), value);
            eval_expr(body, &inner_env, lib)
        }
        Expr::Index(inner, sels) => {
            let base = eval_expr(inner, env, lib)?;
            index_value(base, sels, env, lib)
        }
        Expr::Call(name, args) => {
            let slots = if BUILTINS.contains(&name.as_str()) {
                let mut slots = Vec::with_capacity(args.len());
                for arg in args {
                    match arg {
                        // 轴内核的未绑定 Var 实参按轴名解析（与检查端同一规则）。
                        Expr::Var(candidate)
                            if AXIS_KERNELS.contains(&name.as_str())
                                && !env.contains_key(candidate.as_str()) =>
                        {
                            slots.push(EvalArg::Axis(candidate.clone()));
                        }
                        other => slots.push(EvalArg::Value(eval_expr(other, env, lib)?)),
                    }
                }
                slots
            } else {
                args.iter()
                    .map(|arg| eval_expr(arg, env, lib).map(EvalArg::Value))
                    .collect::<Result<Vec<_>, _>>()?
            };
            if let Some(result) = builtin(name, &slots) {
                return result;
            }
            let compiled = lib.get(name).ok_or_else(|| {
                FormulaError::new("unknown_name", usize::MAX, format!("未定义的调用 `{name}`"))
            })?;
            let values = slots
                .iter()
                .map(|slot| match slot {
                    EvalArg::Value(value) => Ok(value.clone()),
                    EvalArg::Axis(axis) => Err(FormulaError::new(
                        "axis",
                        usize::MAX,
                        format!("公式调用 `{name}` 不接受轴名实参 `{axis}`；轴名只属于归约 / 缩并内核"),
                    )),
                })
                .collect::<Result<Vec<_>, _>>()?;
            // 标量公式的数组提升：所有参数都是标量、而实参里有数组时按元素求值。
            if lifts(compiled, &values) {
                return lift_call(compiled, &values, lib);
            }
            let bound = bind_args(compiled, &values)?;
            eval_expr(&compiled.formula.body, &bound, lib)
        }
    }
}

/// 索引 / 切片求值：`At` 移除该轴（越界 / 非整数报错，不钳位），`Range` 保留该轴。
fn index_value(
    base: Value,
    sels: &[crate::Sel],
    env: &BTreeMap<&str, Value>,
    lib: &Library,
) -> Result<Value, FormulaError> {
    let mut current = tensor::as_tensor(&base, "被索引的载荷")?;
    let mut removed_before = 0usize;
    for (position, sel) in sels.iter().enumerate() {
        let axis = position - removed_before;
        match sel {
            crate::Sel::At(expr) => {
                let at = scalar_bound(expr, env, lib, "索引")?;
                current = tensor::index_at(&current, axis, at)?;
                removed_before += 1;
            }
            crate::Sel::Range(low, high) => {
                let len = current.axes[axis].len;
                let lo = match low {
                    Some(expr) => scalar_bound(expr, env, lib, "切片起点")?,
                    None => 0,
                };
                let hi = match high {
                    Some(expr) => scalar_bound(expr, env, lib, "切片终点")?,
                    None => len,
                };
                current = tensor::slice_range(&current, axis, lo, hi)?;
            }
        }
    }
    Ok(Value::demote(current))
}

fn scalar_bound(
    expr: &Expr,
    env: &BTreeMap<&str, Value>,
    lib: &Library,
    what: &str,
) -> Result<usize, FormulaError> {
    let value = eval_expr(expr, env, lib)?;
    let scalar = match value {
        Value::Scalar(value) => value,
        other => {
            return Err(FormulaError::new(
                "value",
                usize::MAX,
                format!("{what}边界需要标量，收到{}", other.label()),
            ))
        }
    };
    if !scalar.is_finite() || scalar < 0.0 || scalar.fract() != 0.0 {
        return Err(FormulaError::new(
            "value",
            usize::MAX,
            format!("{what}边界 {scalar} 不是非负整数位置；缺定义就是缺定义，不取整也不钳位"),
        ));
    }
    Ok(scalar as usize)
}

fn negate(value: Value) -> Value {
    match value {
        Value::Scalar(x) => Value::Scalar(-x),
        Value::Vector(xs) => Value::Vector(xs.into_iter().map(|x| -x).collect()),
        Value::Matrix { rows, cols, data } => Value::Matrix { rows, cols, data: data.into_iter().map(|x| -x).collect() },
        Value::Tensor(tensor) => Value::Tensor(Tensor {
            axes: tensor.axes,
            data: tensor.data.into_iter().map(|x| -x).collect(),
        }),
    }
}

fn binary(op: BinOp, left: Value, right: Value) -> Result<Value, FormulaError> {
    let comparison = matches!(
        op,
        BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne
    );
    let label = match op {
        BinOp::Add => "加法",
        BinOp::Sub => "减法",
        BinOp::ElementMul => "逐元素乘",
        BinOp::Mul => "乘法",
        BinOp::Div => "除法",
        BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne => "比较",
    };
    if matches!(op, BinOp::Mul)
        && left.rank() != crate::Rank::Scalar
        && right.rank() != crate::Rank::Scalar
    {
        return Err(FormulaError::new("value", usize::MAX, "数组乘数组没有定义；逐元素乘请写 `.*`"));
    }
    // 标量广播：`*` / `/` 与比较（阈值）；逐元素加 / 乘仍要求同形（旧口径不变）。
    let scalar_broadcast = matches!(op, BinOp::Mul | BinOp::Div) || comparison;
    let left_tensor = tensor::as_tensor(&left, "左侧载荷")?;
    let right_tensor = tensor::as_tensor(&right, "右侧载荷")?;
    let left_scalar = left_tensor.axes.is_empty();
    let right_scalar = right_tensor.axes.is_empty();
    if !scalar_broadcast && (left_scalar != right_scalar || left.rank() != right.rank()) {
        return Err(FormulaError::new(
            "value",
            usize::MAX,
            format!(
                "{label}的形状不同：{} 与 {}；这条口径下标量不广播、跨秩不展平",
                left.rank_label(),
                right.rank_label()
            ),
        ));
    }
    let op_fn = move |a: f64, b: f64| -> Result<f64, FormulaError> {
        match op {
            BinOp::Add => Ok(a + b),
            BinOp::Sub => Ok(a - b),
            BinOp::ElementMul | BinOp::Mul => Ok(a * b),
            BinOp::Div if b == 0.0 => {
                Err(FormulaError::new("value", usize::MAX, "分母为 0；比值没有定义"))
            }
            BinOp::Div => Ok(a / b),
            BinOp::Lt => Ok(flag(a < b)),
            BinOp::Le => Ok(flag(a <= b)),
            BinOp::Gt => Ok(flag(a > b)),
            BinOp::Ge => Ok(flag(a >= b)),
            BinOp::Eq => Ok(flag(a == b)),
            BinOp::Ne => Ok(flag(a != b)),
        }
    };
    let result = tensor::elementwise2(&left_tensor, &right_tensor, op_fn)?;
    finite(Value::demote(result))
}

fn flag(value: bool) -> f64 {
    if value {
        1.0
    } else {
        0.0
    }
}

fn finite(value: Value) -> Result<Value, FormulaError> {
    if is_finite(&value) {
        Ok(value)
    } else {
        Err(FormulaError::new(
            "value",
            usize::MAX,
            "计算结果不是有限数；NaN / Inf 不能冒充读数",
        ))
    }
}

fn finite_tensor(tensor: Tensor) -> Result<Tensor, FormulaError> {
    if tensor.data.iter().all(|item| item.is_finite()) {
        Ok(tensor)
    } else {
        Err(FormulaError::new(
            "value",
            usize::MAX,
            "计算结果不是有限数；NaN / Inf 不能冒充读数",
        ))
    }
}

fn is_finite(value: &Value) -> bool {
    match value {
        Value::Scalar(item) => item.is_finite(),
        Value::Vector(items) => items.iter().all(|item| item.is_finite()),
        Value::Matrix { data, .. } => data.iter().all(|item| item.is_finite()),
        Value::Tensor(tensor) => tensor.data.iter().all(|item| item.is_finite()),
    }
}

fn require_array_value(name: &str, value: &Value) -> Result<(), FormulaError> {
    if value.rank() == Rank::Scalar {
        return Err(FormulaError::new(
            "value",
            usize::MAX,
            format!("`{name}` 需要秩 ≥ 1 的数组，收到{}", value.rank_label()),
        ));
    }
    Ok(())
}

/// 允许标量输入的旧内核（sqrt / abs）没有秩下限，只做载荷形态核对。
fn require_array_value0(_name: &str, _value: &Value) -> Result<(), FormulaError> {
    Ok(())
}

fn scalar_tensor(value: f64) -> Tensor {
    Tensor {
        axes: Vec::new(),
        data: vec![value],
    }
}

fn map_data(tensor: &Tensor, mut map: impl FnMut(f64) -> f64) -> Tensor {
    Tensor {
        axes: tensor.axes.clone(),
        data: tensor.data.iter().map(|item| map(*item)).collect(),
    }
}

fn reduce_sum(tensor: &Tensor, axis: usize) -> Result<Tensor, FormulaError> {
    reduce_with(tensor, axis, |values| Ok(values.iter().sum()))
}

/// 通用按轴归约：`fold` 收到沿轴顺序排列的元素，返回单个数。
fn reduce_with<F>(tensor: &Tensor, axis: usize, fold: F) -> Result<Tensor, FormulaError>
where
    F: FnMut(&[f64]) -> Result<f64, FormulaError>,
{
    tensor::reduce_axis(tensor, axis, fold)
}

fn median_fold(values: &[f64]) -> Result<f64, FormulaError> {
    match median(values)? {
        Value::Scalar(value) => Ok(value),
        _ => Err(FormulaError::new("value", usize::MAX, "median 的内核结果必须是标量")),
    }
}

fn mean_fold(values: &[f64]) -> Result<f64, FormulaError> {
    if values.is_empty() {
        return Err(empty_reduction("mean_axis0"));
    }
    finite(Value::Scalar(values.iter().sum::<f64>() / values.len() as f64)).map(scalar_of)
}

/// 逐列方差；ddof 由公式数据显式给出（`0` = 总体方差，`1` = 样本方差）。
fn var_fold_ddof(values: &[f64], ddof: f64) -> Result<f64, FormulaError> {
    if values.is_empty() {
        return Err(empty_reduction("var_axis0"));
    }
    let denom = values.len() as f64 - ddof;
    if !(denom > 0.0) {
        return Err(FormulaError::new(
            "value",
            usize::MAX,
            format!(
                "`var_axis0` 的 ddof={ddof} 使分母 n−ddof≤0（n={}）；不补默认值",
                values.len()
            ),
        ));
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    finite(Value::Scalar(
        values
            .iter()
            .map(|x| (x - mean) * (x - mean))
            .sum::<f64>()
            / denom,
    ))
    .map(scalar_of)
}

fn validate_ddof(ddof: f64, samples: usize) -> Result<(), FormulaError> {
    if !ddof.is_finite() || ddof < 0.0 || ddof.fract() != 0.0 {
        return Err(FormulaError::new(
            "value",
            usize::MAX,
            format!("`var_axis0` 的 ddof 必须是有限非负整数，收到 {ddof}"),
        ));
    }
    if ddof >= samples as f64 {
        return Err(FormulaError::new(
            "value",
            usize::MAX,
            format!("`var_axis0` 的 ddof={ddof} 必须小于每列样本数 {samples}"),
        ));
    }
    Ok(())
}

/// 逐切片 L2：与旧 `norm_rows` / `norm_cols` 逐位一致的 `sum(x*x).sqrt()`。
fn l2_fold(values: &[f64]) -> Result<f64, FormulaError> {
    finite(Value::Scalar(values.iter().map(|x| x * x).sum::<f64>().sqrt())).map(scalar_of)
}

fn scalar_of(value: Value) -> f64 {
    match value {
        Value::Scalar(item) => item,
        _ => f64::NAN,
    }
}

fn type_error(name: &str, want: &str, got: &Value) -> FormulaError {
    FormulaError::new(
        "value",
        usize::MAX,
        format!("`{name}` 需要{want}，收到{}", got.label()),
    )
}

fn empty_reduction(name: &str) -> FormulaError {
    FormulaError::new(
        "value",
        usize::MAX,
        format!("`{name}` 作用于空数组没有定义；没有可聚合的读数，不补默认值"),
    )
}

/// 中位数：与旧手写聚合逐位一致的排序语义（`total_cmp`，偶数长度取中间两数均值）。
fn median(values: &[f64]) -> Result<Value, FormulaError> {
    if values.is_empty() {
        return Err(empty_reduction("median"));
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|left, right| left.total_cmp(right));
    let mid = sorted.len() / 2;
    let value = if sorted.len() % 2 == 0 {
        (sorted[mid - 1] + sorted[mid]) / 2.0
    } else {
        sorted[mid]
    };
    finite(Value::Scalar(value))
}

fn arity_error(name: &str, want: usize, got: usize) -> FormulaError {
    FormulaError::new(
        "arity",
        usize::MAX,
        format!("`{name}` 需要 {want} 个参数，收到 {got}"),
    )
}

/// 标量公式的数组提升：逐元素求值，标量实参广播；结果保持数组实参的声明布局
/// （命名轴与秩 ≥ 3 保持为 `Tensor`，匿名秩 ≤ 2 降回旧形态——不是展平）。
///
/// 这是类型层的扩充规则在求值端的对应实现：同一条标量公式既能算一个数，
/// 也能算一整个数组，不需要为两种形状各写一条公式。
fn lift_call(
    compiled: &Compiled,
    args: &[Value],
    lib: &Library,
) -> Result<Value, FormulaError> {
    let mut template: Option<Tensor> = None;
    for value in args {
        if !is_finite(value) {
            return Err(FormulaError::new("value", usize::MAX, "公式实参含 NaN / Inf"));
        }
        if let Value::Matrix { rows, cols, data } = value {
            if rows.checked_mul(*cols) != Some(data.len()) {
                return Err(FormulaError::new("value", usize::MAX, "矩阵声明形状与元素数不一致"));
            }
        }
        let tensor = tensor::as_tensor(value, "公式提升的实参")?;
        if tensor.axes.is_empty() {
            continue;
        }
        if let Some(previous) = &template {
            if previous.shape() != tensor.shape() {
                return Err(FormulaError::new("value", usize::MAX, "公式提升的实参形状不同"));
            }
        }
        template = Some(tensor);
    }
    let template = template.ok_or_else(|| FormulaError::new("value", usize::MAX, "提升缺少数组"))?;
    let length = template.data.len();
    let mut out = Vec::with_capacity(length);
    for index in 0..length {
        let mut row = Vec::with_capacity(args.len());
        for value in args {
            let elements = value.elements();
            let idx = if value.rank() == crate::Rank::Scalar { 0 } else { index };
            let item = elements.get(idx).ok_or_else(|| {
                FormulaError::new("value", usize::MAX, "数组声明形状与元素数不一致")
            })?;
            row.push(Value::Scalar(*item));
        }
        let bound = bind_args(compiled, &row)?;
        match eval_expr(&compiled.formula.body, &bound, lib)? {
            Value::Scalar(item) => out.push(item),
            _ => return Err(FormulaError::new("value", usize::MAX, "标量公式提升后的元素必须是标量")),
        }
    }
    finite(Value::demote(Tensor {
        axes: template.axes,
        data: out,
    }))
}
