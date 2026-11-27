//! 数学原语内核：`BUILTINS` 表的实现集合。
//!
//! 这些是**与数学原语一一对应的内核**（求和、点积、softmax、命名轴缩并、gather…），
//! 不是算子白名单：具体量（估计量、切片量、模型数学量）的名字与算式都住在
//! `formulas/*.atlas` 的公式数据里，由通用编译器处理（设计 §2.1 / §2.2）。
//! 这里按 AST 节点与原语名分派，**不出现任何公式名分支**；新增一个量 = 新增一行公式数据。

use super::*;

/// 内置原语；不是原语返回 `None`，由调用方按公式名继续查。
pub(super) fn builtin(name: &str, args: &[EvalArg]) -> Option<Result<Value, FormulaError>> {
    if !BUILTINS.contains(&name) {
        return None;
    }
    Some(builtin_call(name, args))
}

#[allow(clippy::large_enum_conversion, clippy::result_large_err)]
fn builtin_call(name: &str, args: &[EvalArg]) -> Result<Value, FormulaError> {
    match name {
        "sum" => {
            if args.len() != 1 && args.len() != 2 {
                return Err(arity_error("sum", 1, args.len()));
            }
            let value = args[0].value("sum", 0)?;
            require_array_value("sum", value)?;
            let tensor = tensor::as_tensor(value, "sum 的操作数")?;
            match axis_of(args, "sum", 1)? {
                None => {
                    // 全体求和：与旧实现逐位一致（行主序 fold 顺序）。
                    finite(Value::Scalar(tensor.data.iter().sum()))
                }
                Some(axis) => {
                    let axis = tensor::resolve_axis(&tensor, axis)?;
                    Ok(Value::demote(reduce_sum(&tensor, axis)?))
                }
            }
        }
        // 与 `sum` 同一类型规则的归约内核：数组 → 元素单位的标量。
        // 求和顺序与除数刻意保持逐元素左fold / len 的形态，聚合数字不允许漂移。
        "mean" => {
            if args.len() != 1 && args.len() != 2 {
                return Err(arity_error("mean", 1, args.len()));
            }
            let value = args[0].value("mean", 0)?;
            require_array_value("mean", value)?;
            let tensor = tensor::as_tensor(value, "mean 的操作数")?;
            match axis_of(args, "mean", 1)? {
                None => {
                    if tensor.data.is_empty() {
                        Err(empty_reduction("mean"))
                    } else {
                        finite(Value::Scalar(
                            tensor.data.iter().sum::<f64>() / tensor.data.len() as f64,
                        ))
                    }
                }
                Some(axis) => {
                    let axis = tensor::resolve_axis(&tensor, axis)?;
                    let divisor = tensor.axes[axis].len as f64;
                    if divisor == 0.0 {
                        return Err(empty_reduction("mean"));
                    }
                    let summed = reduce_sum(&tensor, axis)?;
                    Ok(Value::demote(tensor::elementwise2(
                        &summed,
                        &scalar_tensor(divisor),
                        |a, b| Ok(a / b),
                    )?))
                }
            }
        }
        "median" => {
            if args.len() != 1 && args.len() != 2 {
                return Err(arity_error("median", 1, args.len()));
            }
            let value = args[0].value("median", 0)?;
            require_array_value("median", value)?;
            let tensor = tensor::as_tensor(value, "median 的操作数")?;
            match axis_of(args, "median", 1)? {
                None => median(&tensor.data),
                Some(axis) => {
                    let axis = tensor::resolve_axis(&tensor, axis)?;
                    Ok(Value::demote(reduce_with(&tensor, axis, median_fold)?))
                }
            }
        }
        "prod" => {
            if args.len() != 1 && args.len() != 2 {
                return Err(arity_error("prod", 1, args.len()));
            }
            let value = args[0].value("prod", 0)?;
            require_array_value("prod", value)?;
            let tensor = tensor::as_tensor(value, "prod 的操作数")?;
            match axis_of(args, "prod", 1)? {
                None => finite(Value::Scalar(tensor.data.iter().product())),
                Some(axis) => {
                    let axis = tensor::resolve_axis(&tensor, axis)?;
                    Ok(Value::demote(reduce_with(&tensor, axis, |values| {
                        finite(Value::Scalar(values.iter().product())).map(scalar_of)
                    })?))
                }
            }
        }
        "dot" => {
            if args.len() != 2 {
                return Err(arity_error("dot", 2, args.len()));
            }
            let left = args[0].value("dot", 0)?;
            let right = args[1].value("dot", 1)?;
            let left_tensor = tensor::as_tensor(left, "dot 左侧")?;
            let right_tensor = tensor::as_tensor(right, "dot 右侧")?;
            let same_shape = left_tensor.shape() == right_tensor.shape()
                && left_tensor.data.len() == right_tensor.data.len();
            if !same_shape {
                return Err(FormulaError::new(
                    "value",
                    usize::MAX,
                    format!(
                        "点积形状不同（{} 长度 {} 与 {} 长度 {}）",
                        left.rank_label(),
                        left_tensor.data.len(),
                        right.rank_label(),
                        right_tensor.data.len()
                    ),
                ));
            }
            finite(Value::Scalar(
                left_tensor
                    .data
                    .iter()
                    .zip(&right_tensor.data)
                    .map(|(a, b)| a * b)
                    .sum(),
            ))
        }
        "sqrt" => {
            if args.len() != 1 {
                return Err(arity_error("sqrt", 1, args.len()));
            }
            let value = args[0].value("sqrt", 0)?;
            require_array_value0("sqrt", value)?;
            let tensor = tensor::as_tensor(value, "sqrt 的操作数")?;
            if tensor.data.iter().any(|item| *item < 0.0) {
                return Err(FormulaError::new(
                    "value",
                    usize::MAX,
                    format!("sqrt 的操作数含负数（{}）；实数范围内无定义", value.label()),
                ));
            }
            finite(Value::demote(map_data(&tensor, |item| item.sqrt())))
        }
        "abs" => {
            if args.len() != 1 {
                return Err(arity_error("abs", 1, args.len()));
            }
            let value = args[0].value("abs", 0)?;
            let tensor = tensor::as_tensor(value, "abs 的操作数")?;
            Ok(Value::demote(map_data(&tensor, f64::abs)))
        }
        "min" | "max" => match args.len() {
            // 单数组参数：与 `sum` 同一类型规则的归约（数组 → 元素单位）。
            1 => {
                let value = args[0].value(name, 0)?;
                require_array_value(name, value)?;
                let tensor = tensor::as_tensor(value, "min/max 的操作数")?;
                if tensor.data.is_empty() {
                    return Err(empty_reduction(name));
                }
                let pick = if name == "min" { f64::min } else { f64::max };
                finite(Value::Scalar(
                    tensor.data.iter().copied().fold(tensor.data[0], pick),
                ))
            }
            2 => {
                // 第二参数是轴名 → 按轴归约；否则是两个标量的逐点选择（旧口径）。
                let is_axis = matches!(&args[1], EvalArg::Axis(_));
                if is_axis {
                    let value = args[0].value(name, 0)?;
                    require_array_value(name, value)?;
                    let tensor = tensor::as_tensor(value, "min/max 的操作数")?;
                    let axis = args[1].axis(name, 1)?.expect("刚判定为轴名");
                    let axis = tensor::resolve_axis(&tensor, axis)?;
                    let pick: fn(f64, f64) -> f64 = if name == "min" { f64::min } else { f64::max };
                    let kernel = name;
                    return Ok(Value::demote(reduce_with(&tensor, axis, move |values| {
                        if values.is_empty() {
                            return Err(empty_reduction(kernel));
                        }
                        finite(Value::Scalar(values.iter().copied().fold(values[0], pick)))
                            .map(scalar_of)
                    })?));
                }
                let left = args[0].value(name, 0)?;
                let right = args[1].value(name, 1)?;
                match (left, right) {
                    (Value::Scalar(a), Value::Scalar(b)) => {
                        let value = if name == "min" { a.min(*b) } else { a.max(*b) };
                        finite(Value::Scalar(value))
                    }
                    _ => Err(FormulaError::new(
                        "value",
                        usize::MAX,
                        format!(
                            "`{name}` 需要两个标量、一个数组或「数组 + 轴名」，收到{}与{}",
                            left.label(),
                            right.label()
                        ),
                    )),
                }
            }
            got => Err(FormulaError::new(
                "arity",
                usize::MAX,
                format!("`{name}` 需要一个数组、两个标量或「数组 + 轴名」，收到 {got} 个参数"),
            )),
        },
        // clamp(x, low, high)：x 任意秩；边界是标量，逐元素广播。边界的顺序错误直接报错。
        "clamp" => {
            if args.len() != 3 {
                return Err(arity_error("clamp", 3, args.len()));
            }
            let value = args[0].value("clamp", 0)?;
            let low = args[1].value("clamp", 1)?;
            let high = args[2].value("clamp", 2)?;
            let (low_scalar, high_scalar) = match (low, high) {
                (Value::Scalar(low), Value::Scalar(high)) => (*low, *high),
                _ => {
                    return Err(FormulaError::new(
                        "value",
                        usize::MAX,
                        "clamp 的边界必须是标量（逐元素广播）；数组边界需要另一条内核",
                    ))
                }
            };
            if low_scalar > high_scalar {
                return Err(FormulaError::new(
                    "value",
                    usize::MAX,
                    format!("clamp 的下界 {low_scalar} 大于上界 {high_scalar}"),
                ));
            }
            let tensor = tensor::as_tensor(value, "clamp 的操作数")?;
            Ok(Value::demote(map_data(&tensor, |item| {
                item.clamp(low_scalar, high_scalar)
            })))
        }
        "size" => {
            if args.len() != 1 {
                return Err(arity_error("size", 1, args.len()));
            }
            let value = args[0].value("size", 0)?;
            require_array_value("size", value)?;
            Ok(Value::Scalar(value.count() as f64))
        }
        "count_zero" | "count_true" => {
            if args.len() != 1 && args.len() != 2 {
                return Err(arity_error(name, 1, args.len()));
            }
            let value = args[0].value(name, 0)?;
            require_array_value(name, value)?;
            let tensor = tensor::as_tensor(value, "计数内核的操作数")?;
            // 「真」与 `where` 同一条判定：非零即真，但 NaN / Inf 不是布尔载荷 ——
            // 让 NaN 算成命中会把命中率抬上去，那是「看着像数」的假读数，必须点名。
            if name == "count_true" && tensor.data.iter().any(|item| !item.is_finite()) {
                return Err(FormulaError::new(
                    "value",
                    usize::MAX,
                    "count_true 的载荷含 NaN / Inf；布尔载荷必须来自比较或非零数",
                ));
            }
            let is_hit = |item: &f64| {
                if name == "count_true" { *item != 0.0 } else { *item == 0.0 }
            };
            match axis_of(args, name, 1)? {
                None => finite(Value::Scalar(tensor.data.iter().filter(|item| is_hit(item)).count() as f64)),
                Some(axis) => {
                    let axis = tensor::resolve_axis(&tensor, axis)?;
                    Ok(Value::demote(reduce_with(&tensor, axis, |values| {
                        Ok(values.iter().filter(|item| is_hit(item)).count() as f64)
                    })?))
                }
            }
        }
        // 秩 2 的逐行 / 逐列 / 沿栈轴读数：与按轴归约同一条实现；
        // 收集顺序与旧手写循环逐位一致（norm_rows 沿最后一条轴，其余沿轴 0）。
        // `eigvalsh`：实对称矩阵的特征值（圆法 Jacobi）。这是 L2 数学，所以住在引擎里：
        // Python 侧只交读数，谱量此前因此一直挂在 `needs_formula`（见 space_geom 探针）。
        // 三条守住：① 非方阵 / 空矩阵 / 形状与元素数矛盾 ⇒ 点名拒；
        // ② 不对称的输入**不静默对称化**（把 (A+Aᵀ)/2 塞进结果是改写读数）；
        // ③ 结果升序排列，与 `numpy.linalg.eigvalsh` 同一条口径，参照可直接逐位对。
        // 降序排一条载荷：NaN / Inf 直接拒（全序不成立，排出来的「前 k 大」没有意义），
        // 空载荷也拒（全体归约对空集没有值，不补 0）。稳定排序 ⇒ 相同值保持原次序。
        "sort_desc" => {
            if args.len() != 1 {
                return Err(arity_error(name, 1, args.len()));
            }
            let value = args[0].value(name, 0)?;
            let tensor = tensor::as_tensor(value, "sort_desc 的操作数")?;
            if tensor.axes.len() != 1 {
                return Err(type_error(name, "秩 1 载荷", value));
            }
            if tensor.data.is_empty() {
                return Err(empty_reduction(name));
            }
            for item in &tensor.data {
                if !item.is_finite() {
                    return Err(FormulaError::new(
                        "value",
                        usize::MAX,
                        format!("sort_desc 的操作数含 {item}；非有限值之间没有全序"),
                    ));
                }
            }
            let mut sorted = tensor.data.clone();
            sorted.sort_by(|left, right| right.partial_cmp(left).unwrap_or(std::cmp::Ordering::Equal));
            Ok(Value::demote(Tensor::new(tensor.axes.clone(), sorted)))
        }
        "eigvalsh" => {
            if args.len() != 1 {
                return Err(arity_error(name, 1, args.len()));
            }
            let value = args[0].value(name, 0)?;
            let tensor = tensor::as_tensor(value, "eigvalsh 的操作数")?;
            if tensor.axes.len() != 2 {
                return Err(type_error(name, "矩阵", value));
            }
            let n = tensor.axes[0].len;
            if n == 0 || tensor.axes[1].len != n || tensor.data.len() != n * n {
                return Err(FormulaError::new(
                    "value",
                    usize::MAX,
                    format!(
                        "eigvalsh 需要 n×n 实对称矩阵；得到 {}×{}（元素 {} 个），不补也不截",
                        tensor.axes[0].len,
                        tensor.axes[1].len,
                        tensor.data.len()
                    ),
                ));
            }
            for item in &tensor.data {
                if !item.is_finite() {
                    return Err(FormulaError::new(
                        "value",
                        usize::MAX,
                        format!("eigvalsh 的操作数含 {item}；谱只在实有限矩阵上有定义"),
                    ));
                }
            }
            // 对称性是输入自己的声明：不对称就点名拒，**不**取 (A+Aᵀ)/2 顶替
            // （那是把一份不对称的读数改写成另一份再交出结果）。容差按元素量级给，
            // 只允许舍入级别的不对称。
            let scale = tensor.data.iter().fold(0.0f64, |acc, item| acc.max(item.abs()));
            let symmetric_tolerance = scale * 1e-12 + 1e-300;
            for row in 0..n {
                for column in (row + 1)..n {
                    let upper = tensor.data[row * n + column];
                    let lower = tensor.data[column * n + row];
                    if (upper - lower).abs() > symmetric_tolerance {
                        return Err(FormulaError::new(
                            "value",
                            usize::MAX,
                            format!(
                                "eigvalsh 的操作数不对称：a[{row},{column}]={upper} 与 a[{column},{row}]={lower}；\
                                 谱的定义要求实对称矩阵，这里不取对称化后的替身"
                            ),
                        ));
                    }
                }
            }
            let eigen = jacobi_eigenvalues(&tensor.data, n)?;
            Ok(Value::demote(Tensor::new(
                vec![crate::value::Axis::anonymous(n)],
                eigen,
            )))
        }
        // `svdvals`：任意 m×n 实矩阵的降序奇异值（单侧 Jacobi，与 numpy.linalg.svd
        // 的奇异值同一条口径）。这是 L2 数学内核；数值实现下沉在零依赖叶子
        // `atlas-nla-core`——`eig` / `compute` / `prescribe` 消费的是同一份 Jacobi，
        // 公式层与组件层因此天然同源，不再各写一份。
        "svdvals" => {
            if args.len() != 1 {
                return Err(arity_error(name, 1, args.len()));
            }
            let value = args[0].value(name, 0)?;
            let tensor = tensor::as_tensor(value, "svdvals 的操作数")?;
            if tensor.axes.len() != 2 {
                return Err(type_error(name, "矩阵", value));
            }
            let rows = tensor.axes[0].len;
            let cols = tensor.axes[1].len;
            let svd = atlas_nla_core::svd::singular_values(&tensor.data, rows, cols)
                .map_err(|error| {
                    FormulaError::new("value", usize::MAX, format!("svdvals：{error}"))
                })?;
            Ok(Value::demote(Tensor::new(
                vec![crate::value::Axis::anonymous(svd.values.len())],
                svd.values,
            )))
        }
        "row_span_residual" => row_span_residual(args),
        "norm_rows" | "norm_cols" | "mean_axis0" => {
            if args.len() != 1 {
                return Err(arity_error(name, 1, args.len()));
            }
            let value = args[0].value(name, 0)?;
            let tensor = tensor::as_tensor(value, "轴内核的操作数")?;
            if tensor.axes.len() != 2 {
                return Err(type_error(name, "矩阵", value));
            }
            let (rows, cols) = (tensor.axes[0].len, tensor.axes[1].len);
            if rows == 0 || cols == 0 || rows.checked_mul(cols) != Some(tensor.data.len()) {
                return Err(FormulaError::new(
                    "value",
                    usize::MAX,
                    "矩阵为空或声明形状与元素数不一致",
                ));
            }
            let result = match name {
                "norm_rows" => reduce_with(&tensor, 1, l2_fold)?,
                "norm_cols" => reduce_with(&tensor, 0, l2_fold)?,
                _ => reduce_with(&tensor, 0, mean_fold)?,
            };
            Ok(Value::demote(result))
        }
        "var_axis0" => {
            if args.len() != 2 {
                return Err(arity_error(name, 2, args.len()));
            }
            let value = args[0].value(name, 0)?;
            let tensor = tensor::as_tensor(value, "轴内核的操作数")?;
            if tensor.axes.len() != 2 {
                return Err(type_error(name, "矩阵", value));
            }
            let (rows, cols) = (tensor.axes[0].len, tensor.axes[1].len);
            if rows == 0 || cols == 0 || rows.checked_mul(cols) != Some(tensor.data.len()) {
                return Err(FormulaError::new(
                    "value",
                    usize::MAX,
                    "矩阵为空或声明形状与元素数不一致",
                ));
            }
            let ddof = match args[1].value(name, 1)? {
                Value::Scalar(value) => *value,
                other => return Err(type_error(name, "标量 ddof", other)),
            };
            validate_ddof(ddof, rows)?;
            let result = reduce_with(&tensor, 0, |values| var_fold_ddof(values, ddof))?;
            Ok(Value::demote(result))
        }
        // sin / cos：无量纲约束在检查端（kind `unit`，与 log / exp 同一条闸）；
        // 求值端只做逐元素三角函数，定义域是全体实数，没有额外拒绝分支。
        // 区间 / AD 端没有这两个内核的规则，它们如实产出 `Unsupported`（缺后端）。
        "sin" | "cos" => {
            if args.len() != 1 {
                return Err(arity_error(name, 1, args.len()));
            }
            let value = args[0].value(name, 0)?;
            let tensor = tensor::as_tensor(value, "sin/cos 的操作数")?;
            let map: fn(f64) -> f64 = if name == "sin" { f64::sin } else { f64::cos };
            Ok(Value::demote(finite_tensor(map_data(&tensor, map))?))
        }
        // log / exp：无量纲约束在检查端（kind `unit`）；求值端守住定义域。
        // log(x) 自然对数；log(x, base) 换底，base 是标量口径参数。
        "log" | "log1p" | "exp" => {
            if args.len() != 1 && !(name == "log" && args.len() == 2) {
                return Err(arity_error(name, 1, args.len()));
            }
            let value = args[0].value(name, 0)?;
            let tensor = tensor::as_tensor(value, "log/exp 的操作数")?;
            if name == "exp" {
                return Ok(Value::demote(finite_tensor(map_data(&tensor, f64::exp))?));
            }
            if name == "log1p" {
                if tensor.data.iter().any(|item| *item <= -1.0) {
                    return Err(FormulaError::new(
                        "value",
                        usize::MAX,
                        "log1p 要求 x > -1",
                    ));
                }
                return Ok(Value::demote(finite_tensor(map_data(&tensor, f64::ln_1p))?));
            }
            if tensor.data.iter().any(|item| *item <= 0.0) {
                return Err(FormulaError::new(
                    "value",
                    usize::MAX,
                    "log 的定义域是正数；含 0 或负的读数没有定义，不取绝对值也不平移",
                ));
            }
            let natural = map_data(&tensor, f64::ln);
            if args.len() == 1 {
                return Ok(Value::demote(finite_tensor(natural)?));
            }
            let base = args[1].value("log", 1)?;
            let base_scalar = match base {
                Value::Scalar(value) => *value,
                other => return Err(type_error("log", "标量底数", other)),
            };
            if base_scalar <= 0.0 || base_scalar == 1.0 {
                return Err(FormulaError::new(
                    "value",
                    usize::MAX,
                    format!("log 的底数 {base_scalar} 必须为正且不等于 1；换底没有定义"),
                ));
            }
            let base_log = scalar_tensor(f64::ln(base_scalar));
            let divided = tensor::elementwise2(
                &natural,
                &base_log,
                |a, b| {
                    if b == 0.0 {
                        Err(FormulaError::new(
                            "value",
                            usize::MAX,
                            "log 换底的分母 ln(base) 为 0；base=1 已在前面拒绝",
                        ))
                    } else {
                        Ok(a / b)
                    }
                },
            )?;
            Ok(Value::demote(finite_tensor(divided)?))
        }
        "pow" => {
            if args.len() != 2 {
                return Err(arity_error("pow", 2, args.len()));
            }
            let base = args[0].value("pow", 0)?;
            let exponent = args[1].value("pow", 1)?;
            let exponent_scalar = match exponent {
                Value::Scalar(value) => *value,
                other => return Err(type_error("pow", "标量指数", other)),
            };
            let tensor = tensor::as_tensor(base, "pow 的底数")?;
            let powered = map_data(&tensor, |item| item.powf(exponent_scalar));
            Ok(Value::demote(finite_tensor(powered)?))
        }
        // softmax / log_softmax：log-sum-exp 写法。沿轴（或全体）先减去该轴最大值
        // 再指数归一——这**不是** epsilon 兜底：减最大值是恒等变换，且最大值元素贡献
        // exp(0)=1，归一化分母严格大于 0，不需要隐藏常数。若某条口径需要额外护栏，
        // 请把它写成公式的显式参数（口径进声明，不进实现）。
        "softmax" | "log_softmax" => {
            if args.len() != 1 && args.len() != 2 {
                return Err(arity_error(name, 1, args.len()));
            }
            let value = args[0].value(name, 0)?;
            require_array_value(name, value)?;
            let tensor = tensor::as_tensor(value, "softmax 的操作数")?;
            let log_target = name == "log_softmax";
            match axis_of(args, name, 1)? {
                None => {
                    let max = tensor
                        .data
                        .iter()
                        .copied()
                        .fold(f64::NEG_INFINITY, f64::max);
                    let exps: Vec<f64> =
                        tensor.data.iter().map(|item| (item - max).exp()).collect();
                    let denom: f64 = exps.iter().sum();
                    let data: Vec<f64> = exps
                        .iter()
                        .map(|e| if log_target { (e / denom).ln() } else { e / denom })
                        .collect();
                    Ok(Value::demote(finite_tensor(Tensor {
                        axes: tensor.axes,
                        data,
                    })?))
                }
                Some(axis) => {
                    let axis = tensor::resolve_axis(&tensor, axis)?;
                    Ok(Value::demote(finite_tensor(tensor::map_axis(
                        &tensor,
                        axis,
                        move |values| {
                            if values.is_empty() {
                                return Err(empty_reduction(name));
                            }
                            let max =
                                values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                            let exps: Vec<f64> =
                                values.iter().map(|item| (item - max).exp()).collect();
                            let denom: f64 = exps.iter().sum();
                            Ok(exps
                                .iter()
                                .map(|e| if log_target { (e / denom).ln() } else { e / denom })
                                .collect())
                        },
                    )?)?))
                }
            }
        }
        // norm(x)：全体 L2 → 标量；norm(x, axis)：沿命名轴的 L2 → 去掉那条轴。
        "norm" => {
            if args.len() != 1 && args.len() != 2 {
                return Err(arity_error("norm", 1, args.len()));
            }
            let value = args[0].value("norm", 0)?;
            require_array_value("norm", value)?;
            let tensor = tensor::as_tensor(value, "norm 的操作数")?;
            match axis_of(args, "norm", 1)? {
                None => finite(Value::Scalar(
                    tensor.data.iter().map(|item| item * item).sum::<f64>().sqrt(),
                )),
                Some(axis) => {
                    let axis = tensor::resolve_axis(&tensor, axis)?;
                    Ok(Value::demote(reduce_with(&tensor, axis, l2_fold)?))
                }
            }
        }
        // contract(x, y, axis)：命名轴缩并（einsum-lite）。共享轴长度不一致是错误，
        // 绝不广播；结果的行主序与声明顺序一致。
        "contract" => {
            if args.len() != 3 {
                return Err(arity_error("contract", 3, args.len()));
            }
            let left = args[0].value("contract", 0)?;
            let right = args[1].value("contract", 1)?;
            let axis = args[2].axis("contract", 2)?.ok_or_else(|| {
                FormulaError::new(
                    "axis",
                    usize::MAX,
                    "`contract` 第 2 参数必须是两侧共享的轴名（见内核文档）",
                )
            })?;
            let left_tensor = tensor::as_tensor(left, "contract 左侧")?;
            let right_tensor = tensor::as_tensor(right, "contract 右侧")?;
            let axis_left = tensor::resolve_axis(&left_tensor, axis)?;
            let axis_right = tensor::resolve_axis(&right_tensor, axis)?;
            Ok(Value::demote(finite_tensor(tensor::contract(
                &left_tensor,
                &right_tensor,
                axis_left,
                axis_right,
            )?)?))
        }
        // matmul(x, y)：x 的最后一条轴与 y 的第一条轴配对求和；匿名秩 2 的矩阵乘
        // （`[i,k] × [k,j] -> [i,j]`）是它的特例。长度不一致是错误，不广播。
        "matmul" => {
            if args.len() != 2 {
                return Err(arity_error("matmul", 2, args.len()));
            }
            let left = args[0].value("matmul", 0)?;
            let right = args[1].value("matmul", 1)?;
            require_array_value("matmul", left)?;
            require_array_value("matmul", right)?;
            let left_tensor = tensor::as_tensor(left, "matmul 左侧")?;
            let right_tensor = tensor::as_tensor(right, "matmul 右侧")?;
            let axis_left = left_tensor.axes.len() - 1;
            Ok(Value::demote(finite_tensor(tensor::contract(
                &left_tensor,
                &right_tensor,
                axis_left,
                0,
            )?)?))
        }
        // gather(x, idx, axis)：沿命名轴按整数位置取值；越界 / 非整数是错误。
        "gather" => {
            if args.len() != 3 {
                return Err(arity_error("gather", 3, args.len()));
            }
            let value = args[0].value("gather", 0)?;
            let index = args[1].value("gather", 1)?;
            let axis = args[2]
                .axis("gather", 2)?
                .ok_or_else(|| FormulaError::new("axis", usize::MAX, "`gather` 第 2 参数必须是轴名"))?;
            let tensor = tensor::as_tensor(value, "gather 的操作数")?;
            let index_tensor = tensor::as_tensor(index, "gather 的索引载荷")?;
            let axis = tensor::resolve_axis(&tensor, axis)?;
            Ok(Value::demote(tensor::gather(&tensor, &index_tensor, axis)?))
        }
        // argmax(x, axis)：沿命名轴取 argmax；并列取**最小下标**（沿轴先出现者），这是文档口径。
        "argmax" => {
            if args.len() != 2 {
                return Err(arity_error("argmax", 2, args.len()));
            }
            let value = args[0].value("argmax", 0)?;
            require_array_value("argmax", value)?;
            let axis = args[1]
                .axis("argmax", 1)?
                .ok_or_else(|| FormulaError::new("axis", usize::MAX, "`argmax` 第 1 参数必须是轴名"))?;
            let tensor = tensor::as_tensor(value, "argmax 的操作数")?;
            let axis = tensor::resolve_axis(&tensor, axis)?;
            Ok(Value::demote(reduce_with(&tensor, axis, |values| {
                if values.is_empty() {
                    return Err(empty_reduction("argmax"));
                }
                let mut best = 0usize;
                for index in 1..values.len() {
                    if values[index] > values[best] {
                        best = index;
                    }
                }
                Ok(best as f64)
            })?))
        }
        // where(cond, a, b)：条件为 flag（比较结果 0/1）或非零数；标量条件广播。
        "where" => {
            if args.len() != 3 {
                return Err(arity_error("where", 3, args.len()));
            }
            let cond = args[0].value("where", 0)?;
            let a = args[1].value("where", 1)?;
            let b = args[2].value("where", 2)?;
            let cond_tensor = tensor::as_tensor(cond, "where 的条件")?;
            let a_tensor = tensor::as_tensor(a, "where 的真分支")?;
            let b_tensor = tensor::as_tensor(b, "where 的假分支")?;
            let merged = tensor::elementwise2(&a_tensor, &b_tensor, |x, _| Ok(x))?;
            // 条件可以是标量（广播）、同形载荷，或按名字扩充的命名轴子集；
            // 匿名跨秩不猜位置，由 `expand_to` 拒绝。
            let cond_expanded = tensor::expand_to(&cond_tensor, &merged.axes).map_err(|error| {
                if error.kind == "axis" || error.message.contains("形状不同") {
                    FormulaError::new(
                        "value",
                        usize::MAX,
                        format!(
                            "where 的条件载荷（{}）与分支（{}）不同形：{error}",
                            cond.rank_label(),
                            merged.rank().label()
                        ),
                    )
                } else {
                    error
                }
            })?;
            let a_expanded = tensor::expand_to(&a_tensor, &merged.axes)?;
            let b_expanded = tensor::expand_to(&b_tensor, &merged.axes)?;
            let mut data = Vec::with_capacity(merged.data.len());
            for index in 0..merged.data.len() {
                let cond_value = cond_expanded.data[index];
                if !cond_value.is_finite() {
                    return Err(FormulaError::new(
                        "value",
                        usize::MAX,
                        "where 的条件含 NaN / Inf；布尔载荷必须来自比较或非零数",
                    ));
                }
                data.push(if cond_value != 0.0 {
                    a_expanded.data[index]
                } else {
                    b_expanded.data[index]
                });
            }
            finite(Value::demote(Tensor {
                axes: merged.axes,
                data,
            }))
        }
        other => Err(FormulaError::new(
            "unknown_name",
            usize::MAX,
            format!("内部错误：`{other}` 在 BUILTINS 表里但没有实现"),
        )),
    }
}

/// Project query rows onto the complement of the retained right singular vectors.
fn row_span_residual(args: &[EvalArg]) -> Result<Value, FormulaError> {
    let name = "row_span_residual";
    if args.len() != 3 {
        return Err(arity_error(name, 3, args.len()));
    }
    let span_value = args[0].value(name, 0)?;
    let query_value = args[1].value(name, 1)?;
    let span = tensor::as_tensor(span_value, name)?;
    let queries = tensor::as_tensor(query_value, name)?;
    if span.axes.len() != 2 {
        return Err(type_error(name, "矩阵", span_value));
    }
    if queries.axes.len() != 2 {
        return Err(type_error(name, "矩阵", query_value));
    }
    let width = span.axes[1].len;
    if width != queries.axes[1].len {
        return Err(FormulaError::new("value", usize::MAX, "row_span_residual 的特征轴长度不同"));
    }
    let cutoff = match args[2].value(name, 2)? {
        Value::Scalar(value) if value.is_finite() && *value >= 0.0 => *value,
        value => return Err(type_error(name, "有限的非负标量阈值", value)),
    };
    let svd = atlas_nla_core::svd::svd_vectors(&span.data, span.axes[0].len, width)
        .map_err(|error| FormulaError::new("value", usize::MAX, format!("{name}：{error}")))?;
    let stride = svd.values.len();
    let threshold = cutoff * svd.values[0];
    let rank = svd.values.iter().take_while(|&&value| value > threshold).count();
    let mut data = queries.data.clone();
    for (query, remainder) in queries.data.chunks_exact(width).zip(data.chunks_exact_mut(width)) {
        for column in 0..rank {
            let direction = svd.right.chunks_exact(stride).map(|row| row[column]);
            let coefficient: f64 = query.iter().zip(direction.clone()).map(|(x, v)| x * v).sum();
            for (out, v) in remainder.iter_mut().zip(direction) {
                *out -= coefficient * v;
            }
        }
    }
    Ok(Value::demote(finite_tensor(Tensor::new(queries.axes, data))?))
}

/// 圆法 Jacobi 求实对称矩阵的特征值：`row_major` 是 n×n 行主序元素，返回**升序**谱。
///
/// 为什么自己写而不引线代库：唯一入口与依赖表由 PROTOCOL 钉住（不引第二套 BLAS），
/// 而且这里只要特征值（不要特征向量），一屏就能写完并逐位核对。
///
/// 旋转取 (p,q) 平面内把 `a[p][q]` 消成 0 的那个角：
/// `θ = 0.5 · atan2(2 a_pq, a_qq − a_pp)`（于是 `|θ| ≤ π/4`，这是圆法收敛的标准取角），
/// 其余行列按 `Jᵀ A J` **显式**写出（不用累积式技巧：写错一个符号不会报错，
/// 只会静默交出错的谱 —— 这份实现与 `numpy.linalg.eigvalsh` 逐位对到 1e-13，
/// 见 `atlas_runtime/tests/test_spectral_kernel_oracle.py`）。
/// 120 轮上限是数值口径：不收敛就点名报错，不把未收敛的近似当特征值交出。
fn jacobi_eigenvalues(row_major: &[f64], n: usize) -> Result<Vec<f64>, FormulaError> {
    let mut a = row_major.to_vec();
    let scale = a.iter().fold(0.0f64, |acc, item| acc.max(item.abs()));
    if scale == 0.0 {
        return Ok(vec![0.0; n]);
    }
    let stop = scale * 1e-12;
    let ignore = scale * 1e-17;
    let mut converged = false;
    for _sweep in 0..120usize {
        let mut off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                off += a[p * n + q] * a[p * n + q];
            }
        }
        if off <= stop * stop {
            converged = true;
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let pivot = a[p * n + q];
                if pivot.abs() <= ignore {
                    continue;
                }
                let angle = 0.5 * (2.0 * pivot).atan2(a[q * n + q] - a[p * n + p]);
                let (cos, sin) = (angle.cos(), angle.sin());
                let (pp, qq) = (a[p * n + p], a[q * n + q]);
                a[p * n + p] = cos * cos * pp - 2.0 * sin * cos * pivot + sin * sin * qq;
                a[q * n + q] = sin * sin * pp + 2.0 * sin * cos * pivot + cos * cos * qq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;
                for k in 0..n {
                    if k == p || k == q {
                        continue;
                    }
                    let (kp, kq) = (a[k * n + p], a[k * n + q]);
                    a[k * n + p] = cos * kp - sin * kq;
                    a[p * n + k] = a[k * n + p];
                    a[k * n + q] = sin * kp + cos * kq;
                    a[q * n + k] = a[k * n + q];
                }
            }
        }
    }
    if !converged {
        return Err(FormulaError::new(
            "value",
            usize::MAX,
            format!("eigvalsh 在 120 轮 Jacobi 内没有收敛（{n}×{n}）；不把未收敛的近似当特征值交出"),
        ));
    }
    let mut eigen: Vec<f64> = (0..n).map(|index| a[index * n + index]).collect();
    eigen.sort_by(|left, right| left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal));
    for item in &eigen {
        if !item.is_finite() {
            return Err(FormulaError::new(
                "value",
                usize::MAX,
                format!("eigvalsh 得到非有限特征值 {item}；这样的谱没有定义"),
            ));
        }
    }
    Ok(eigen)
}
