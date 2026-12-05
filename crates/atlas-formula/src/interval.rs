//! 区间语义与反演：**逐 AST 节点**推导，绝不逐公式名。
//!
//! 这是设计 §2.2「一切求解能力从 IR 表达式 AST 推导」的落地：给定一个闭区间代数
//! （[`IntervalAlgebra`]）和一组操作数区间，[`eval`] 沿 AST 组合出结果的区间；
//! [`solve_var`] 反过来把一个变量的可行区间从结果区间推回。规则住在 AST 节点上
//! （`Number` / `Var` / `Neg` / `Binary` / `Call`），**不在公式名上**：
//!
//! - `Call` 命中一条用户公式 → 绑定实参后**递归进它的体**——这正是
//!   「新增一行公式后区间在不改 Rust 的前提下可用」的机制；
//! - `Call` 命中数学原语 → 用该原语的区间规则（sqrt / abs / exp / log /
//!   min / max / clamp / pow 的字面指数）；
//! - 没有可靠区间规则的（数组归约、gather、argmax、contract、未知核）
//!   返回 [`NotAnalyzable`]，**点名缺什么**——绝不静默放宽成无界、绝不猜。
//!
//! 这里的求值是**秩标量**（rank-scalar）口径：每个绑定是一个标量区间。数组载荷
//! 的归约没有单一的秩标量区间规则，返回 [`NotAnalyzable::Rank`]，不假装知道。

use std::collections::BTreeMap;

use crate::ast::{BinOp, Expr};
use crate::Library;

/// 缺什么能力导致区间/反演推不出来——带上**具体是什么**，不糊成一句错误。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NotAnalyzable {
    /// 需要的数学核没有区间规则（如数组归约、gather）。
    Kernel(String),
    /// 载荷是秩 ≥ 1 的数组，秩标量区间不适用。
    Rank(String),
    /// 表达式里有仿射/单调判定都覆盖不到的构造（如除法分母跨 0）。
    Unsupported(String),
}

impl NotAnalyzable {
    /// 人话原因（进入 `undetermined` / `needs_backend` 的 reason）。
    pub fn reason(&self) -> String {
        match self {
            Self::Kernel(name) => format!("原语 `{name}` 没有可靠的区间规则"),
            Self::Rank(name) => format!("`{name}` 作用于数组载荷，秩标量区间不适用"),
            Self::Unsupported(detail) => detail.clone(),
        }
    }
}

/// 闭区间代数：让 `atlas-compute` 更丰富的 `Interval`（1-ulp 外扩、空、meet）
/// 直接插进来，而不必把类型搬到本 crate。
pub trait IntervalAlgebra: Copy + Sized {
    /// 单点区间。
    fn point(value: f64) -> Self;
    /// 加法（保守外扩）。
    fn add(&self, other: &Self) -> Self;
    /// 减法。
    fn sub(&self, other: &Self) -> Self;
    /// 乘法。
    fn mul(&self, other: &Self) -> Self;
    /// 除法（保守；分母跨 0 时调用方须先用 [`contains_zero`] 拦下）。
    fn mul_div(&self, other: &Self) -> Self;
    /// 取负。
    fn neg(&self) -> Self;
    /// 开平方；含负数没有实根返回 `None`。
    fn sqrt(&self) -> Option<Self>;
    /// 自然指数。
    fn exp(&self) -> Self;
    /// 自然对数；非正返回 `None`。
    fn log(&self) -> Option<Self>;
    /// 绝对值。
    fn abs(&self) -> Self;
    /// 常数幂 `x^k`（k 为字面指数）。
    fn pow_const(&self, k: f64) -> Self;
    /// 逐端点最小 / 最大（区间 min/max 的 hull）。
    fn inf(&self, other: &Self) -> Self;
    /// 逐端点最大。
    fn sup(&self, other: &Self) -> Self;
    /// 是否为空。
    fn is_empty(&self) -> bool;
    /// 是否为单点。
    fn is_point(&self) -> bool;
    /// 是否包含 0（含端点）。
    fn contains_zero(&self) -> bool;
    /// 下界（空或未定义时 `None`）。
    fn lower(&self) -> Option<f64>;
    /// 上界。
    fn upper(&self) -> Option<f64>;
}

#[cfg(test)]
mod tests;

/// 表达式是否引用了变量 `var`。
pub fn contains_var(expr: &Expr, var: &str) -> bool {
    match expr {
        Expr::Number(..) => false,
        Expr::Var(name) => name == var,
        Expr::Neg(inner) => contains_var(inner, var),
        Expr::Binary(_, left, right) => contains_var(left, var) || contains_var(right, var),
        Expr::Let(bound, value, body) => {
            // `let var = … in …` 遮蔽外层同名：绑定名等于 `var` 时体内不再引用外层 `var`。
            contains_var(value, var) || (bound != var && contains_var(body, var))
        }
        Expr::Call(_, args) => args.iter().any(|arg| contains_var(arg, var)),
        Expr::Index(inner, sels) => {
            contains_var(inner, var)
                || sels.iter().any(|sel| match sel {
                    crate::Sel::At(expr) => contains_var(expr, var),
                    crate::Sel::Range(low, high) => {
                        low.iter().any(|e| contains_var(e, var))
                            || high.iter().any(|e| contains_var(e, var))
                    }
                })
        }
    }
}

/// 沿 AST 正向求出结果区间。
pub fn eval<I: IntervalAlgebra>(
    expr: &Expr,
    env: &BTreeMap<&str, I>,
    lib: &Library,
) -> Result<I, NotAnalyzable> {
    match expr {
        Expr::Number(value, _) => Ok(I::point(*value)),
        Expr::Var(name) => env
            .get(name.as_str())
            .copied()
            .ok_or_else(|| NotAnalyzable::Unsupported(format!("变量 `{name}` 没有绑定区间"))),
        Expr::Neg(inner) => Ok(eval(inner, env, lib)?.neg()),
        Expr::Binary(op, left, right) => {
            let left = eval(left, env, lib)?;
            let right = eval(right, env, lib)?;
            Ok(match op {
                BinOp::Add => left.add(&right),
                BinOp::Sub => left.sub(&right),
                BinOp::Mul => left.mul(&right),
                BinOp::Div => {
                    if right.contains_zero() {
                        return Err(NotAnalyzable::Unsupported(
                            "除法分母区间跨 0；商没有有限界，不猜符号".to_string(),
                        ));
                    }
                    left.mul_div(&right)
                }
                BinOp::ElementMul => {
                    return Err(NotAnalyzable::Rank("逐元素乘需要数组载荷".to_string()))
                }
                BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne => {
                    return Err(NotAnalyzable::Unsupported(
                        "比较产生布尔载荷，没有秩标量区间规则".to_string(),
                    ))
                }
            })
        }
        Expr::Let(bound, value, body) => {
            let value = eval(value, env, lib)?;
            let mut inner = env.clone();
            inner.insert(bound.as_str(), value);
            eval(body, &inner, lib)
        }
        Expr::Index(..) => Err(NotAnalyzable::Rank("索引/切片作用于数组载荷".to_string())),
        Expr::Call(name, args) => eval_call(name, args, env, lib),
    }
}

fn eval_call<I: IntervalAlgebra>(
    name: &str,
    args: &[Expr],
    env: &BTreeMap<&str, I>,
    lib: &Library,
) -> Result<I, NotAnalyzable> {
    // 用户公式：绑定实参后递归进它的体——这就是「加一行公式区间即生效」。
    if let Some(compiled) = lib.get(name) {
        if args.len() != compiled.formula.params.len() {
            return Err(NotAnalyzable::Unsupported(format!(
                "公式 `{name}` 需要 {} 个实参，收到 {}",
                compiled.formula.params.len(),
                args.len()
            )));
        }
        let mut inner: BTreeMap<&str, I> = BTreeMap::new();
        for (param, arg) in compiled.formula.params.iter().zip(args) {
            inner.insert(param.name.as_str(), eval(arg, env, lib)?);
        }
        return eval(&compiled.formula.body, &inner, lib);
    }
    // 数学原语：逐原语的秩标量区间规则。数组归约 / gather / argmax 没有秩标量规则。
    let one = |index: usize| -> Result<I, NotAnalyzable> {
        args.get(index)
            .map(|arg| eval(arg, env, lib))
            .unwrap_or_else(|| Err(NotAnalyzable::Unsupported(format!("`{name}` 参数不足"))))
    };
    match name {
        "sqrt" => {
            let v = one(0)?;
            v.sqrt().ok_or_else(|| {
                NotAnalyzable::Unsupported(format!("`sqrt` 的区间含负数；实数域无定义"))
            })
        }
        "exp" => Ok(one(0)?.exp()),
        "log1p" => I::point(1.0).add(&one(0)?).log().ok_or_else(|| {
            NotAnalyzable::Unsupported("log1p 要求区间内 x > -1".into())
        }),
        "log" => {
            let v = one(0)?;
            v.log().ok_or_else(|| {
                NotAnalyzable::Unsupported("`log` 的定义域是正数；区间含 0 或负".to_string())
            })
        }
        "abs" => Ok(one(0)?.abs()),
        "min" | "max" => {
            // 秩标量：两参数逐点选择；单参数是数组归约 → 无秩标量规则。
            if args.len() != 2 {
                return Err(NotAnalyzable::Rank(format!("`{name}` 的数组归约")));
            }
            let left = one(0)?;
            let right = one(1)?;
            Ok(if name == "min" {
                left.inf(&right)
            } else {
                left.sup(&right)
            })
        }
        "clamp" => {
            if args.len() != 3 {
                return Err(NotAnalyzable::Unsupported("`clamp` 需要三个参数".to_string()));
            }
            let value = one(0)?;
            let low = one(1)?;
            let high = one(2)?;
            // 逐端点：value 先 sup(low) 再 inf(high)。
            Ok(value.sup(&low).inf(&high))
        }
        "pow" => {
            if args.len() != 2 {
                return Err(NotAnalyzable::Unsupported("`pow` 需要两个参数".to_string()));
            }
            let base = one(0)?;
            // 指数必须是字面量（秩标量幂规则要求已知常数指数）。
            match &args[1] {
                Expr::Number(k, _) => Ok(base.pow_const(*k)),
                _ => Err(NotAnalyzable::Unsupported(
                    "`pow` 的指数必须是字面常数才有秩标量区间规则".to_string(),
                )),
            }
        }
        // 全体归约 / 形状相关 / 对象相关：没有秩标量区间规则，点名缺什么。
        other if crate::eval::ARRAY_KERNELS.contains(&other) => {
            Err(NotAnalyzable::Kernel(format!("{other}（数组/核，无秩标量区间规则）")))
        }
        other => Err(NotAnalyzable::Kernel(other.to_string())),
    }
}

/// 从结果区间反推变量 `var` 的可行区间（单一约束的区间相容收缩）。
///
/// 逐 AST 节点把 `expr = target` 解出关于 `var` 的一侧；另一侧用 [`eval`] 求出区间。
/// 无法可靠反推的形态（`var` 不出现、两侧都含 `var`、非单调核、分母跨 0）返回 `None`
/// ——**不猜**，交由调用点记 `undetermined` / `region`。
pub fn solve_var<I: IntervalAlgebra>(
    expr: &Expr,
    var: &str,
    target: I,
    env: &BTreeMap<&str, I>,
    lib: &Library,
) -> Option<I> {
    if target.is_empty() || !contains_var(expr, var) {
        return None;
    }
    match expr {
        Expr::Var(name) if name == var => Some(target),
        Expr::Neg(inner) => solve_var(inner, var, target.neg(), env, lib),
        Expr::Binary(op, left, right) => match op {
            BinOp::Add => {
                if contains_var(left, var) && !contains_var(right, var) {
                    let rest = eval(right, env, lib).ok()?;
                    solve_var(left, var, target.sub(&rest), env, lib)
                } else if contains_var(right, var) && !contains_var(left, var) {
                    let rest = eval(left, env, lib).ok()?;
                    solve_var(right, var, target.sub(&rest), env, lib)
                } else {
                    None
                }
            }
            BinOp::Sub => {
                if contains_var(left, var) && !contains_var(right, var) {
                    let rest = eval(right, env, lib).ok()?;
                    // x - rest = target  =>  x = target + rest
                    solve_var(left, var, target.add(&rest), env, lib)
                } else if contains_var(right, var) && !contains_var(left, var) {
                    let whole = eval(left, env, lib).ok()?;
                    // whole - x = target  =>  x = whole - target
                    solve_var(right, var, whole.sub(&target), env, lib)
                } else {
                    None
                }
            }
            BinOp::Mul => {
                if contains_var(left, var) && !contains_var(right, var) {
                    let factor = eval(right, env, lib).ok()?;
                    if factor.contains_zero() {
                        return None;
                    }
                    solve_var(left, var, target.mul_div(&factor), env, lib)
                } else if contains_var(right, var) && !contains_var(left, var) {
                    let factor = eval(left, env, lib).ok()?;
                    if factor.contains_zero() {
                        return None;
                    }
                    solve_var(right, var, target.mul_div(&factor), env, lib)
                } else {
                    None
                }
            }
            BinOp::Div => {
                if contains_var(left, var) && !contains_var(right, var) {
                    let divisor = eval(right, env, lib).ok()?;
                    if divisor.contains_zero() {
                        return None;
                    }
                    // x / divisor = target  =>  x = target * divisor
                    solve_var(left, var, target.mul(&divisor), env, lib)
                } else if contains_var(right, var) && !contains_var(left, var) {
                    if target.contains_zero() {
                        return None;
                    }
                    let numerator = eval(left, env, lib).ok()?;
                    // numerator / x = target  =>  x = numerator / target
                    solve_var(right, var, numerator.mul_div(&target), env, lib)
                } else {
                    None
                }
            }
            _ => None,
        },
        Expr::Call(name, args) => solve_call(name, args, var, target, env, lib),
        // let / index 不在单约束反演的保守口径里：不猜。
        _ => None,
    }
}

fn solve_call<I: IntervalAlgebra>(
    name: &str,
    args: &[Expr],
    var: &str,
    target: I,
    env: &BTreeMap<&str, I>,
    lib: &Library,
) -> Option<I> {
    // 用户公式：绑定实参（含被反演的 `var`），递归进体。
    if let Some(compiled) = lib.get(name) {
        if args.len() != compiled.formula.params.len() {
            return None;
        }
        let mut inner: BTreeMap<&str, I> = BTreeMap::new();
        for (param, arg) in compiled.formula.params.iter().zip(args) {
            inner.insert(param.name.as_str(), eval(arg, env, lib).ok()?);
        }
        return solve_var(&compiled.formula.body, var, target, &inner, lib);
    }
    // 单调原语的反函数；非单调 / 归约不收缩（返回 None）。
    if args.len() == 1 && contains_var(&args[0], var) {
        return match name {
            "sqrt" => {
                // x² 且 target ≥ 0。
                if target.lower().map(|v| v < 0.0).unwrap_or(true) {
                    return None;
                }
                solve_var(&args[0], var, target.mul(&target), env, lib)
            }
            "exp" => {
                // ln(target)，要求 target 严格为正。
                target.log().and_then(|inv| solve_var(&args[0], var, inv, env, lib))
            }
            "log" => {
                // exp(target)。
                solve_var(&args[0], var, target.exp(), env, lib)
            }
            // abs 非单调（|x|=target 有两支）：不猜符号、不收缩。
            _ => None,
        };
    }
    None
}
