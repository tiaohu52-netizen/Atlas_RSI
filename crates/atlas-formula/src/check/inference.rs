//! 类型推导：从 AST 自底向上推出单位、秩与命名轴（`let` 绑定、索引/切片的轴变化、
//! 掩码与比较产生的 `flag` 载荷都在这里算，不写第二张表）。

use super::*;
use super::binary_rules::*;
use super::kernels::*;
use crate::dimension::Verdict;

pub(super) fn infer(
    expr: &Expr,
    env: &BTreeMap<&str, Inferred>,
    bound_axes: &BTreeSet<String>,
    lib: &BTreeMap<String, Signature>,
    context: &str,
    subst: &mut Subst,
) -> Result<Inferred, FormulaError> {
    match expr {
        Expr::Number(..) => Ok(Inferred {
            dim: UnitExpr::one(),
            rank: Rank::Scalar,
            unit: None,
            axes: Vec::new(),
        }),
        Expr::Var(name) => env.get(name.as_str()).cloned().ok_or_else(|| {
            FormulaError::new(
                "unknown_name",
                usize::MAX,
                format!(
                    "公式 `{context}` 引用了未声明的名字 `{name}`（轴名必须由某个参数的形状声明绑定）"
                ),
            )
        }),
        Expr::Neg(inner) => infer(inner, env, bound_axes, lib, context, subst),
        Expr::Binary(op, left, right) => {
            let left = infer(left, env, bound_axes, lib, context, subst)?;
            let right = infer(right, env, bound_axes, lib, context, subst)?;
            binary(*op, &left, &right, subst, context)
        }
        Expr::Call(name, args) => {
            let mut slots: Vec<Slot> = Vec::with_capacity(args.len());
            for arg in args {
                // 轴名槽位：只有轴内核的实参、且该 Var 不是任何值名字时，才按轴名解析。
                if let Expr::Var(candidate) = arg {
                    if AXIS_KERNELS.contains(&name.as_str())
                        && bound_axes.contains(candidate.as_str())
                        && !env.contains_key(candidate.as_str())
                    {
                        slots.push(Slot::Axis(candidate.clone()));
                        continue;
                    }
                }
                let inferred = infer(arg, env, bound_axes, lib, context, subst)?;
                slots.push(Slot::Value(inferred, is_literal(arg)));
            }
            call(name, &slots, args, lib, subst, context)
        }
        Expr::Let(name, value, body) => {
            let value_type = infer(value, env, bound_axes, lib, context, subst)?;
            if env.contains_key(name.as_str()) {
                return Err(FormulaError::new(
                    "syntax",
                    usize::MAX,
                    format!(
                        "公式 `{context}` 的 `let {name}` 遮蔽了外层同名名字；遮蔽不是重绑定，请另取名字"
                    ),
                ));
            }
            let mut inner_env = env.clone();
            inner_env.insert(name.as_str(), value_type);
            infer(body, &inner_env, bound_axes, lib, context, subst)
        }
        Expr::Index(inner, sels) => {
            let base = infer(inner, env, bound_axes, lib, context, subst)?;
            if sels.len() > base.rank.arity() {
                return Err(FormulaError::new(
                    "unit",
                    usize::MAX,
                    format!(
                        "公式 `{context}` 的索引给了 {} 个选择器，但被索引的 `{}` 只有 {} 条声明轴；\
                         Atlas 不重塑也不补匿名轴",
                        sels.len(),
                        base.label(),
                        base.rank.arity()
                    ),
                ));
            }
            // 选择器按声明顺序逐条作用；未写到的尾部轴默认整条保留。
            let mut removed: Vec<usize> = Vec::new();
            for (position, sel) in sels.iter().enumerate() {
                if matches!(sel, Sel::At(_)) {
                    removed.push(position);
                }
                let bounds: Vec<&Expr> = match sel {
                    Sel::At(expr) => vec![expr],
                    Sel::Range(low, high) => low.iter().chain(high.iter()).collect(),
                };
                for bound in bounds {
                    let bound_type = infer(bound, env, bound_axes, lib, context, subst)?;
                    if bound_type.rank != Rank::Scalar {
                        return Err(FormulaError::new(
                            "unit",
                            usize::MAX,
                            format!(
                                "公式 `{context}` 的索引 / 切片边界需要标量，收到{}；位置数不来自数组",
                                bound_type.rank.label()
                            ),
                        ));
                    }
                }
            }
            let axes: Vec<String> = base
                .axes
                .iter()
                .enumerate()
                .filter(|(position, _)| !removed.contains(position))
                .map(|(_, name)| name.clone())
                .collect();
            Ok(Inferred {
                dim: base.dim.clone(),
                unit: base.unit.clone(),
                rank: Rank::from_arity(axes.len()).unwrap_or(Rank::Scalar),
                axes,
            })
        }
    }
}

/// 字面量可以和任何单位统一：`clamp(x, 0, 1)` 的 0/1 不该逼出单位，
/// 但变量之间的单位不一致必须拒绝。
pub(super) fn is_literal(expr: &Expr) -> bool {
    match expr {
        Expr::Number(..) => true,
        Expr::Neg(inner) => is_literal(inner),
        Expr::Binary(BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div, left, right) => {
            is_literal(left) && is_literal(right)
        }
        _ => false,
    }
}

/// 纯数字字面量树求值：`pow(x, 2)` 的指数要拿到具体的数才能折进单位指数。
///
/// 精确有理语义：字面量按源文本进值（`pow(x, 0.1)` 的指数是 1/10，不是 f64
/// 舍入后的二进制分数）——类型层与精确求值层吃同一份语义。
pub fn literal_exact(expr: &Expr) -> Option<num_rational::BigRational> {
    use num_traits::Zero;
    match expr {
        Expr::Number(_, raw) => crate::exact::parse_number(raw).ok(),
        Expr::Neg(inner) => literal_exact(inner).map(|value| -value),
        Expr::Binary(op, left, right) => {
            let left = literal_exact(left)?;
            let right = literal_exact(right)?;
            match op {
                BinOp::Add => Some(left + right),
                BinOp::Sub => Some(left - right),
                BinOp::Mul => Some(left * right),
                BinOp::Div if !right.is_zero() => Some(left / right),
                _ => None,
            }
        }
        _ => None,
    }
}

/// 纯数字字面量树求值：`pow(x, 2)` 的指数要拿到具体的数才能折进单位指数。
pub(super) fn literal_number(expr: &Expr) -> Option<f64> {
    literal_exact(expr).and_then(|value| {
        use num_traits::ToPrimitive;
        value.to_f64()
    })
}

/// 两条轴声明是否相容：长度一致，且每个槽位要么同名、要么至少一侧匿名。
pub(super) fn axes_compatible(left: &[String], right: &[String]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(mine, other)| mine == other || mine.is_empty() || other.is_empty())
}

/// 相容时的名字合并：匿名槽采纳有名字的一侧。
pub(super) fn axes_merge(left: &[String], right: &[String]) -> Vec<String> {
    left.iter()
        .zip(right)
        .map(|(mine, other)| {
            if mine.is_empty() {
                other.clone()
            } else {
                mine.clone()
            }
        })
        .collect()
}

/// 小侧轴全部命名、互不重名且都能在大侧找到同名轴 → 允许按名字广播（只看名字；
/// 长度一致的核对在运行时，跨长度是 `value` 错误）。
pub(super) fn named_subset(small: &Inferred, big: &Inferred) -> bool {
    if small.rank.arity() == 0 || small.rank.arity() >= big.rank.arity() {
        return false;
    }
    if small.axes.iter().any(|name| name.is_empty()) {
        return false;
    }
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    small
        .axes
        .iter()
        .all(|name| seen.insert(name.as_str()) && big.axis_position(name).is_some())
}

pub(super) fn require_array(context: &str, name: &str, got: &Inferred) -> Result<(), FormulaError> {
    if got.rank == Rank::Scalar {
        return Err(FormulaError::new(
            "unit",
            usize::MAX,
            format!(
                "公式 `{context}` 的 `{name}` 需要秩 ≥ 1 的数组，收到{}；秩不靠展平或重塑补齐",
                got.rank.label()
            ),
        ));
    }
    Ok(())
}

/// 轴名 → 该类型里的槽位；找不到就是 `axis` 类错误（不猜位置）。
pub(super) fn require_axis_position(
    context: &str,
    name: &str,
    ty: &Inferred,
    axis: &str,
) -> Result<usize, FormulaError> {
    ty.axis_position(axis).ok_or_else(|| {
        FormulaError::new(
            "axis",
            usize::MAX,
            format!(
                "公式 `{context}` 的 `{name}` 引用轴 `{axis}`，但实参 `{}` 的声明形状里没有同名轴；\
                 匿名轴不参与名字查找",
                ty.label()
            ),
        )
    })
}

/// 全体归约的类型规则：任何 ≥ 1 的秩都只有唯一含义（把所有元素折起来），
/// 返回标量与元素单位。这是内核对形状多态的陈述，不是算子白名单。
pub(super) fn full_reduction(
    context: &str,
    name: &str,
    value: &Inferred,
    subst: &Subst,
) -> Result<Inferred, FormulaError> {
    require_array(context, name, value)?;
    Ok(Inferred {
        dim: value.dim.clone(),
        rank: Rank::Scalar,
        unit: nominal_of(value, subst),
        axes: Vec::new(),
    })
}

/// 按轴归约的类型规则：去掉名字对应的那条轴；结果单位与全体归约同一条规则。
pub(super) fn axis_reduction(
    context: &str,
    name: &str,
    value: &Inferred,
    axis: &str,
) -> Result<Inferred, FormulaError> {
    require_array(context, name, value)?;
    let position = require_axis_position(context, name, value, axis)?;
    Ok(value.without_axis(position))
}

/// 「值 + 可选轴」形态的归约内核（`sum` / `mean` / `prod` / …）共用实现。
pub(super) fn reduction_with_axis(
    context: &str,
    name: &str,
    slots: &[Slot],
    subst: &Subst,
) -> Result<Inferred, FormulaError> {
    let value = slots[0].value(context, name, 0)?;
    match axis_expected(slots.get(1), context, name, 1)? {
        None => full_reduction(context, name, value, subst),
        Some(axis) => axis_reduction(context, name, value, &axis),
    }
}

/// 无量纲约束：log / exp / sin / cos / softmax 的数学只对无量纲读数有定义
/// （设计 §2.1，「由类型检查拒绝，不靠约定」）。自由单位变量在这里就约束成无量纲，
/// 调用点用有量纲单位实例化时会被同一个规则拒绝；具名有量纲单位直接报错。
///
/// 缺单位声明（`unknown`）**不是**无量纲：这里判为未判定并如实登记，
/// 既不放行成「一致」，也不拒绝成「不一致」。
pub(super) fn require_dimensionless(
    context: &str,
    name: &str,
    value: &Inferred,
    subst: &mut Subst,
) -> Result<(), FormulaError> {
    let dim = normalize(&value.dim, subst);
    let site = format!("公式 `{context}` 的 `{name}` 输入（必须无量纲）");
    if dim.is_unknown() {
        subst.record(Finding::new(site, dim.label(), "1", Verdict::Unknown));
        return Ok(());
    }
    if dim.is_dimensionless() {
        subst.record(Finding::new(site, dim.label(), "1", Verdict::Consistent));
        return Ok(());
    }
    if dim
        .variables()
        .iter()
        .any(|factor| UnitExpr::is_variable_name(factor))
    {
        return unify(
            value,
            &Inferred {
                dim: UnitExpr::one(),
                rank: value.rank,
                unit: None,
                axes: value.axes.clone(),
            },
            subst,
            &site,
        );
    }
    subst.record(Finding::new(site, dim.label(), "1", Verdict::Inconsistent));
    Err(FormulaError::new(
        "unit",
        usize::MAX,
        format!(
            "公式 `{context}` 的 `{name}` 要求无量纲输入，收到 `{}`；\
             log / exp / sin / cos / softmax 不对有量纲读数求值，这条约束由类型检查拒绝",
            value.label()
        ),
    ))
}

/// `index` 单位要求：已知具名单位必须是 `index`；自由变量约束成 `index`。
/// 缺单位声明与 [`require_dimensionless`] 同一口径：判为未判定，不冒充一致。
pub(super) fn require_index_unit(
    context: &str,
    name: &str,
    index: &Inferred,
    subst: &mut Subst,
) -> Result<(), FormulaError> {
    let want = UnitExpr::of(&Unit::from_name("index"));
    let dim = normalize(&index.dim, subst);
    let site = format!("公式 `{context}` 的 `{name}` 索引载荷（单位必须是 `index`）");
    if dim.is_unknown() {
        subst.record(Finding::new(
            site,
            dim.label(),
            want.label(),
            Verdict::Unknown,
        ));
        return Ok(());
    }
    if dim == want {
        subst.record(Finding::new(
            site,
            dim.label(),
            want.label(),
            Verdict::Consistent,
        ));
        return Ok(());
    }
    if dim
        .variables()
        .iter()
        .any(|factor| UnitExpr::is_variable_name(factor))
    {
        return unify(
            index,
            &Inferred {
                dim: want,
                rank: index.rank,
                unit: Some(Unit::from_name("index")),
                axes: index.axes.clone(),
            },
            subst,
            &site,
        );
    }
    subst.record(Finding::new(
        site,
        dim.label(),
        want.label(),
        Verdict::Inconsistent,
    ));
    Err(FormulaError::new(
        "unit",
        usize::MAX,
        format!(
            "公式 `{context}` 的 `{name}` 索引载荷单位必须是 `index`，收到 `{}`；\
             下标不是无量纲读数",
            index.label()
        ),
    ))
}

pub(super) fn arity_error(context: &str, name: &str, want: usize, got: usize) -> FormulaError {
    FormulaError::new(
        "arity",
        usize::MAX,
        format!("公式 `{context}` 调用 `{name}` 需要 {want} 个参数，收到 {got}"),
    )
}
