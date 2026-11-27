//! Unit and shape unification shared by formula checks.
//!
//! 这里也是**定义期量纲判定的唯一落点**：每一处量纲等式（加减两侧、比较两侧、
//! 返回类型、调用实参、内核约束）都经过 [`unify`]，判定逐处收进 [`Subst`]。
use num_bigint::BigInt;

use super::*;
use crate::dimension::Verdict;

pub(super) fn instantiate(signature: &Signature) -> (Vec<Inferred>, Inferred) {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let base = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let rename = |ty: &Ty| -> Inferred {
        let dim = match &ty.base {
            Base::Named(unit) => UnitExpr::of(unit),
            Base::Var(name) => UnitExpr::var(&format!("{name}@{base}")),
            Base::Expr(dim) => {
                let mut renamed = dim.clone();
                for name in dim.variables() {
                    if UnitExpr::is_variable_name(name) {
                        renamed = renamed
                            .substitute(name, &UnitExpr::var(&format!("{}@{base}", &name[1..])));
                    }
                }
                renamed
            }
        };
        Inferred {
            dim,
            rank: ty.rank,
            unit: match &ty.base {
                Base::Named(unit) => Some(unit.clone()),
                _ => None,
            },
            axes: ty.axes.clone(),
        }
    };
    let params = signature.params.iter().map(rename).collect();
    (params, rename(&signature.ret))
}

/// 代入已知替换并化简。
pub fn normalize(dim: &UnitExpr, subst: &Subst) -> UnitExpr {
    let mut current = dim.clone();
    // 变量可能链式绑定（u → v → count），这里迭代到不动点。
    let mut visited = std::collections::BTreeSet::new();
    while visited.insert(current.clone()) {
        let vars: Vec<String> = current.variables().iter().map(|s| s.to_string()).collect();
        let mut changed = false;
        for var in vars {
            if let Some(replacement) = subst.dimensions.get(&var) {
                current = current.substitute(&var, replacement);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    current
}

/// 追踪裸单位变量的具名身份，保留 ratio/share 等同维度但不同的标签。
pub(super) fn nominal_of(value: &Inferred, subst: &Subst) -> Option<Unit> {
    if let Some(unit) = &value.unit {
        return Some(unit.clone());
    }
    let mut dim = value.dim.clone();
    let mut visited = std::collections::BTreeSet::new();
    while let Some(var) = bare_var(&dim) {
        if !visited.insert(var.to_string()) {
            return None;
        }
        if let Some(unit) = subst.labels.get(var) {
            return Some(unit.clone());
        }
        dim = subst.dimensions.get(var)?.clone();
    }
    None
}

fn bind_nominal(value: &Inferred, unit: &Unit, subst: &mut Subst) {
    if value.unit.is_none() {
        if let Some(var) = bare_var(&value.dim) {
            subst.labels.insert(var.to_string(), unit.clone());
        }
    }
}

/// 调用点的统一：声明秩是**下限**（[`Rank::accepts`]），维度和单位身份走 [`unify`]。
///
/// 需要把实参的秩压到声明的秩上再统一维度，是因为两者在这里职责不同：
/// 秩问的是「这份载荷至少有没有声明的形状」，维度问的是「是不是同一个量纲」。
pub(super) fn unify_argument(
    want: &Inferred,
    got: &Inferred,
    subst: &mut Subst,
    what: &str,
) -> Result<(), FormulaError> {
    // 命名轴两侧都说得出名字时必须相容（同名或一侧匿名）；外部实参说不出名字，
    // 它的轴全是匿名槽位，天然通过——轴名在公式体内按声明绑定。
    if want.rank == got.rank && !axes_compatible(&want.axes, &got.axes) {
        return Err(FormulaError::new(
            "unit",
            usize::MAX,
            format!(
                "{what}的命名轴不一致（`[{}]` 与 `[{}]`）；同名轴才能承接，Atlas 不猜位置",
                want.axes.join(","),
                got.axes.join(",")
            ),
        ));
    }
    if (want.rank == Rank::Scalar && got.rank != Rank::Scalar) || !want.rank.accepts(got.rank) {
        return Err(FormulaError::new(
            "unit",
            usize::MAX,
            format!(
                "{what}的秩不成立：公式需要{}，实参是{}；缺的形状不由展平或重塑补出来",
                want.rank.label(),
                got.rank.label()
            ),
        ));
    }
    let aligned = Inferred {
        rank: want.rank,
        ..got.clone()
    };
    unify(want, &aligned, subst, what)
}

/// 统一两个类型：维度相等、秩相等；单个变量的方程直接解出来。
///
/// **缺单位声明（`unknown`）在这里既不绑定也不报错**：一侧缺 ⇒ 该处判为
/// [`Verdict::Unknown`]，两侧都缺 ⇒ [`Verdict::Unchecked`]，然后原样返回。
/// 把缺声明绑定成对面的实际单位就是「冒充一致」，把缺声明判成不一致又会让
/// 所有未声明单位的公式变红——两者都不做。判定逐处收进 [`Subst`]，
/// 由 [`crate::check::check_with_report`] 汇总成定义期报告。
pub fn unify(
    left: &Inferred,
    right: &Inferred,
    subst: &mut Subst,
    what: &str,
) -> Result<(), FormulaError> {
    if left.rank != right.rank {
        return Err(FormulaError::new(
            "unit",
            usize::MAX,
            format!(
                "{what}的秩不一致（`{}` {} 与 `{}` {}）；同一条式子里两侧必须是同一个秩，\
                 Atlas 不展平也不重塑",
                left.label(),
                left.rank.label(),
                right.label(),
                right.rank.label()
            ),
        ));
    }
    let left_dim = normalize(&left.dim, subst);
    let right_dim = normalize(&right.dim, subst);
    // 缺声明是「没有事实」，不是「量纲为 1」：先于任何身份比对与方程求解处理。
    if left_dim.is_unknown() || right_dim.is_unknown() {
        let verdict = if left_dim.is_unknown() && right_dim.is_unknown() {
            Verdict::Unchecked
        } else {
            Verdict::Unknown
        };
        subst.record(Finding::new(
            what,
            left_dim.label(),
            right_dim.label(),
            verdict,
        ));
        return Ok(());
    }
    let left_unit = nominal_of(left, subst);
    let right_unit = nominal_of(right, subst);
    let left_label = side_label(&left_unit, &left_dim);
    let right_label = side_label(&right_unit, &right_dim);
    if let (Some(left_unit), Some(right_unit)) = (&left_unit, &right_unit) {
        if !crate::equivalent_units(left_unit, right_unit) {
            subst.record(Finding::new(
                what,
                left_label.clone(),
                right_label.clone(),
                Verdict::Inconsistent,
            ));
            return Err(FormulaError::new(
                "unit",
                usize::MAX,
                format!(
                    "{what}的单位身份不同（`{}` 与 `{}`）；不同单位不隐式换算",
                    left_unit.as_str(),
                    right_unit.as_str()
                ),
            ));
        }
    }
    if let Some(unit) = &left_unit {
        bind_nominal(right, unit, subst);
    }
    if let Some(unit) = &right_unit {
        bind_nominal(left, unit, subst);
    }
    if left_dim == right_dim {
        subst.record(Finding::new(
            what,
            left_label,
            right_label,
            Verdict::Consistent,
        ));
        return Ok(());
    }
    // 一侧是裸变量（指数 1）就直接绑定：这是多态调用最常见的统一。
    if let Some(var) = bare_var(&left_dim) {
        if !right_dim.variables().contains(&var) {
            let outcome = bind(var, &right_dim, subst, what);
            return record_outcome(outcome, subst, what, &left_label, &right_label);
        }
    }
    if let Some(var) = bare_var(&right_dim) {
        if !left_dim.variables().contains(&var) {
            let outcome = bind(var, &left_dim, subst, what);
            return record_outcome(outcome, subst, what, &left_label, &right_label);
        }
    }
    // L / R = variable^k * rest = 1，因此 variable = rest^(-1/k)。
    // 选一个变量表示为其余自由变量的表达式，不把自由变量枚举成常数。
    let equation = left_dim.div(&right_dim);
    let var = equation.variables().into_iter().find(|name| UnitExpr::is_variable_name(name));
    let Some(var) = var else {
        subst.record(Finding::new(
            what,
            left_label,
            right_label,
            Verdict::Inconsistent,
        ));
        return Err(FormulaError::new(
            "unit",
            usize::MAX,
            format!(
                "{what}的维度不同（`{}` 与 `{}`）；具名单位之间不隐式换算",
                left_dim.label(),
                right_dim.label()
            ),
        ));
    };
    let k = equation.exponent(var);
    let inverse = -BigRational::from_integer(BigInt::from(1)) / k;
    let solution = equation.without(var).pow(&inverse);
    let outcome = bind(var, &solution, subst, what);
    record_outcome(outcome, subst, what, &left_label, &right_label)
}

/// 一侧量纲的人话写法：说得出具名身份就用身份，否则用指数表达式。
fn side_label(unit: &Option<Unit>, dim: &UnitExpr) -> String {
    match unit {
        Some(unit) => unit.as_str().to_string(),
        None => dim.label(),
    }
}

/// 把一次方程求解的结果登记成判定：解得出来 ⇒ 一致，解不出来 ⇒ 不一致。
fn record_outcome(
    outcome: Result<(), FormulaError>,
    subst: &mut Subst,
    what: &str,
    left: &str,
    right: &str,
) -> Result<(), FormulaError> {
    subst.record(Finding::new(
        what,
        left,
        right,
        if outcome.is_ok() {
            Verdict::Consistent
        } else {
            Verdict::Inconsistent
        },
    ));
    outcome
}

/// 裸变量：只有一个因子、指数 1，且是类型变量。
pub(super) fn bare_var(dim: &UnitExpr) -> Option<&str> {
    let names = dim.variables();
    if names.len() == 1
        && dim.exponent(names[0]) == BigRational::from_integer(BigInt::from(1))
        && UnitExpr::is_variable_name(names[0])
    {
        Some(names[0])
    } else {
        None
    }
}

fn bind(var: &str, value: &UnitExpr, subst: &mut Subst, what: &str) -> Result<(), FormulaError> {
    // 先按现有替换化简，再查出现：否则 u→v、v→u 这种间接环会漏过检查，
    // 让 normalize 在 32 次上限后返回一个没解完的类型。
    let value = normalize(value, subst);
    if value.variables().iter().any(|name| *name == var) {
        return Err(FormulaError::new(
            "unit",
            usize::MAX,
            format!("{what}的单位变量 `{var}` 出现在自己的解里；这是无限类型"),
        ));
    }
    subst.dimensions.insert(var.to_string(), value);
    Ok(())
}
