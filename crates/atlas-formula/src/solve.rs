//! Conservative linear inversion for formulas.
//!
//! Only expressions that are provably affine in one variable are inverted:
//! `x + c`, `c * x`, `x / c`, `(a*x) + b`, and arithmetic over constants.
//! Products of two variable-dependent terms, division by a variable-dependent
//! denominator, array operators, and unknown calls return `None` instead of a
//! guessed answer.

use std::collections::BTreeMap;

use crate::ast::{BinOp, Expr};
use crate::eval::eval_compiled;
use crate::{Compiled, Library, Value};

/// Return `(a, b)` such that the expression equals `a * var + b`, with all
/// other variables bound by `env`. `None` means not provably affine.
pub fn linear_form(expr: &Expr, var: &str, env: &BTreeMap<String, f64>) -> Option<(f64, f64)> {
    match expr {
        Expr::Number(value, _) => Some((0.0, *value)),
        Expr::Var(name) => {
            if name == var {
                Some((1.0, 0.0))
            } else {
                Some((0.0, *env.get(name)?))
            }
        }
        Expr::Neg(inner) => {
            let (a, b) = linear_form(inner, var, env)?;
            Some((-a, -b))
        }
        Expr::Binary(op, left, right) => match op {
            BinOp::Add => {
                let (a1, b1) = linear_form(left, var, env)?;
                let (a2, b2) = linear_form(right, var, env)?;
                Some((a1 + a2, b1 + b2))
            }
            BinOp::Sub => {
                let (a1, b1) = linear_form(left, var, env)?;
                let (a2, b2) = linear_form(right, var, env)?;
                Some((a1 - a2, b1 - b2))
            }
            BinOp::Mul => {
                let (a1, _) = linear_form(left, var, env)?;
                let (a2, _) = linear_form(right, var, env)?;
                match (a1 == 0.0, a2 == 0.0) {
                    (true, true) => Some((0.0, constant_value(expr, env)?)),
                    (true, false) => {
                        let coefficient = constant_value(left, env)?;
                        let (a, b) = linear_form(right, var, env)?;
                        Some((coefficient * a, coefficient * b))
                    }
                    (false, true) => {
                        let coefficient = constant_value(right, env)?;
                        let (a, b) = linear_form(left, var, env)?;
                        Some((coefficient * a, coefficient * b))
                    }
                    (false, false) => None,
                }
            }
            BinOp::Div => {
                let (a1, b1) = linear_form(left, var, env)?;
                let (a2, _) = linear_form(right, var, env)?;
                if a2 != 0.0 {
                    // Dividing by a variable-dependent expression is not affine.
                    return None;
                }
                let divisor = constant_value(right, env)?;
                if !divisor.is_finite() || divisor == 0.0 {
                    return None;
                }
                Some((a1 / divisor, b1 / divisor))
            }
            BinOp::ElementMul => None,
            // 比较运算不是仿射关系的一部分：保守返回 None，不猜。
            BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne => None,
        },
        // 调用、绑定与索引都不在“单变量仿射”的保守口径里：返回 None，不猜。
        Expr::Call(_, _) | Expr::Let(..) | Expr::Index(..) => None,
    }
}

fn constant_value(expr: &Expr, env: &BTreeMap<String, f64>) -> Option<f64> {
    match expr {
        Expr::Number(value, _) => Some(*value),
        Expr::Var(name) => env.get(name).copied(),
        Expr::Neg(inner) => Some(-constant_value(inner, env)?),
        Expr::Binary(op, left, right) => {
            let left = constant_value(left, env)?;
            let right = constant_value(right, env)?;
            match op {
                BinOp::Add => Some(left + right),
                BinOp::Sub => Some(left - right),
                BinOp::Mul => Some(left * right),
                BinOp::Div => (right != 0.0).then_some(left / right),
                BinOp::ElementMul => None,
                BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne => None,
            }
        }
        Expr::Call(_, _) | Expr::Let(..) | Expr::Index(..) => None,
    }
}

/// Solve `compiled(var, env) = target` when the body is affine in `var`.
///
/// The candidate is verified by actually evaluating the formula; a candidate
/// that does not reproduce the target is rejected, not rounded into place.
pub fn solve_linear(
    compiled: &Compiled,
    var: &str,
    env: &BTreeMap<String, f64>,
    library: &Library,
    target: f64,
) -> Option<f64> {
    if !target.is_finite() {
        return None;
    }
    let (a, b) = linear_form(&compiled.formula.body, var, env)?;
    if !a.is_finite() || !b.is_finite() || a == 0.0 {
        return None;
    }
    let candidate = (target - b) / a;
    if !candidate.is_finite() {
        return None;
    }
    let args: Option<Vec<Value>> = compiled
        .formula
        .params
        .iter()
        .map(|param| {
            if param.name == var {
                Some(Value::Scalar(candidate))
            } else {
                env.get(&param.name).copied().map(Value::Scalar)
            }
        })
        .collect();
    let args = args?;
    match eval_compiled(compiled, &args, library) {
        Ok(Value::Scalar(value)) => {
            let tolerance = 1e-12 * target.abs().max(1.0);
            ((value - target).abs() <= tolerance).then_some(candidate)
        }
        _ => None,
    }
}
