//! 精确有理求值：标量片段在 `BigRational` 上的解释器。
//!
//! 数值域是精确有理数，不是 f64：字面量按源文本原样进值（`0.1` 就是 1/10，
//! 不是 f64 舍入后的二进制分数），四则、比较、min/max/clamp 精确闭合。
//! 超越运算只在结果精确可表时有值（`exp(0)=1`、`log(1)=0`、完全平方数的平方根、
//! 整数指数的幂），否则报告不可精确表达并点名运算——精确路径不近似、不取样。
//! 这套部分函数语义与形式化包的 `SExpr.deval` 一一对应：凡这里算出值的地方，
//! 同一表达式镜像成的 `SExpr` 项在内核可判定的 `deval` 下得到同一个有理数。

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};

use crate::ast::{BinOp, Expr};
use crate::{FormulaError, Library};

/// 公式调用展开的深度上限（库的编译期已拒绝循环，这里是独立保险）。
const MAX_DEPTH: usize = 64;

fn err(kind: &'static str, message: impl Into<String>) -> FormulaError {
    FormulaError::new(kind, usize::MAX, message)
}

fn unsupported(message: impl Into<String>) -> FormulaError {
    err("exact_unsupported", message)
}

fn inexact(name: &str, detail: impl Into<String>) -> FormulaError {
    err("exact_inexact", format!("`{name}` 的结果不是有理数可精确表达的：{}", detail.into()))
}

/// 精确有理数值在命令行 / 报表上的写法：整数不带分母，其余 `分子/分母`。
pub fn wire(value: &BigRational) -> String {
    if value.denom() == &BigInt::from(1) {
        value.numer().to_string()
    } else {
        format!("{}/{}", value.numer(), value.denom())
    }
}

/// 十进制 / 分数文本到精确有理数：`3`、`-2.5`、`.25`、`1e-3`、`3/4`。
///
/// 十进制写法按字面进值（`.1` = 1/10），科学计数法的指数只缩放 10 的幂；
/// `n/d` 的分母必须是非零整数字面量。非法文本返回 syntax 错误，不静默回退 f64。
pub fn parse_number(text: &str) -> Result<BigRational, FormulaError> {
    let fail = || err("syntax", format!("`{text}` 不是合法的有理数写法"));
    if let Some(slash) = text.find('/') {
        let (num, den) = (text[..slash].trim(), text[slash + 1..].trim());
        if den.is_empty() || num.is_empty() || num.contains('/') || den.contains('/') {
            return Err(fail());
        }
        let numerator = parse_number(num)?;
        let denominator = den
            .parse::<BigInt>()
            .map_err(|_| fail())?;
        if denominator.is_zero() {
            return Err(err("value", format!("`{text}` 的分母为 0")));
        }
        return Ok(numerator / BigRational::from_integer(denominator));
    }
    let (mantissa, exponent) = match text.find(['e', 'E']) {
        Some(at) => {
            let exp: i64 = text[at + 1..].parse().map_err(|_| fail())?;
            (&text[..at], exp)
        }
        None => (text, 0i64),
    };
    let mut digits = String::new();
    let mut frac_len = 0i64;
    let mut seen_dot = false;
    let mut seen_digit = false;
    let mut seen_sign = false;
    for ch in mantissa.chars() {
        match ch {
            '-' if !seen_sign && !seen_dot && !seen_digit => {
                seen_sign = true;
                digits.push('-');
            }
            '+' if !seen_sign && !seen_dot && !seen_digit => seen_sign = true,
            '.' if !seen_dot => seen_dot = true,
            '0'..='9' => {
                digits.push(ch);
                seen_digit = true;
                if seen_dot {
                    frac_len += 1;
                }
            }
            _ => return Err(fail()),
        }
    }
    if !seen_digit {
        return Err(fail());
    }
    let numerator = digits.parse::<BigInt>().map_err(|_| fail())?;
    let pow10 = exponent
        .checked_sub(frac_len)
        .ok_or_else(|| err("exact_unsupported", "数值文本的缩放指数超出可执行范围"))?;
    if pow10.unsigned_abs() > 1_000_000 {
        return Err(err(
            "exact_unsupported",
            "数值文本的缩放指数超出可执行范围（10 的幂超过百万位）",
        ));
    }
    if pow10 >= 0 {
        Ok(BigRational::from_integer(
            numerator * BigInt::from(10u32).pow(pow10 as u32),
        ))
    } else {
        Ok(BigRational::new(
            numerator,
            BigInt::from(10u32).pow((-pow10) as u32),
        ))
    }
}

/// 完全平方判定 + 平方根：分子分母都必须是完全平方（非负输入，调用方保证）。
fn sqrt_exact(value: &BigRational) -> Option<BigRational> {
    if value.is_negative() {
        return None;
    }
    let num_root = value.numer().sqrt();
    if &num_root * &num_root != *value.numer() {
        return None;
    }
    let den_root = value.denom().sqrt();
    if &den_root * &den_root != *value.denom() {
        return None;
    }
    Some(BigRational::new(num_root, den_root))
}

/// 整数指数的幂；非整数指数返回 None（包络路径接管，不在精确路径近似）。
fn pow_exact(base: &BigRational, exponent: &BigRational) -> Result<Option<BigRational>, FormulaError> {
    if exponent.denom() != &BigInt::from(1) {
        return Ok(None);
    }
    let n: i64 = match exponent.numer().to_i64() {
        Some(n) => n,
        None => {
            return Err(inexact(
                "pow",
                "整数指数超出可执行范围（|n| ≤ 2^63）",
            ))
        }
    };
    let magnitude: u32 = n
        .unsigned_abs()
        .try_into()
        .map_err(|_| inexact("pow", "整数指数超出可执行范围"))?;
    if n == 0 {
        return Ok(Some(BigRational::from_integer(BigInt::from(1))));
    }
    let positive = BigRational::new(
        base.numer().pow(magnitude),
        base.denom().pow(magnitude),
    );
    if n > 0 {
        Ok(Some(positive))
    } else {
        if base.is_zero() {
            return Err(err("value", "`pow` 的零底数不能取负指数（相当于除以 0）"));
        }
        Ok(Some(BigRational::from_integer(BigInt::from(1)) / positive))
    }
}

/// 公式环境：变量名到精确有理数。标量片段没有数组载荷，张量值在入口就被拒绝。
pub type ExactEnv = BTreeMap<String, BigRational>;

/// 对表达式做精确有理求值。这是部分函数：不可精确表达、域外、数组运算
/// 都以具名错误返回，不把任何读数近似出来。
pub fn eval_exact(
    expr: &Expr,
    env: &ExactEnv,
    lib: &Library,
) -> Result<BigRational, FormulaError> {
    eval_depth(expr, env, lib, 0)
}

fn eval_depth(
    expr: &Expr,
    env: &ExactEnv,
    lib: &Library,
    depth: usize,
) -> Result<BigRational, FormulaError> {
    if depth > MAX_DEPTH {
        return Err(unsupported("公式调用展开过深（超过 64 层）"));
    }
    match expr {
        Expr::Number(_, raw) => parse_number(raw),
        Expr::Var(name) => env
            .get(name)
            .cloned()
            .ok_or_else(|| err("unknown_name", format!("引用了未绑定的名字 `{name}`"))),
        Expr::Neg(inner) => Ok(-eval_depth(inner, env, lib, depth)?),
        Expr::Let(name, value, body) => {
            let bound = eval_depth(value, env, lib, depth)?;
            let mut inner = env.clone();
            inner.insert(name.clone(), bound);
            eval_depth(body, &inner, lib, depth)
        }
        Expr::Index(..) => Err(unsupported(
            "索引 / 切片是数组运算，不在标量精确片段内",
        )),
        Expr::Binary(op, left, right) => {
            let a = eval_depth(left, env, lib, depth)?;
            let b = eval_depth(right, env, lib, depth)?;
            let one = BigRational::from_integer(BigInt::from(1));
            let zero = BigRational::from_integer(BigInt::from(0));
            let flag = |test: bool| if test { one.clone() } else { zero.clone() };
            match op {
                BinOp::Add => Ok(a + b),
                BinOp::Sub => Ok(a - b),
                BinOp::Mul => Ok(a * b),
                BinOp::Div => {
                    if b.is_zero() {
                        Err(err("value", "分母为 0；比值没有定义"))
                    } else {
                        Ok(a / b)
                    }
                }
                BinOp::Lt => Ok(flag(a < b)),
                BinOp::Le => Ok(flag(a <= b)),
                BinOp::Gt => Ok(flag(a > b)),
                BinOp::Ge => Ok(flag(a >= b)),
                BinOp::Eq => Ok(flag(a == b)),
                BinOp::Ne => Ok(flag(a != b)),
                BinOp::ElementMul => Err(unsupported(
                    "逐元素乘 `.*` 是数组运算；标量乘请写 `*`",
                )),
            }
        }
        Expr::Call(name, args) => call_exact(name, args, env, lib, depth),
    }
}

fn call_exact(
    name: &str,
    args: &[Expr],
    env: &ExactEnv,
    lib: &Library,
    depth: usize,
) -> Result<BigRational, FormulaError> {
    let arity = |want: usize| {
        if args.len() != want {
            Err(err(
                "arity",
                format!("`{name}` 需要 {want} 个参数，收到 {}", args.len()),
            ))
        } else {
            Ok(())
        }
    };
    let value = |index: usize| eval_depth(&args[index], env, lib, depth);
    match name {
        "sqrt" => {
            arity(1)?;
            let x = value(0)?;
            if x.is_negative() {
                return Err(err("value", "`sqrt` 的输入为负；平方根在实数内没有定义"));
            }
            sqrt_exact(&x)
                .ok_or_else(|| inexact("sqrt", format!("{} 的分子分母不都是完全平方", wire(&x))))
        }
        "abs" => {
            arity(1)?;
            Ok(value(0)?.abs())
        }
        "min" | "max" => {
            arity(2)?;
            let a = value(0)?;
            let b = value(1)?;
            Ok(if name == "min" { a.min(b) } else { a.max(b) })
        }
        "clamp" => {
            arity(3)?;
            let x = value(0)?;
            let lo = value(1)?;
            let hi = value(2)?;
            if lo > hi {
                return Err(err(
                    "value",
                    format!("clamp 的下界 {} 大于上界 {}", wire(&lo), wire(&hi)),
                ));
            }
            Ok(x.max(lo).min(hi))
        }
        "log" => {
            if args.len() != 1 && args.len() != 2 {
                return Err(err(
                    "arity",
                    format!("`log` 需要 1 或 2 个参数，收到 {}", args.len()),
                ));
            }
            let x = value(0)?;
            let one = BigRational::from_integer(BigInt::from(1));
            if x == one {
                Ok(BigRational::from_integer(BigInt::from(0)))
            } else {
                Err(inexact("log", format!("log({}) 不是有理数", wire(&x))))
            }
        }
        "log1p" => {
            arity(1)?;
            let x = value(0)?;
            if x.is_zero() {
                Ok(BigRational::from_integer(BigInt::from(0)))
            } else {
                Err(inexact("log1p", format!("log(1 + {}) 不是有理数", wire(&x))))
            }
        }
        "exp" => {
            arity(1)?;
            let x = value(0)?;
            if x.is_zero() {
                Ok(BigRational::from_integer(BigInt::from(1)))
            } else {
                Err(inexact("exp", format!("exp({}) 不是有理数", wire(&x))))
            }
        }
        "sin" => {
            arity(1)?;
            let x = value(0)?;
            if x.is_zero() {
                Ok(BigRational::from_integer(BigInt::from(0)))
            } else {
                Err(inexact("sin", format!("sin({}) 不是有理数", wire(&x))))
            }
        }
        "cos" => {
            arity(1)?;
            let x = value(0)?;
            if x.is_zero() {
                Ok(BigRational::from_integer(BigInt::from(1)))
            } else {
                Err(inexact("cos", format!("cos({}) 不是有理数", wire(&x))))
            }
        }
        "pow" => {
            arity(2)?;
            let base = value(0)?;
            let exponent = value(1)?;
            match pow_exact(&base, &exponent)? {
                Some(value) => Ok(value),
                None => Err(inexact(
                    "pow",
                    format!("指数 {} 不是整数；非整数次幂一般不是有理数", wire(&exponent)),
                )),
            }
        }
        other if crate::eval::ARRAY_KERNELS.contains(&other) => Err(unsupported(format!(
            "`{other}` 是数组 / 核原语，不在标量精确片段内"
        ))),
        other if crate::eval::BUILTINS.contains(&other) => Err(unsupported(format!(
            "`{other}` 没有标量精确规则"
        ))),
        other => {
            let compiled = lib.get(other).ok_or_else(|| {
                err("unknown_name", format!("调用了未定义的公式或原语 `{other}`"))
            })?;
            let params = &compiled.formula.params;
            if params.len() != args.len() {
                return Err(err(
                    "arity",
                    format!(
                        "公式 `{other}` 需要 {} 个参数，收到 {}",
                        params.len(),
                        args.len()
                    ),
                ));
            }
            let mut inner = ExactEnv::new();
            for (param, arg) in params.iter().zip(args.iter()) {
                if param.ty.rank != crate::Rank::Scalar {
                    return Err(unsupported(format!(
                        "公式 `{other}` 的参数 `{}` 声明为{}，数组载荷不在标量精确片段内",
                        param.name,
                        param.ty.rank.label()
                    )));
                }
                let value = eval_depth(arg, env, lib, depth)?;
                inner.insert(param.name.clone(), value);
            }
            eval_depth(&compiled.formula.body, &inner, lib, depth + 1)
        }
    }
}

#[cfg(test)]
mod tests;
