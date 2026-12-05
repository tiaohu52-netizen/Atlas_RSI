//! 证书生成：把标量公式镜像成语义核心（Lean `SExpr`）并产出证书数据。
//!
//! 管线：`.atlas` AST → 内联库公式调用 → β 归约 let → 脱糖（`>`/`>=`/`!=` 与
//! 标量 `.*`）→ `STerm`（与 Lean `SExpr` 构造子一一对应）→ Lean 文本。
//! 翻译失败的公式如实记下缺口（数组原语、变量指数的 pow、索引切片），
//! 不降级、不近似。数值内容（多点精确值）由 `exact` 模块在同一 AST 上算出，
//! 内核在证书编译时独立复核——两边不一致就是编译失败，没有第三种结局。

pub mod tensor;

use std::collections::BTreeSet;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Signed;

use crate::ast::{BinOp, Expr};
use crate::exact::{eval_exact, parse_number, ExactEnv};
use crate::{Compiled, Library};

/// 与 Lean `SExpr` 构造子一一对应的内部项表示。
#[derive(Debug, Clone, PartialEq)]
pub enum STerm {
    /// 字面量（精确有理）。
    Lit(BigRational),
    /// 变量。
    Var(String),
    /// 取负。
    Neg(Box<STerm>),
    /// 加。
    Add(Box<STerm>, Box<STerm>),
    /// 减。
    Sub(Box<STerm>, Box<STerm>),
    /// 乘。
    Mul(Box<STerm>, Box<STerm>),
    /// 除。
    Dviv(Box<STerm>, Box<STerm>),
    /// `<`
    Lt(Box<STerm>, Box<STerm>),
    /// `<=`
    Le(Box<STerm>, Box<STerm>),
    /// `==`
    Eq(Box<STerm>, Box<STerm>),
    /// 平方根。
    SqrtE(Box<STerm>),
    /// 绝对值。
    AbsE(Box<STerm>),
    /// 二元最小。
    MinE(Box<STerm>, Box<STerm>),
    /// 二元最大。
    MaxE(Box<STerm>, Box<STerm>),
    /// 三参夹取。
    ClampE(Box<STerm>, Box<STerm>, Box<STerm>),
    /// 自然对数。
    LogE(Box<STerm>),
    /// log(1+x)。
    Log1pE(Box<STerm>),
    /// 指数。
    ExpE(Box<STerm>),
    /// 正弦。
    SinE(Box<STerm>),
    /// 余弦。
    CosE(Box<STerm>),
    /// 常数指数幂。
    Powr(Box<STerm>, BigRational),
    /// let 绑定（翻译完成后应已全部 β 归约；保留构造子以便核对）。
    Letv(String, Box<STerm>, Box<STerm>),
}

impl STerm {
    /// 自由变量集合。
    pub fn free_vars(&self) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        self.collect_free(&mut BTreeSet::new(), &mut out);
        out
    }

    fn collect_free(&self, bound: &mut BTreeSet<String>, out: &mut BTreeSet<String>) {
        match self {
            STerm::Lit(_) => {}
            STerm::Var(name) => {
                if !bound.contains(name) {
                    out.insert(name.clone());
                }
            }
            STerm::Neg(a) | STerm::SqrtE(a) | STerm::AbsE(a) | STerm::LogE(a)
            | STerm::Log1pE(a) | STerm::ExpE(a) | STerm::SinE(a) | STerm::CosE(a) => {
                a.collect_free(bound, out)
            }
            STerm::Powr(a, _) => a.collect_free(bound, out),
            STerm::Add(a, b) | STerm::Sub(a, b) | STerm::Mul(a, b) | STerm::Dviv(a, b)
            | STerm::Lt(a, b) | STerm::Le(a, b) | STerm::Eq(a, b)
            | STerm::MinE(a, b) | STerm::MaxE(a, b) => {
                a.collect_free(bound, out);
                b.collect_free(bound, out);
            }
            STerm::ClampE(a, b, c) => {
                a.collect_free(bound, out);
                b.collect_free(bound, out);
                c.collect_free(bound, out);
            }
            STerm::Letv(x, val, body) => {
                val.collect_free(bound, out);
                bound.insert(x.clone());
                body.collect_free(bound, out);
                bound.remove(x);
            }
        }
    }

    /// 捕获避免替换：`body[x := repl]`，let 绑定遮蔽时 alpha 重命名。
    pub fn subst(&self, x: &str, repl: &STerm, fresh: &mut usize) -> STerm {
        match self {
            STerm::Lit(q) => STerm::Lit(q.clone()),
            STerm::Var(name) => {
                if name == x {
                    repl.clone()
                } else {
                    STerm::Var(name.clone())
                }
            }
            STerm::Neg(a) => STerm::Neg(Box::new(a.subst(x, repl, fresh))),
            STerm::Add(a, b) => STerm::Add(
                Box::new(a.subst(x, repl, fresh)),
                Box::new(b.subst(x, repl, fresh)),
            ),
            STerm::Sub(a, b) => STerm::Sub(
                Box::new(a.subst(x, repl, fresh)),
                Box::new(b.subst(x, repl, fresh)),
            ),
            STerm::Mul(a, b) => STerm::Mul(
                Box::new(a.subst(x, repl, fresh)),
                Box::new(b.subst(x, repl, fresh)),
            ),
            STerm::Dviv(a, b) => STerm::Dviv(
                Box::new(a.subst(x, repl, fresh)),
                Box::new(b.subst(x, repl, fresh)),
            ),
            STerm::Lt(a, b) => STerm::Lt(
                Box::new(a.subst(x, repl, fresh)),
                Box::new(b.subst(x, repl, fresh)),
            ),
            STerm::Le(a, b) => STerm::Le(
                Box::new(a.subst(x, repl, fresh)),
                Box::new(b.subst(x, repl, fresh)),
            ),
            STerm::Eq(a, b) => STerm::Eq(
                Box::new(a.subst(x, repl, fresh)),
                Box::new(b.subst(x, repl, fresh)),
            ),
            STerm::SqrtE(a) => STerm::SqrtE(Box::new(a.subst(x, repl, fresh))),
            STerm::AbsE(a) => STerm::AbsE(Box::new(a.subst(x, repl, fresh))),
            STerm::MinE(a, b) => STerm::MinE(
                Box::new(a.subst(x, repl, fresh)),
                Box::new(b.subst(x, repl, fresh)),
            ),
            STerm::MaxE(a, b) => STerm::MaxE(
                Box::new(a.subst(x, repl, fresh)),
                Box::new(b.subst(x, repl, fresh)),
            ),
            STerm::ClampE(a, b, c) => STerm::ClampE(
                Box::new(a.subst(x, repl, fresh)),
                Box::new(b.subst(x, repl, fresh)),
                Box::new(c.subst(x, repl, fresh)),
            ),
            STerm::LogE(a) => STerm::LogE(Box::new(a.subst(x, repl, fresh))),
            STerm::Log1pE(a) => STerm::Log1pE(Box::new(a.subst(x, repl, fresh))),
            STerm::ExpE(a) => STerm::ExpE(Box::new(a.subst(x, repl, fresh))),
            STerm::SinE(a) => STerm::SinE(Box::new(a.subst(x, repl, fresh))),
            STerm::CosE(a) => STerm::CosE(Box::new(a.subst(x, repl, fresh))),
            STerm::Powr(a, e) => STerm::Powr(Box::new(a.subst(x, repl, fresh)), e.clone()),
            STerm::Letv(name, val, body) => {
                let val_new = val.subst(x, repl, fresh);
                if name == x {
                    // 遮蔽：体内不再替换。
                    STerm::Letv(name.clone(), Box::new(val_new), body.clone())
                } else if repl.free_vars().contains(name) {
                    // 捕获风险：alpha 重命名绑定变量后再替换。
                    *fresh += 1;
                    let renamed = format!("{name}__b{fresh}");
                    let body_renamed = body.subst(name, &STerm::Var(renamed.clone()), fresh);
                    STerm::Letv(
                        renamed,
                        Box::new(val_new),
                        Box::new(body_renamed.subst(x, repl, fresh)),
                    )
                } else {
                    STerm::Letv(name.clone(), Box::new(val_new), Box::new(body.subst(x, repl, fresh)))
                }
            }
        }
    }

    /// β 归约全部 let（`let x = v in b` → `b[x := v]`）。
    pub fn beta_reduce(&self) -> STerm {
        let mut fresh = 0usize;
        self.beta(&mut fresh)
    }

    fn beta(&self, fresh: &mut usize) -> STerm {
        match self {
            STerm::Letv(x, val, body) => {
                let v = val.beta(fresh);
                let b = body.beta(fresh);
                b.subst(x, &v, fresh)
            }
            STerm::Lit(q) => STerm::Lit(q.clone()),
            STerm::Var(name) => STerm::Var(name.clone()),
            STerm::Neg(a) => STerm::Neg(Box::new(a.beta(fresh))),
            STerm::Add(a, b) => STerm::Add(Box::new(a.beta(fresh)), Box::new(b.beta(fresh))),
            STerm::Sub(a, b) => STerm::Sub(Box::new(a.beta(fresh)), Box::new(b.beta(fresh))),
            STerm::Mul(a, b) => STerm::Mul(Box::new(a.beta(fresh)), Box::new(b.beta(fresh))),
            STerm::Dviv(a, b) => STerm::Dviv(Box::new(a.beta(fresh)), Box::new(b.beta(fresh))),
            STerm::Lt(a, b) => STerm::Lt(Box::new(a.beta(fresh)), Box::new(b.beta(fresh))),
            STerm::Le(a, b) => STerm::Le(Box::new(a.beta(fresh)), Box::new(b.beta(fresh))),
            STerm::Eq(a, b) => STerm::Eq(Box::new(a.beta(fresh)), Box::new(b.beta(fresh))),
            STerm::SqrtE(a) => STerm::SqrtE(Box::new(a.beta(fresh))),
            STerm::AbsE(a) => STerm::AbsE(Box::new(a.beta(fresh))),
            STerm::MinE(a, b) => STerm::MinE(Box::new(a.beta(fresh)), Box::new(b.beta(fresh))),
            STerm::MaxE(a, b) => STerm::MaxE(Box::new(a.beta(fresh)), Box::new(b.beta(fresh))),
            STerm::ClampE(a, b, c) => STerm::ClampE(
                Box::new(a.beta(fresh)),
                Box::new(b.beta(fresh)),
                Box::new(c.beta(fresh)),
            ),
            STerm::LogE(a) => STerm::LogE(Box::new(a.beta(fresh))),
            STerm::Log1pE(a) => STerm::Log1pE(Box::new(a.beta(fresh))),
            STerm::ExpE(a) => STerm::ExpE(Box::new(a.beta(fresh))),
            STerm::SinE(a) => STerm::SinE(Box::new(a.beta(fresh))),
            STerm::CosE(a) => STerm::CosE(Box::new(a.beta(fresh))),
            STerm::Powr(a, e) => STerm::Powr(Box::new(a.beta(fresh)), e.clone()),
        }
    }

    /// 是否含有导数规则不覆盖的构造（比较 / abs / min / max / clamp / let）。
    pub fn has_nonsmooth(&self) -> bool {
        match self {
            STerm::Lit(_) | STerm::Var(_) => false,
            STerm::Lt(..) | STerm::Le(..) | STerm::Eq(..) | STerm::AbsE(_) | STerm::MinE(..)
            | STerm::MaxE(..) | STerm::ClampE(..) | STerm::Letv(..) => true,
            STerm::Neg(a) | STerm::SqrtE(a) | STerm::LogE(a) | STerm::Log1pE(a)
            | STerm::ExpE(a) | STerm::SinE(a) | STerm::CosE(a) => a.has_nonsmooth(),
            STerm::Powr(a, _) => a.has_nonsmooth(),
            STerm::Add(a, b) | STerm::Sub(a, b) | STerm::Mul(a, b) | STerm::Dviv(a, b) => {
                a.has_nonsmooth() || b.has_nonsmooth()
            }
        }
    }

    /// 是否含有带侧条件的构造（除法 / 开方 / 对数 / 幂）——domDiff 非平凡。
    pub fn has_side_conditions(&self) -> bool {
        match self {
            STerm::Lit(_) | STerm::Var(_) => false,
            STerm::Dviv(..) | STerm::SqrtE(_) | STerm::LogE(_) | STerm::Log1pE(_)
            | STerm::Powr(..) => true,
            STerm::Neg(a) | STerm::ExpE(a) | STerm::SinE(a) | STerm::CosE(a) => {
                a.has_side_conditions()
            }
            STerm::AbsE(a) => a.has_side_conditions(),
            STerm::Add(a, b) | STerm::Sub(a, b) | STerm::Mul(a, b) | STerm::Lt(a, b)
            | STerm::Le(a, b) | STerm::Eq(a, b) | STerm::MinE(a, b) | STerm::MaxE(a, b) => {
                a.has_side_conditions() || b.has_side_conditions()
            }
            STerm::ClampE(a, b, c) => {
                a.has_side_conditions() || b.has_side_conditions() || c.has_side_conditions()
            }
            STerm::Letv(_, v, b) => v.has_side_conditions() || b.has_side_conditions(),
        }
    }
}

/// 有理数到 Lean `Q` 项文本。
pub fn q_text(value: &BigRational) -> String {
    let num = value.numer();
    let signed = if num.sign() == num_bigint::Sign::Minus {
        format!("({num})")
    } else {
        num.to_string()
    };
    let den = value.denom();
    if den == &BigInt::from(1) {
        format!("(Q.ofInt {signed})")
    } else {
        format!("(Q.make {signed} {den})")
    }
}

/// `STerm` 到 Lean `SExpr` 项文本。
pub fn sterm_text(term: &STerm) -> String {
    match term {
        STerm::Lit(q) => format!("(.lit {})", q_text(q)),
        STerm::Var(name) => format!("(.var \"{name}\")"),
        STerm::Neg(a) => format!("(.neg {})", sterm_text(a)),
        STerm::Add(a, b) => format!("(.add {} {})", sterm_text(a), sterm_text(b)),
        STerm::Sub(a, b) => format!("(.sub {} {})", sterm_text(a), sterm_text(b)),
        STerm::Mul(a, b) => format!("(.mul {} {})", sterm_text(a), sterm_text(b)),
        STerm::Dviv(a, b) => format!("(.dviv {} {})", sterm_text(a), sterm_text(b)),
        STerm::Lt(a, b) => format!("(.lt {} {})", sterm_text(a), sterm_text(b)),
        STerm::Le(a, b) => format!("(.le {} {})", sterm_text(a), sterm_text(b)),
        STerm::Eq(a, b) => format!("(.eq {} {})", sterm_text(a), sterm_text(b)),
        STerm::SqrtE(a) => format!("(.sqrtE {})", sterm_text(a)),
        STerm::AbsE(a) => format!("(.absE {})", sterm_text(a)),
        STerm::MinE(a, b) => format!("(.minE {} {})", sterm_text(a), sterm_text(b)),
        STerm::MaxE(a, b) => format!("(.maxE {} {})", sterm_text(a), sterm_text(b)),
        STerm::ClampE(a, b, c) => {
            format!("(.clampE {} {} {})", sterm_text(a), sterm_text(b), sterm_text(c))
        }
        STerm::LogE(a) => format!("(.logE {})", sterm_text(a)),
        STerm::Log1pE(a) => format!("(.log1pE {})", sterm_text(a)),
        STerm::ExpE(a) => format!("(.expE {})", sterm_text(a)),
        STerm::SinE(a) => format!("(.sinE {})", sterm_text(a)),
        STerm::CosE(a) => format!("(.cosE {})", sterm_text(a)),
        STerm::Powr(a, e) => format!("(.powr {} {})", sterm_text(a), q_text(e)),
        STerm::Letv(x, val, body) => {
            format!("(.letv \"{x}\" {} {})", sterm_text(val), sterm_text(body))
        }
    }
}

/// 翻译失败的原因（如实记缺口，不降级）。
#[derive(Debug)]
pub struct Untranslatable(pub String);

pub(crate) fn unsupported<T>(message: impl Into<String>) -> Result<T, Untranslatable> {
    Err(Untranslatable(message.into()))
}

/// 把 `.atlas` 表达式翻译成 `STerm`：库公式调用内联为 let 链后 β 归约，
/// `>` / `>=` / `!=` 脱糖，标量 `.*` 按乘法处理。
pub fn translate(expr: &Expr, lib: &Library, depth: usize) -> Result<STerm, Untranslatable> {
    if depth > 32 {
        return unsupported("公式调用展开超过 32 层");
    }
    match expr {
        Expr::Number(_, raw) => parse_number(raw)
            .map(STerm::Lit)
            .map_err(|error| Untranslatable(format!("字面量 `{raw}` 无法精确解析：{error}"))),
        Expr::Var(name) => Ok(STerm::Var(name.clone())),
        Expr::Neg(inner) => Ok(STerm::Neg(Box::new(translate(inner, lib, depth)?))),
        Expr::Index(..) => unsupported("索引 / 切片是数组运算，不在标量证书片段内"),
        Expr::Let(name, value, body) => {
            let v = translate(value, lib, depth)?;
            let b = translate(body, lib, depth)?;
            Ok(STerm::Letv(name.clone(), Box::new(v), Box::new(b)))
        }
        Expr::Binary(op, left, right) => {
            if matches!(op, BinOp::ElementMul) {
                return unsupported("逐元素乘 `.*` 是数组运算，不在标量证书片段内");
            }
            let a = translate(left, lib, depth)?;
            let b = translate(right, lib, depth)?;
            let boxed = |t: STerm| Box::new(t);
            Ok(match op {
                BinOp::Add => STerm::Add(boxed(a), boxed(b)),
                BinOp::Sub => STerm::Sub(boxed(a), boxed(b)),
                BinOp::Mul => STerm::Mul(boxed(a), boxed(b)),
                BinOp::Div => STerm::Dviv(boxed(a), boxed(b)),
                BinOp::Lt => STerm::Lt(boxed(a), boxed(b)),
                BinOp::Le => STerm::Le(boxed(a), boxed(b)),
                BinOp::Gt => STerm::Lt(boxed(b), boxed(a)),
                BinOp::Ge => STerm::Le(boxed(b), boxed(a)),
                BinOp::Eq => STerm::Eq(boxed(a), boxed(b)),
                BinOp::Ne => STerm::Sub(
                    boxed(STerm::Lit(BigRational::from_integer(BigInt::from(1)))),
                    boxed(STerm::Eq(boxed(a), boxed(b))),
                ),
                BinOp::ElementMul => unreachable!(),
            })
        }
        Expr::Call(name, args) => call_term(name, args, lib, depth),
    }
}

fn call_term(
    name: &str,
    args: &[Expr],
    lib: &Library,
    depth: usize,
) -> Result<STerm, Untranslatable> {

    let unary = |make: fn(Box<STerm>) -> STerm| -> Result<STerm, Untranslatable> {
        if args.len() != 1 {
            return unsupported(format!("`{name}` 需要 1 个参数，收到 {}", args.len()));
        }
        Ok(make(Box::new(translate(&args[0], lib, depth)?)))
    };
    let binary = |make: fn(Box<STerm>, Box<STerm>) -> STerm| -> Result<STerm, Untranslatable> {
        if args.len() != 2 {
            return unsupported(format!("`{name}` 需要 2 个参数，收到 {}", args.len()));
        }
        let a = translate(&args[0], lib, depth)?;
        let b = translate(&args[1], lib, depth)?;
        Ok(make(Box::new(a), Box::new(b)))
    };
    match name {
        "sqrt" => unary(STerm::SqrtE),
        "abs" => unary(STerm::AbsE),
        "log" => {
            if args.len() != 1 {
                return unsupported("`log` 的双参数底数形式不在标量证书片段内");
            }
            unary(STerm::LogE)
        }
        "log1p" => unary(STerm::Log1pE),
        "exp" => unary(STerm::ExpE),
        "sin" => unary(STerm::SinE),
        "cos" => unary(STerm::CosE),
        "min" => binary(STerm::MinE),
        "max" => binary(STerm::MaxE),
        "clamp" => {
            if args.len() != 3 {
                return unsupported(format!("`clamp` 需要 3 个参数，收到 {}", args.len()));
            }
            let a = translate(&args[0], lib, depth)?;
            let b = translate(&args[1], lib, depth)?;
            let c = translate(&args[2], lib, depth)?;
            Ok(STerm::ClampE(Box::new(a), Box::new(b), Box::new(c)))
        }
        "pow" => {
            if args.len() != 2 {
                return unsupported(format!("`pow` 需要 2 个参数，收到 {}", args.len()));
            }
            let base = translate(&args[0], lib, depth)?;
            let exponent = crate::check::literal_exact(&args[1]).ok_or_else(|| {
                Untranslatable("`pow` 的指数不是纯数字字面量，无法镜像为常数指数幂".to_string())
            })?;
            Ok(STerm::Powr(Box::new(base), exponent))
        }
        other if crate::eval::BUILTINS.contains(&other) => {
            unsupported(format!("`{other}` 是数组 / 核原语，不在标量证书片段内"))
        }
        other => {
            let compiled = lib.get(other).ok_or_else(|| {
                Untranslatable(format!("调用了未定义的公式或原语 `{other}`"))
            })?;
            for param in &compiled.formula.params {
                if param.ty.rank != crate::Rank::Scalar {
                    return unsupported(format!(
                        "公式 `{other}` 的参数 `{}` 不是标量",
                        param.name
                    ));
                }
            }
            if compiled.formula.params.len() != args.len() {
                return unsupported(format!(
                    "公式 `{other}` 元数不符：需要 {}，收到 {}",
                    compiled.formula.params.len(),
                    args.len()
                ));
            }
            let mut term = translate(&compiled.formula.body, lib, depth + 1)?;
            for (param, arg) in compiled.formula.params.iter().zip(args.iter()).rev() {
                let value = translate(arg, lib, depth)?;
                term = STerm::Letv(param.name.clone(), Box::new(value), Box::new(term));
            }
            Ok(term)
        }
    }
}

/// 完成翻译管线：内联 + β 归约；返回的项不再含 let。
pub fn translate_closed(expr: &Expr, lib: &Library) -> Result<STerm, Untranslatable> {
    Ok(translate(expr, lib, 0)?.beta_reduce())
}

/// `Base` 到 `UnitExpr`：`Named` 具名单位、`Var` 类型变量、`Expr` 复合式。
pub(crate) fn base_unit_expr(base: &crate::ast::Base) -> Option<crate::ast::UnitExpr> {
    match base {
        crate::ast::Base::Named(unit) => Some(crate::ast::UnitExpr::of(unit)),
        crate::ast::Base::Var(name) => Some(crate::ast::UnitExpr::var(name)),
        crate::ast::Base::Expr(expr) => {
            if expr.is_unknown() {
                None
            } else {
                Some(expr.clone())
            }
        }
    }
}

/// Rust `UnitExpr` 到 Lean `UExpr` 规范形文本（按键序、零指数剔除）。
///
/// 键序一致：Rust 的内部键 `!unit` / `?var` 在字典序下单位先于变量，
/// 与 Lean `UKey.cmp`（unit 构造子先于 var）同序。
pub fn unit_expr_text(unit: &crate::ast::UnitExpr) -> String {
    let mut factors = Vec::new();
    for (key, exponent) in unit.factors() {
        if exponent == &BigRational::from_integer(BigInt::from(0)) {
            continue;
        }
        let lean_key = if let Some(name) = key.strip_prefix('!') {
            format!("(UKey.unit \"{name}\")")
        } else if let Some(name) = key.strip_prefix('?') {
            format!("(UKey.var \"{name}\")")
        } else {
            format!("(UKey.unit \"{key}\")")
        };
        factors.push(format!("⟨{lean_key}, {}⟩", q_text(exponent)));
    }
    format!("[{}]", factors.join(", "))
}

/// 一个采样点：参数赋值与精确求值结果。
pub struct SamplePoint {
    /// 参数名到精确有理赋值。
    pub assignments: Vec<(String, BigRational)>,
    /// 精确求得的值。
    pub value: BigRational,
}

/// 采样点候选：对角点与轮换点，全部为正有理数（避开零与负数的域外区）。
fn candidate_points(count: usize) -> Vec<Vec<BigRational>> {
    let rat = |n: i64, d: i64| BigRational::new(BigInt::from(n), BigInt::from(d));
    let diagonal: Vec<BigRational> = (0..count).map(|_| rat(1, 1)).collect();
    let cycle_a = [rat(1, 2), rat(3, 2), rat(2, 1), rat(3, 4)];
    let cycle_b = [rat(1, 4), rat(5, 4), rat(3, 1), rat(1, 2)];
    let rotate = |cycle: &[BigRational], shift: usize| -> Vec<BigRational> {
        (0..count)
            .map(|index| cycle[(index + shift) % cycle.len()].clone())
            .collect()
    };
    vec![diagonal, rotate(&cycle_a, 0), rotate(&cycle_b, 1)]
}

/// 多点精确求值：对每个候选点跑 `exact`（与 deval 同一部分函数语义），
/// 成功的点进证书；全部失败就如实没有 deval 段（超越公式是常态）。
pub fn sample_points(
    compiled: &Compiled,
    lib: &Library,
) -> Vec<SamplePoint> {
    let params = &compiled.formula.params;
    let mut out = Vec::new();
    for candidate in candidate_points(params.len()) {
        let mut env = ExactEnv::new();
        for (param, value) in params.iter().zip(candidate.iter()) {
            env.insert(param.name.clone(), value.clone());
        }
        if let Ok(value) = eval_exact(&compiled.formula.body, &env, lib) {
            out.push(SamplePoint {
                assignments: params
                    .iter()
                    .map(|param| param.name.clone())
                    .zip(candidate.iter().cloned())
                    .collect(),
                value,
            });
        }
        if out.len() >= 3 {
            break;
        }
    }
    out
}

/// 符号导数的 Rust 镜像：与 Lean `sderiv` 逐构造子同构。
/// 镜像不一致的后果是证书编译失败（native_decide 判等不过），没有静默偏差。
pub fn sderiv_mirror(term: &STerm, x: &str) -> Option<STerm> {
    let zero = || STerm::Lit(BigRational::from_integer(BigInt::from(0)));
    let one = || STerm::Lit(BigRational::from_integer(BigInt::from(1)));
    let two = || STerm::Lit(BigRational::from_integer(BigInt::from(2)));
    match term {
        STerm::Lit(_) => Some(zero()),
        STerm::Var(y) => Some(STerm::Lit(BigRational::from_integer(BigInt::from(
            if y == x { 1 } else { 0 },
        )))),
        STerm::Neg(a) => Some(STerm::Neg(Box::new(sderiv_mirror(a, x)?))),
        STerm::Add(a, b) => Some(STerm::Add(
            Box::new(sderiv_mirror(a, x)?),
            Box::new(sderiv_mirror(b, x)?),
        )),
        STerm::Sub(a, b) => Some(STerm::Sub(
            Box::new(sderiv_mirror(a, x)?),
            Box::new(sderiv_mirror(b, x)?),
        )),
        STerm::Mul(a, b) => Some(STerm::Add(
            Box::new(STerm::Mul(Box::new(sderiv_mirror(a, x)?), b.clone())),
            Box::new(STerm::Mul(a.clone(), Box::new(sderiv_mirror(b, x)?))),
        )),
        STerm::Dviv(a, b) => Some(STerm::Dviv(
            Box::new(STerm::Sub(
                Box::new(STerm::Mul(Box::new(sderiv_mirror(a, x)?), b.clone())),
                Box::new(STerm::Mul(a.clone(), Box::new(sderiv_mirror(b, x)?))),
            )),
            Box::new(STerm::Mul(b.clone(), b.clone())),
        )),
        STerm::SqrtE(a) => Some(STerm::Dviv(
            Box::new(sderiv_mirror(a, x)?),
            Box::new(STerm::Mul(Box::new(two()), Box::new(STerm::SqrtE(a.clone())))),
        )),
        STerm::LogE(a) => Some(STerm::Dviv(Box::new(sderiv_mirror(a, x)?), a.clone())),
        STerm::Log1pE(a) => Some(STerm::Dviv(
            Box::new(sderiv_mirror(a, x)?),
            Box::new(STerm::Add(Box::new(one()), a.clone())),
        )),
        STerm::ExpE(a) => Some(STerm::Mul(
            Box::new(STerm::ExpE(a.clone())),
            Box::new(sderiv_mirror(a, x)?),
        )),
        STerm::SinE(a) => Some(STerm::Mul(
            Box::new(STerm::CosE(a.clone())),
            Box::new(sderiv_mirror(a, x)?),
        )),
        STerm::CosE(a) => Some(STerm::Mul(
            Box::new(STerm::Neg(Box::new(STerm::SinE(a.clone())))),
            Box::new(sderiv_mirror(a, x)?),
        )),
        STerm::Powr(a, e) => Some(STerm::Mul(
            Box::new(sderiv_mirror(a, x)?),
            Box::new(STerm::Mul(
                Box::new(STerm::Lit(e.clone())),
                Box::new(STerm::Powr(
                    a.clone(),
                    e - BigRational::from_integer(BigInt::from(1)),
                )),
            )),
        )),
        _ => None,
    }
}

// ============ Lean infer 的 Rust 镜像 ============
//
// 对**内联后**的 STerm 跑与 Lean `SExpr.infer` 逐构造子同构的单位推理。
// 镜像不一致的后果是证书编译失败（decide 判等不过），没有静默偏差。
// 单位表达式与替换按 Lean 的非规范因子表语义：运算产生的重复与零因子保留，
// 只有规范形（键序合并、零指数剔除）参与判等。

/// 键序镜像 `UKey.cmp`：单位键（`!` 前缀）先于变量键（`?` 前缀），同类按名字。
fn ukey_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    let avar = a.starts_with('?');
    let bvar = b.starts_with('?');
    match (avar, bvar) {
        (false, true) => Ordering::Less,
        (true, false) => Ordering::Greater,
        _ => a.cmp(b),
    }
}

/// Lean `UExpr` 的镜像：因子表（键, 指数），不要求规范形。
pub(crate) type LUExpr = Vec<(String, BigRational)>;
/// Lean `Subst` 的镜像：联想表，后绑定遮蔽先绑定（镜像用 front-push 语义：
/// `Vec::insert(0, …)` 入栈，正序查找先中后绑定）。
pub(crate) type LSubst = Vec<(String, LUExpr)>;

fn lexp_zero(exp: &BigRational) -> bool {
    exp == &BigRational::from_integer(BigInt::from(0))
}

fn lexponent(key: &str, u: &LUExpr) -> BigRational {
    let mut acc = BigRational::from_integer(BigInt::from(0));
    for (k, e) in u {
        if k == key {
            acc += e;
        }
    }
    acc
}

pub(crate) fn lmul(a: &LUExpr, b: &LUExpr) -> LUExpr {
    let mut out = a.clone();
    out.extend(b.iter().cloned());
    out
}

pub(crate) fn lscale(s: &BigRational, u: &LUExpr) -> LUExpr {
    u.iter().map(|(k, e)| (k.clone(), e * s)).collect()
}

pub(crate) fn ldiv(a: &LUExpr, b: &LUExpr) -> LUExpr {
    lmul(a, &lscale(&BigRational::from_integer(BigInt::from(-1)), b))
}

fn lwithout(key: &str, u: &LUExpr) -> LUExpr {
    u.iter().filter(|(k, _)| k != key).cloned().collect()
}

pub(crate) fn lvars(u: &LUExpr) -> Vec<String> {
    u.iter()
        .filter(|(k, _)| k.starts_with('?'))
        .map(|(k, _)| k.clone())
        .collect()
}

fn lsubstitute(v: &str, repl: &LUExpr, u: &LUExpr) -> LUExpr {
    let e = lexponent(v, u);
    lmul(&lwithout(v, u), &lscale(&e, repl))
}

fn lsubst_lookup<'a>(s: &'a LSubst, v: &str) -> Option<&'a LUExpr> {
    s.iter().find(|(k, _)| k == v).map(|(_, u)| u)
}

/// 单轮代入：按**当前表达式**的变量键顺序逐个替换（镜像 foldl）。
fn lround(u: &LUExpr, s: &LSubst) -> LUExpr {
    let mut acc = u.clone();
    for v in lvars(u) {
        if let Some(repl) = lsubst_lookup(s, &v) {
            acc = lsubstitute(&v, repl, &acc);
        }
    }
    acc
}

/// 替换归一化：迭代代入到不动点，上限 32 轮（镜像 normalizeFuel）。
pub(crate) fn lsubst_normalize(u: &LUExpr, s: &LSubst) -> LUExpr {
    let mut cur = u.clone();
    for _ in 0..32 {
        let next = lround(&cur, s);
        if next == cur {
            return cur;
        }
        cur = next;
    }
    cur
}

/// 按键有序插入并合并指数；和为零时删除该因子（镜像 insertAdd）。
fn linsert_add(key: &str, e: &BigRational, u: &LUExpr) -> LUExpr {
    let mut out = Vec::new();
    let mut inserted = false;
    for (k, ke) in u {
        if k == key && !inserted {
            let sum = e + ke;
            if !lexp_zero(&sum) {
                out.push((key.to_string(), sum));
            }
            inserted = true;
        } else if !inserted && ukey_cmp(key, k) == std::cmp::Ordering::Less {
            if !lexp_zero(e) {
                out.push((key.to_string(), e.clone()));
            }
            inserted = true;
            out.push((k.clone(), ke.clone()));
        } else {
            out.push((k.clone(), ke.clone()));
        }
    }
    if !inserted && !lexp_zero(e) {
        out.push((key.to_string(), e.clone()));
    }
    out
}

/// 规范形：按键排序、同键合并、零指数删除（镜像 normalize，foldr）。
pub(crate) fn lnormalize(u: &LUExpr) -> LUExpr {
    let mut acc: LUExpr = Vec::new();
    for (k, e) in u.iter().rev() {
        acc = linsert_add(k, e, &acc);
    }
    acc
}

pub(crate) fn lequal(a: &LUExpr, b: &LUExpr) -> bool {
    lnormalize(a) == lnormalize(b)
}

/// 裸变量：唯一非零因子、指数 1、且是变量键（镜像 bareVarS，`Q.qeq` 判等）。
fn lbare_var(u: &LUExpr) -> Option<String> {
    let nonzero: Vec<&(String, BigRational)> = u.iter().filter(|(_, e)| !lexp_zero(e)).collect();
    if let [(k, e)] = nonzero.as_slice() {
        if k.starts_with('?') && *e == BigRational::from_integer(BigInt::from(1)) {
            return Some(k.clone());
        }
    }
    None
}

fn lhas_var_key(v: &str, u: &LUExpr) -> bool {
    u.iter().any(|(k, _)| k == v)
}

fn lsolve_bind(v: &str, val: &LUExpr, s: &LSubst) -> Option<LSubst> {
    let vn = lsubst_normalize(val, s);
    if lhas_var_key(v, &vn) {
        return None;
    }
    let mut out = vec![(v.to_string(), vn)];
    out.extend(s.iter().cloned());
    Some(out)
}

/// 统一两个单位表达式：镜像贪婪单变量求解（先等价，再裸变量，最后解方程）。
pub(crate) fn lunify(l: &LUExpr, r: &LUExpr, s: &LSubst) -> Option<LSubst> {
    let ln = lsubst_normalize(l, s);
    let rn = lsubst_normalize(r, s);
    if lequal(&ln, &rn) {
        return Some(s.clone());
    }
    if let Some(v) = lbare_var(&ln) {
        if !lhas_var_key(&v, &rn) {
            return lsolve_bind(&v, &rn, s);
        }
        return lunify_solve(&ln, &rn, s);
    }
    if let Some(v) = lbare_var(&rn) {
        if !lhas_var_key(&v, &ln) {
            return lsolve_bind(&v, &ln, s);
        }
        return lunify_solve(&ln, &rn, s);
    }
    lunify_solve(&ln, &rn, s)
}

fn lunify_solve(ln: &LUExpr, rn: &LUExpr, s: &LSubst) -> Option<LSubst> {
    let equation = ldiv(ln, rn);
    let v = lvars(&equation).into_iter().next()?;
    let k = lexponent(&v, &equation);
    if lexp_zero(&k) {
        return None;
    }
    let inv = BigRational::from_integer(BigInt::from(-1)) / k;
    let factor = lscale(&inv, &lwithout(&v, &equation));
    lsolve_bind(&v, &factor, s)
}

/// 数字字面量树：镜像 `isLiteral`。
pub(crate) fn lis_literal(term: &STerm) -> bool {
    match term {
        STerm::Lit(_) => true,
        STerm::Neg(a) => lis_literal(a),
        STerm::Add(a, b) | STerm::Sub(a, b) | STerm::Mul(a, b) | STerm::Dviv(a, b) => {
            lis_literal(a) && lis_literal(b)
        }
        _ => false,
    }
}

/// 具名单位原子（`!` 内部键）。
pub(crate) fn lunit_atom(name: &str) -> LUExpr {
    vec![(format!("!{name}"), BigRational::from_integer(BigInt::from(1)))]
}

/// 超越函数共享的无量纲规则（镜像 logE/log1pE/expE/sinE/cosE 的同一形状）：
/// 替换归一化后是无量纲就通过；含变量键就统一成无量纲再归一化；否则失败。
fn ldimensionless_rule(ua: &LUExpr, s1: &LSubst) -> Option<(LUExpr, LSubst)> {
    let un = lsubst_normalize(ua, s1);
    if lequal(&un, &Vec::new()) {
        return Some((Vec::new(), s1.clone()));
    }
    if !lvars(&un).is_empty() {
        if let Some(s2) = lunify(ua, &Vec::new(), s1) {
            return Some((Vec::new(), s2));
        }
    }
    None
}

/// 环境：变量名到单位表（镜像 Lean 的 `String → Option UExpr` 及其 if-遮蔽：
/// 联想表正序首个命中即遮蔽，`letv` 的绑定插到最前）。
type LEnv = Vec<(String, LUExpr)>;

fn lenv_lookup<'a>(env: &'a LEnv, x: &str) -> Option<&'a LUExpr> {
    env.iter().find(|(name, _)| name == x).map(|(_, u)| u)
}

/// 标量片段单位推理的 Rust 镜像：与 Lean `SExpr.infer` 逐构造子同构。
pub fn infer_mirror(term: &STerm, env: &LEnv, s: &LSubst) -> Option<(LUExpr, LSubst)> {
    match term {
        STerm::Lit(_) => Some((Vec::new(), s.clone())),
        STerm::Var(x) => lenv_lookup(env, x).cloned().map(|u| (u, s.clone())),
        STerm::Neg(a) => infer_mirror(a, env, s),
        STerm::Add(a, b) | STerm::Sub(a, b) => {
            let (ua, s1) = infer_mirror(a, env, s)?;
            let (ub, _) = infer_mirror(b, env, s)?;
            let s2 = lunify(&ua, &ub, &s1)?;
            Some((ua, s2))
        }
        STerm::Mul(a, b) => {
            let (ua, s1) = infer_mirror(a, env, s)?;
            let (ub, _) = infer_mirror(b, env, s)?;
            Some((lmul(&ua, &ub), s1))
        }
        STerm::Dviv(a, b) => {
            let (ua, s1) = infer_mirror(a, env, s)?;
            let (ub, _) = infer_mirror(b, env, s)?;
            Some((ldiv(&ua, &ub), s1))
        }
        STerm::Lt(a, b) | STerm::Le(a, b) | STerm::Eq(a, b) => {
            let (ua, s1) = infer_mirror(a, env, s)?;
            let (ub, _) = infer_mirror(b, env, s)?;
            let s2 = lunify(&ua, &ub, &s1)?;
            Some((lunit_atom("flag"), s2))
        }
        STerm::SqrtE(a) => {
            let (ua, s1) = infer_mirror(a, env, s)?;
            let half = BigRational::new(BigInt::from(1), BigInt::from(2));
            Some((lscale(&half, &ua), s1))
        }
        STerm::AbsE(a) => infer_mirror(a, env, s),
        STerm::MinE(a, b) | STerm::MaxE(a, b) => {
            let (ua, s1) = infer_mirror(a, env, s)?;
            let (ub, _) = infer_mirror(b, env, s)?;
            match (lis_literal(a), lis_literal(b)) {
                (true, true) => Some((Vec::new(), s1)),
                (true, false) => Some((ub, s1)),
                (false, true) => Some((ua, s1)),
                (false, false) => {
                    let s2 = lunify(&ua, &ub, &s1)?;
                    Some((ua, s2))
                }
            }
        }
        STerm::ClampE(v, lo, hi) => {
            let (uv, s1) = infer_mirror(v, env, s)?;
            let (ulo, _) = infer_mirror(lo, env, s)?;
            let (uhi, _) = infer_mirror(hi, env, s)?;
            let s3 = if lis_literal(lo) {
                Some(s1)
            } else {
                lunify(&uv, &ulo, &s1)
            }?;
            let s5 = if lis_literal(hi) {
                Some(s3)
            } else {
                lunify(&uv, &uhi, &s3)
            }?;
            Some((uv, s5))
        }
        STerm::LogE(a) | STerm::Log1pE(a) | STerm::ExpE(a) | STerm::SinE(a) | STerm::CosE(a) => {
            let (ua, s1) = infer_mirror(a, env, s)?;
            ldimensionless_rule(&ua, &s1)
        }
        STerm::Powr(a, e) => {
            let (ua, s1) = infer_mirror(a, env, s)?;
            Some((lscale(e, &ua), s1))
        }
        STerm::Letv(x, val, body) => {
            if lenv_lookup(env, x).is_some() {
                return None;
            }
            let (uv, s1) = infer_mirror(val, env, s)?;
            // 内联 + β 归约后 letv 缺席是常态；镜像只为完整性。
            let mut shadowed = vec![(x.clone(), uv)];
            shadowed.extend(env.iter().cloned());
            infer_mirror(body, &shadowed, &s1)
        }
    }
}

/// 规范形单位表的 Lean 列表文本（与 `unit_expr_text` 同键序规则，作用于镜像层）。
pub(crate) fn lnormalize_text(u: &LUExpr) -> String {
    let mut factors = Vec::new();
    for (key, exponent) in u {
        if lexp_zero(exponent) {
            continue;
        }
        let lean_key = if let Some(name) = key.strip_prefix('!') {
            format!("(UKey.unit \"{name}\")")
        } else if let Some(name) = key.strip_prefix('?') {
            format!("(UKey.var \"{name}\")")
        } else {
            format!("(UKey.unit \"{key}\")")
        };
        factors.push(format!("⟨{lean_key}, {}⟩", q_text(exponent)));
    }
    format!("[{}]", factors.join(", "))
}

/// 包络探测结果：域内采样点、可用参数级与宽度档位。
pub struct EnclProbe {
    /// 包络环境赋值（点包络；首个域内候选点）。
    pub assignments: Vec<(String, BigRational)>,
    /// 缩放深度（收敛域决定的最低档）。
    pub m: u32,
    /// 二分迭代数。
    pub k: u32,
    /// 内核核定的宽度上界（分子, 分母）：镜像实测宽度的最小二幂上界。
    pub width_num: i64,
    /// 宽度分母（二幂）。
    pub width_den: i64,
}

/// 公式级证书分析结果。
pub struct FormulaCert {
    /// 公式名。
    pub name: String,
    /// 翻译后的项（β 归约完成，无 let）。
    pub term: STerm,
    /// 参数名序。
    pub params: Vec<String>,
    /// 单位环境文本（参数声明的 UExpr）。
    pub env_u: String,
    /// 声明返回单位的规范形文本；缺声明或带秩时为 None。
    pub declared_u: Option<String>,
    /// 多点精确求值（可能为空——超越公式是常态）。
    pub points: Vec<SamplePoint>,
    /// 逐参数导数证书数据（参数名, 导数项）；跳过原因记 notes。
    pub derivs: Vec<(String, STerm)>,
    /// 包络探测；全部候选点域外或收敛域不满足时如实 None。
    pub encl: Option<EnclProbe>,
    /// 如实记录的缺口与跳过原因。
    pub notes: Vec<String>,
}

/// 分析一条公式：翻译、类型环境、多点求值、导数项。不可翻译返回原因。
pub fn analyze(compiled: &Compiled, lib: &Library) -> Result<FormulaCert, Untranslatable> {
    for param in &compiled.formula.params {
        if param.ty.rank != crate::Rank::Scalar {
            return unsupported(format!(
                "参数 `{}` 声明为{}，张量行属第二期",
                param.name,
                param.ty.rank.label()
            ));
        }
    }
    if compiled.formula.ret.rank != crate::Rank::Scalar {
        return unsupported("返回类型不是标量，张量行属第二期".to_string());
    }
    let term = translate_closed(&compiled.formula.body, lib)?;
    let free = term.free_vars();
    let param_names: Vec<String> = compiled
        .formula
        .params
        .iter()
        .map(|param| param.name.clone())
        .collect();
    for var in &free {
        if !param_names.contains(var) {
            return unsupported(format!("自由变量 `{var}` 不在形参内（库外依赖）"));
        }
    }
    let mut notes = Vec::new();

    // 类型环境：逐形参的声明单位。缺声明（unknown）的参数无法镜像，整条类型证书跳过。
    let mut env_entries: Vec<(String, String)> = Vec::new();
    let mut env_ok = true;
    for param in &compiled.formula.params {
        if param.ty.is_undeclared() {
            env_ok = false;
            notes.push(format!("参数 `{}` 缺单位声明，类型证书跳过", param.name));
            break;
        }
        match base_unit_expr(&param.ty.base) {
            Some(expr) => env_entries.push((param.name.clone(), unit_expr_text(&expr))),
            None => {
                env_ok = false;
                notes.push(format!("参数 `{}` 的单位无法镜像，类型证书跳过", param.name));
                break;
            }
        }
    }
    let env_u = if env_ok {
        let mut text = "fun x => ".to_string();
        for (name, unit) in &env_entries {
            text.push_str(&format!("if x = \"{name}\" then some {unit} else "));
        }
        text.push_str("none");
        text
    } else {
        String::new()
    };
    let declared_u = if !env_ok {
        None
    } else {
        // 类型证书的判等期望是**内联后项**的单位推理结果（Lean infer 的精确镜像），
        // 不是声明的返回单位：`-> nat` 这类名义标签不参与单位代数，
        // 内联后体算出什么就判等什么；推理失败如实缺席。
        let env_entries_mirror: Vec<(String, LUExpr)> = compiled
            .formula
            .params
            .iter()
            .filter_map(|param| {
                base_unit_expr(&param.ty.base).map(|expr| {
                    let lu: LUExpr = expr
                        .factors()
                        .iter()
                        .map(|(k, e)| (k.clone(), e.clone()))
                        .collect();
                    (param.name.clone(), lu)
                })
            })
            .collect();
        match infer_mirror(&term, &env_entries_mirror, &Vec::new()) {
            Some((u, _)) => Some(format!(
                "(UExpr.normalize {})",
                lnormalize_text(&lnormalize(&u))
            )),
            None => {
                notes.push("内联后项的单位推理失败（内联使标签组合的代数缺口暴露），类型证书跳过".to_string());
                None
            }
        }
    };

    let points = sample_points(compiled, lib);
    if points.is_empty() {
        notes.push("全部候选点上都不可精确求值（超越运算是常态）；deval 段缺席".to_string());
    }

    let mut derivs = Vec::new();
    if term.has_nonsmooth() {
        notes.push("含比较 / abs / min / max / clamp，符号导数无定义；导数证书跳过".to_string());
    } else if term.has_side_conditions() {
        notes.push("含除法 / 开方 / 对数 / 幂：domDiff 侧条件非平凡，导数证书本轮跳过".to_string());
    } else {
        for name in &param_names {
            match sderiv_mirror(&term, name) {
                Some(deriv) => derivs.push((name.clone(), deriv)),
                None => notes.push(format!("对 `{name}` 的符号导数镜像失败")),
            }
        }
    }

    let encl = probe_enclosure(&term, &param_names, &mut notes);

    Ok(FormulaCert {
        name: compiled.formula.name.clone(),
        term,
        params: param_names,
        env_u,
        declared_u,
        points,
        derivs,
        encl,
        notes,
    })
}

/// 包络探测：按候选点序找首个域内点（enclose 可算），再按收敛域升 m 档，
/// 宽度上界取镜像实测的最小二幂界（1/2, 1/4, …, 1/256）中第一个成立的；
/// 全部失败如实 None 并记注。镜像只负责探测——证书里是未归约的内核项，
/// 探测偏差最坏是编译失败。
fn probe_enclosure(term: &STerm, params: &[String], notes: &mut Vec<String>) -> Option<EnclProbe> {
    for candidate in candidate_points(params.len()) {
        let assignments: Vec<(String, BigRational)> = params
            .iter()
            .cloned()
            .zip(candidate.iter().cloned())
            .collect();
        let env: REnv = assignments
            .iter()
            .map(|(name, value)| (name.clone(), riq_point(value)))
            .collect();
        if enclose_mirror(term, &env, 3, 8).is_none() {
            continue;
        }
        let m = if check_encl_mirror(term, &env, 2, 8) {
            2
        } else if check_encl_mirror(term, &env, 3, 8) {
            3
        } else {
            notes.push("包络收敛域条件在 m ≤ 3 内不满足（泰勒域固有），包络证书跳过".to_string());
            return None;
        };
        let width = enclose_mirror(term, &env, m, 8)
            .map(|i| &i.hi - &i.lo)
            .unwrap_or_else(|| BigRational::from_integer(BigInt::from(0)));
        // 宽度档位从紧到松：1/256, 1/128, …, 1/2 中第一个成立的二幂界；
        // 越紧的界证书越强，全超 1/2 如实缺席。
        let mut chosen = None;
        for shift in (1..=8u32).rev() {
            let den = 1i64 << shift;
            if width <= BigRational::new(BigInt::from(1), BigInt::from(den)) {
                chosen = Some((1i64, den));
                break;
            }
        }
        match chosen {
            Some((num, den)) => {
                return Some(EnclProbe {
                    assignments,
                    m,
                    k: 8,
                    width_num: num,
                    width_den: den,
                })
            }
            None => {
                notes.push(format!(
                    "域内点的包络宽度 {} 超过 1/2（精度证人缺席），包络证书跳过",
                    width
                ));
                return None;
            }
        }
    }
    notes.push("全部候选点都在包络域外（log/除法/幂的符号条件），包络证书跳过".to_string());
    None
}

/// 采样点的 deval 环境文本。
pub fn env_q_text(point: &SamplePoint) -> String {
    let entries: Vec<String> = point
        .assignments
        .iter()
        .map(|(name, value)| format!("(\"{name}\", {})", q_text(value)))
        .collect();
    format!("Q.envOf [{}]", entries.join(", "))
}

// ============ Lean enclose / checkEncl 的 Rust 镜像 ============
//
// 对 STerm 跑与内核逐构造子同构的包络算术。镜像的用途是**探测**：
// 采样点是否域内、checkEncl 是否通过、宽度精确值是多少——写入证书的只有
// 内核能自算的未归约项与宽度上界，镜像偏差最坏是编译失败，不是静默错误。

/// 有理区间（镜像 `IQ`）。
#[derive(Clone, Debug, PartialEq)]
pub struct RIQ {
    /// 下界。
    pub lo: BigRational,
    /// 上界。
    pub hi: BigRational,
}

fn rq(n: i64, d: i64) -> BigRational {
    BigRational::new(BigInt::from(n), BigInt::from(d))
}

fn riq_point(q: &BigRational) -> RIQ {
    RIQ {
        lo: q.clone(),
        hi: q.clone(),
    }
}

fn riq_add(a: &RIQ, b: &RIQ) -> RIQ {
    RIQ {
        lo: &a.lo + &b.lo,
        hi: &a.hi + &b.hi,
    }
}

fn riq_sub(a: &RIQ, b: &RIQ) -> RIQ {
    RIQ {
        lo: &a.lo - &b.hi,
        hi: &a.hi - &b.lo,
    }
}

fn riq_neg(a: &RIQ) -> RIQ {
    RIQ {
        lo: -&a.hi,
        hi: -&a.lo,
    }
}

fn riq_mid(a: &RIQ) -> BigRational {
    rq(1, 2) * (&a.lo + &a.hi)
}

fn riq_rad(a: &RIQ) -> BigRational {
    rq(1, 2) * (&a.hi - &a.lo)
}

/// 中心-半径乘法（镜像 IQ.mul）。
fn riq_mul(a: &RIQ, b: &RIQ) -> RIQ {
    let ma = riq_mid(a);
    let mb = riq_mid(b);
    let ra = riq_rad(a);
    let rb = riq_rad(b);
    let c = &ma * &mb;
    let r = ma.abs() * &rb + mb.abs() * &ra + &ra * &rb;
    RIQ {
        lo: &c - &r,
        hi: &c + &r,
    }
}

fn riq_inv(a: &RIQ) -> Option<RIQ> {
    if a.lo > BigRational::from_integer(BigInt::from(0)) {
        Some(RIQ {
            lo: BigRational::from_integer(BigInt::from(1)) / &a.hi,
            hi: BigRational::from_integer(BigInt::from(1)) / &a.lo,
        })
    } else {
        None
    }
}

fn riq_div(a: &RIQ, b: &RIQ) -> Option<RIQ> {
    riq_inv(b).map(|bi| riq_mul(a, &bi))
}

fn riq_scale(c: &BigRational, a: &RIQ) -> RIQ {
    if c >= &BigRational::from_integer(BigInt::from(0)) {
        RIQ {
            lo: c * &a.lo,
            hi: c * &a.hi,
        }
    } else {
        RIQ {
            lo: c * &a.hi,
            hi: c * &a.lo,
        }
    }
}

fn riq_join(a: &RIQ, b: &RIQ) -> RIQ {
    RIQ {
        lo: if a.lo <= b.lo { a.lo.clone() } else { b.lo.clone() },
        hi: if a.hi >= b.hi { a.hi.clone() } else { b.hi.clone() },
    }
}

fn riq_min(a: &RIQ, b: &RIQ) -> RIQ {
    RIQ {
        lo: if a.lo <= b.lo { a.lo.clone() } else { b.lo.clone() },
        hi: if a.hi <= b.hi { a.hi.clone() } else { b.hi.clone() },
    }
}

fn riq_max(a: &RIQ, b: &RIQ) -> RIQ {
    RIQ {
        lo: if a.lo >= b.lo { a.lo.clone() } else { b.lo.clone() },
        hi: if a.hi >= b.hi { a.hi.clone() } else { b.hi.clone() },
    }
}

fn riq_abs(a: &RIQ) -> RIQ {
    let zero = BigRational::from_integer(BigInt::from(0));
    if a.lo >= zero {
        a.clone()
    } else if a.hi <= zero {
        RIQ {
            lo: -&a.hi,
            hi: -&a.lo,
        }
    } else {
        let nlo = -&a.lo;
        RIQ {
            lo: zero,
            hi: if nlo >= a.hi { nlo } else { a.hi.clone() },
        }
    }
}

fn qpow(a: &BigRational, n: u32) -> BigRational {
    let mut acc = BigRational::from_integer(BigInt::from(1));
    for _ in 0..n {
        acc *= a;
    }
    acc
}

/// 前 n 项泰勒部分和（镜像 taylorExpQ）：`∑_{i<n} r^i / i!`。
fn taylor_exp_q(r: &BigRational, n: u32) -> BigRational {
    let mut acc = BigRational::from_integer(BigInt::from(0));
    for i in 0..n {
        let mut fact = BigInt::from(1);
        for j in 1..=i {
            fact *= BigInt::from(j);
        }
        acc += qpow(r, i) / BigRational::from_integer(fact);
    }
    acc
}

/// 13 阶余项界（镜像 remBoundQ）：`|r|^13 · 14/(13!·13)`。
fn rem_bound_q(r: &BigRational) -> BigRational {
    let mut fact13 = BigInt::from(1);
    for j in 1..=13u32 {
        fact13 *= BigInt::from(j);
    }
    qpow(&r.abs(), 13) * rq(14, 1) / BigRational::from_integer(fact13 * BigInt::from(13))
}

fn exp_core_encl(r: &BigRational) -> RIQ {
    let t = taylor_exp_q(r, 13);
    let rem = rem_bound_q(r);
    RIQ {
        lo: &t - &rem,
        hi: &t + &rem,
    }
}

/// 2 的幂缩放除法（镜像 divPow2）。
fn div_pow2(q: &BigRational, m: u32) -> BigRational {
    q / BigRational::from_integer(BigInt::from(1u64 << m.min(20)))
}

fn iter_sq_aux(k: u32, i: RIQ) -> RIQ {
    let mut cur = i;
    for _ in 0..k {
        cur = riq_mul(&cur.clone(), &cur);
    }
    cur
}

/// exp 全包络（镜像 expEncl）：缩放进收敛区再平方还原。
fn exp_encl(q: &BigRational, m: u32) -> RIQ {
    iter_sq_aux(m, exp_core_encl(&div_pow2(q, m)))
}

fn mid_of(lo: &BigRational, hi: &BigRational) -> BigRational {
    rq(1, 2) * (lo + hi)
}

fn sqrt_step(a: &BigRational, lo: &BigRational, hi: &BigRational) -> (BigRational, BigRational) {
    let mid = mid_of(lo, hi);
    if &mid * &mid <= *a {
        (mid, hi.clone())
    } else {
        (lo.clone(), mid)
    }
}

fn sqrt_bisect(a: &BigRational, k: u32) -> (BigRational, BigRational) {
    let one = BigRational::from_integer(BigInt::from(1));
    let hi0 = if one >= *a { one } else { a.clone() };
    let mut cur = (BigRational::from_integer(BigInt::from(0)), hi0);
    for _ in 0..k {
        cur = sqrt_step(a, &cur.0, &cur.1);
    }
    cur
}

fn sqrt_encl(a: &BigRational, k: u32) -> RIQ {
    let (lo, hi) = sqrt_bisect(a, k);
    RIQ { lo, hi }
}

fn inv_or_zero(a: &BigRational) -> BigRational {
    if a == &BigRational::from_integer(BigInt::from(0)) {
        BigRational::from_integer(BigInt::from(0))
    } else {
        BigRational::from_integer(BigInt::from(1)) / a
    }
}

fn log_init(a: &BigRational) -> (BigRational, BigRational) {
    (
        BigRational::from_integer(BigInt::from(1)) - inv_or_zero(a),
        a - BigRational::from_integer(BigInt::from(1)),
    )
}

fn log_step(a: &BigRational, m: u32, lo: &BigRational, hi: &BigRational) -> (BigRational, BigRational) {
    let mid = mid_of(lo, hi);
    let e = exp_encl(&mid, m);
    if e.hi < *a {
        (mid, hi.clone())
    } else if *a < e.lo {
        (lo.clone(), mid)
    } else {
        (lo.clone(), hi.clone())
    }
}

fn log_bisect(a: &BigRational, m: u32, k: u32) -> (BigRational, BigRational) {
    let mut cur = log_init(a);
    for _ in 0..k {
        cur = log_step(a, m, &cur.0, &cur.1);
    }
    cur
}

fn log_encl(a: &BigRational, m: u32, k: u32) -> RIQ {
    let (lo, hi) = log_bisect(a, m, k);
    RIQ { lo, hi }
}

fn log_mono_encl(i: &RIQ, m: u32, k: u32) -> RIQ {
    riq_join(&log_encl(&i.lo, m, k), &log_encl(&i.hi, m, k))
}

fn exp_mono_encl(i: &RIQ, m: u32) -> RIQ {
    riq_join(&exp_encl(&i.lo, m), &exp_encl(&i.hi, m))
}

fn powr_encl(i: &RIQ, p: &BigRational, m: u32, k: u32) -> RIQ {
    exp_mono_encl(&riq_scale(p, &log_mono_encl(i, m, k)), m)
}

fn sincos_crude() -> RIQ {
    RIQ {
        lo: BigRational::from_integer(BigInt::from(-1)),
        hi: BigRational::from_integer(BigInt::from(1)),
    }
}

/// 包络环境（镜像 EnvI 的点环境用法）。
type REnv = Vec<(String, RIQ)>;

fn renv_lookup(env: &REnv, x: &str) -> RIQ {
    env.iter()
        .find(|(name, _)| name == x)
        .map(|(_, i)| i.clone())
        .unwrap_or_else(|| riq_point(&BigRational::from_integer(BigInt::from(0))))
}

fn renv_update(env: &REnv, x: &str, i: RIQ) -> REnv {
    let mut out: REnv = vec![(x.to_string(), i)];
    out.extend(env.iter().filter(|(name, _)| name != x).cloned());
    out
}

/// 表达式树包络的 Rust 镜像：与 Lean `enclose` 逐构造子同构。
pub fn enclose_mirror(term: &STerm, env: &REnv, m: u32, k: u32) -> Option<RIQ> {
    match term {
        STerm::Lit(q) => Some(riq_point(q)),
        STerm::Var(x) => Some(renv_lookup(env, x)),
        STerm::Neg(a) => enclose_mirror(a, env, m, k).map(|x| riq_neg(&x)),
        STerm::Add(a, b) => {
            let x = enclose_mirror(a, env, m, k)?;
            let y = enclose_mirror(b, env, m, k)?;
            Some(riq_add(&x, &y))
        }
        STerm::Sub(a, b) => {
            let x = enclose_mirror(a, env, m, k)?;
            let y = enclose_mirror(b, env, m, k)?;
            Some(riq_sub(&x, &y))
        }
        STerm::Mul(a, b) => {
            let x = enclose_mirror(a, env, m, k)?;
            let y = enclose_mirror(b, env, m, k)?;
            Some(riq_mul(&x, &y))
        }
        STerm::Dviv(a, b) => {
            let x = enclose_mirror(a, env, m, k)?;
            let y = enclose_mirror(b, env, m, k)?;
            riq_div(&x, &y)
        }
        STerm::Lt(_, _) | STerm::Le(_, _) | STerm::Eq(_, _) => Some(RIQ {
            lo: BigRational::from_integer(BigInt::from(0)),
            hi: BigRational::from_integer(BigInt::from(1)),
        }),
        STerm::SqrtE(a) => {
            let x = enclose_mirror(a, env, m, k)?;
            if x.lo >= BigRational::from_integer(BigInt::from(0)) {
                Some(RIQ {
                    lo: sqrt_encl(&x.lo, k).lo,
                    hi: sqrt_encl(&x.hi, k).hi,
                })
            } else {
                None
            }
        }
        STerm::AbsE(a) => enclose_mirror(a, env, m, k).map(|x| riq_abs(&x)),
        STerm::MinE(a, b) => {
            let x = enclose_mirror(a, env, m, k)?;
            let y = enclose_mirror(b, env, m, k)?;
            Some(riq_min(&x, &y))
        }
        STerm::MaxE(a, b) => {
            let x = enclose_mirror(a, env, m, k)?;
            let y = enclose_mirror(b, env, m, k)?;
            Some(riq_max(&x, &y))
        }
        STerm::ClampE(v, lo, hi) => {
            let x = enclose_mirror(v, env, m, k)?;
            let l = enclose_mirror(lo, env, m, k)?;
            let h = enclose_mirror(hi, env, m, k)?;
            Some(riq_min(&riq_max(&x, &l), &h))
        }
        STerm::LogE(a) => {
            let x = enclose_mirror(a, env, m, k)?;
            if x.lo > BigRational::from_integer(BigInt::from(0)) {
                Some(log_mono_encl(&x, m, k))
            } else {
                None
            }
        }
        STerm::Log1pE(a) => {
            let x = enclose_mirror(a, env, m, k)?;
            let shifted = riq_add(&x, &riq_point(&BigRational::from_integer(BigInt::from(1))));
            if shifted.lo > BigRational::from_integer(BigInt::from(0)) {
                Some(log_mono_encl(&shifted, m, k))
            } else {
                None
            }
        }
        STerm::ExpE(a) => {
            let x = enclose_mirror(a, env, m, k)?;
            Some(exp_mono_encl(&x, m))
        }
        STerm::SinE(a) => enclose_mirror(a, env, m, k).map(|_| sincos_crude()),
        STerm::CosE(a) => enclose_mirror(a, env, m, k).map(|_| sincos_crude()),
        STerm::Powr(a, p) => {
            let x = enclose_mirror(a, env, m, k)?;
            if x.lo > BigRational::from_integer(BigInt::from(0)) {
                Some(powr_encl(&x, p, m, k))
            } else {
                None
            }
        }
        STerm::Letv(x, val, body) => {
            let iv = enclose_mirror(val, env, m, k)?;
            enclose_mirror(body, &renv_update(env, x, iv), m, k)
        }
    }
}

/// 小量条件（镜像 smallQ）：`|q / 2^m| ≤ 1/2`。
fn small_q(q: &BigRational, m: u32) -> bool {
    div_pow2(q, m).abs() <= rq(1, 2)
}

fn small_all(f: impl Fn(u32) -> bool, k: u32) -> bool {
    (0..k).all(&f)
}

/// logMonoEncl 两端点二分全程的小量条件（镜像 checkLogMono）。
fn check_log_mono(x: &RIQ, m: u32, k: u32) -> bool {
    small_all(
        |j| {
            let b = log_bisect(&x.lo, m, j);
            small_q(&mid_of(&b.0, &b.1), m)
        },
        k,
    ) && small_all(
        |j| {
            let b = log_bisect(&x.hi, m, j);
            small_q(&mid_of(&b.0, &b.1), m)
        },
        k,
    )
}

/// 收敛域条件累积的 Rust 镜像：与 Lean `checkEncl` 逐构造子同构。
pub fn check_encl_mirror(term: &STerm, env: &REnv, m: u32, k: u32) -> bool {
    match term {
        STerm::Lit(_) | STerm::Var(_) => true,
        STerm::Neg(a) | STerm::SqrtE(a) | STerm::AbsE(a) => check_encl_mirror(a, env, m, k),
        STerm::Add(a, b)
        | STerm::Sub(a, b)
        | STerm::Mul(a, b)
        | STerm::Dviv(a, b)
        | STerm::Lt(a, b)
        | STerm::Le(a, b)
        | STerm::Eq(a, b)
        | STerm::MinE(a, b)
        | STerm::MaxE(a, b) => {
            check_encl_mirror(a, env, m, k) && check_encl_mirror(b, env, m, k)
        }
        STerm::ClampE(v, lo, hi) => {
            check_encl_mirror(v, env, m, k)
                && check_encl_mirror(lo, env, m, k)
                && check_encl_mirror(hi, env, m, k)
        }
        STerm::LogE(a) => match enclose_mirror(a, env, m, k) {
            Some(x) => check_encl_mirror(a, env, m, k) && check_log_mono(&x, m, k),
            None => false,
        },
        STerm::Log1pE(a) => match enclose_mirror(a, env, m, k) {
            Some(x) => {
                let shifted = riq_add(&x, &riq_point(&BigRational::from_integer(BigInt::from(1))));
                check_encl_mirror(a, env, m, k) && check_log_mono(&shifted, m, k)
            }
            None => false,
        },
        STerm::ExpE(a) => match enclose_mirror(a, env, m, k) {
            Some(x) => {
                check_encl_mirror(a, env, m, k) && small_q(&x.lo, m) && small_q(&x.hi, m)
            }
            None => false,
        },
        STerm::SinE(a) | STerm::CosE(a) => check_encl_mirror(a, env, m, k),
        STerm::Powr(a, p) => match enclose_mirror(a, env, m, k) {
            Some(x) => {
                let scaled = riq_scale(p, &log_mono_encl(&x, m, k));
                check_encl_mirror(a, env, m, k)
                    && check_log_mono(&x, m, k)
                    && small_q(&scaled.lo, m)
                    && small_q(&scaled.hi, m)
            }
            None => false,
        },
        STerm::Letv(x, val, body) => {
            match enclose_mirror(val, env, m, k) {
                Some(iv) => {
                    // 镜像 Lean：checkEncl 的 letv 分支需要 val 与小体同查（见 Enclose.lean）。
                    check_encl_mirror(val, env, m, k)
                        && check_encl_mirror(body, &renv_update(env, x, iv), m, k)
                }
                None => false,
            }
        }
    }
}

/// 包络环境文本（点包络）。`assignments` 空时按参数名序在调用方补全；
/// 这里只负责把给定的赋值写成 if 链。
pub fn env_i_text(assignments: &[(String, BigRational)]) -> String {
    let mut text = "fun x => ".to_string();
    for (name, value) in assignments {
        text.push_str(&format!(
            "if x = \"{name}\" then IQ.point {} else ",
            q_text(value)
        ));
    }
    text.push_str("IQ.point (Q.ofInt 0)");
    text
}

#[cfg(test)]
mod tests;
