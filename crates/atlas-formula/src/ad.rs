//! 前向模式自动微分（对偶数）：同样**逐 AST 节点**，不逐公式名。
//!
//! 这是设计 §4 要的 `derive` 组件的底层：IR 表达式 → 导数（JVP 的定义）。
//! [`jvp`] 对偶数环境沿 AST 组合出 `(值, 方向导数)`；`Call` 命中用户公式时
//! **递归进它的体**，所以「新增一行公式后导数在不改 Rust 的前提下可用」。
//!
//! 秩标量口径：每个绑定是一个 [`Dual`]。数组归约 / gather / argmax 等没有秩标量
//! 导数规则，返回 [`NotAnalyzable`]，点名缺什么。本模块是**纯函数库**，不做组件登记
//! （组件接线是后续阶段，且 `atlas-cli` 不由本阶段改）。

use std::collections::BTreeMap;

use crate::ast::{BinOp, Expr};
use crate::interval::NotAnalyzable;
use crate::Library;

/// 一个对偶数 `(值, 导数)`：`deriv` 是沿当前种子方向的方向导数。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dual {
    /// 函数值。
    pub value: f64,
    /// 方向导数（`d/dε`）。
    pub deriv: f64,
}

impl Dual {
    /// 常量对偶数（导数为 0）。
    pub fn constant(value: f64) -> Self {
        Self { value, deriv: 0.0 }
    }

    /// 变量对偶数：`value` 处取值、沿自身方向导数为 1。
    pub fn variable(value: f64) -> Self {
        Self { value, deriv: 1.0 }
    }
}

/// 沿 AST 前向求值并累积导数。
pub fn jvp(expr: &Expr, env: &BTreeMap<&str, Dual>, lib: &Library) -> Result<Dual, NotAnalyzable> {
    match expr {
        Expr::Number(value, _) => Ok(Dual::constant(*value)),
        Expr::Var(name) => env
            .get(name.as_str())
            .copied()
            .ok_or_else(|| NotAnalyzable::Unsupported(format!("变量 `{name}` 没有绑定对偶数"))),
        Expr::Neg(inner) => {
            let d = jvp(inner, env, lib)?;
            Ok(Dual {
                value: -d.value,
                deriv: -d.deriv,
            })
        }
        Expr::Binary(op, left, right) => {
            let l = jvp(left, env, lib)?;
            let r = jvp(right, env, lib)?;
            Ok(match op {
                BinOp::Add => Dual {
                    value: l.value + r.value,
                    deriv: l.deriv + r.deriv,
                },
                BinOp::Sub => Dual {
                    value: l.value - r.value,
                    deriv: l.deriv - r.deriv,
                },
                BinOp::Mul => Dual {
                    value: l.value * r.value,
                    deriv: l.deriv * r.value + l.value * r.deriv,
                },
                BinOp::Div => {
                    if r.value == 0.0 {
                        return Err(NotAnalyzable::Unsupported("除法分母为 0".to_string()));
                    }
                    Dual {
                        value: l.value / r.value,
                        deriv: (l.deriv * r.value - l.value * r.deriv) / (r.value * r.value),
                    }
                }
                BinOp::ElementMul => {
                    return Err(NotAnalyzable::Rank("逐元素乘需要数组载荷".to_string()))
                }
                BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne => {
                    return Err(NotAnalyzable::Unsupported("比较没有实数导数".to_string()))
                }
            })
        }
        Expr::Let(bound, value, body) => {
            let d = jvp(value, env, lib)?;
            let mut inner = env.clone();
            inner.insert(bound.as_str(), d);
            jvp(body, &inner, lib)
        }
        Expr::Index(..) => Err(NotAnalyzable::Rank("索引/切片作用于数组载荷".to_string())),
        Expr::Call(name, args) => jvp_call(name, args, env, lib),
    }
}

fn jvp_call(
    name: &str,
    args: &[Expr],
    env: &BTreeMap<&str, Dual>,
    lib: &Library,
) -> Result<Dual, NotAnalyzable> {
    if let Some(compiled) = lib.get(name) {
        if args.len() != compiled.formula.params.len() {
            return Err(NotAnalyzable::Unsupported(format!(
                "公式 `{name}` 需要 {} 个实参，收到 {}",
                compiled.formula.params.len(),
                args.len()
            )));
        }
        let mut inner: BTreeMap<&str, Dual> = BTreeMap::new();
        for (param, arg) in compiled.formula.params.iter().zip(args) {
            inner.insert(param.name.as_str(), jvp(arg, env, lib)?);
        }
        return jvp(&compiled.formula.body, &inner, lib);
    }
    let one = |index: usize| -> Result<Dual, NotAnalyzable> {
        args.get(index)
            .map(|arg| jvp(arg, env, lib))
            .unwrap_or_else(|| Err(NotAnalyzable::Unsupported(format!("`{name}` 参数不足"))))
    };
    match name {
        "sqrt" => {
            let d = one(0)?;
            if d.value < 0.0 {
                return Err(NotAnalyzable::Unsupported("`sqrt` 含负数".to_string()));
            }
            Ok(Dual {
                value: d.value.sqrt(),
                deriv: if d.value == 0.0 {
                    // sqrt'(0) 无穷；不把导数糊成有限值。
                    return Err(NotAnalyzable::Unsupported("`sqrt` 在 0 处导数无穷".to_string()));
                } else {
                    d.deriv / (2.0 * d.value.sqrt())
                },
            })
        }
        "exp" => {
            let d = one(0)?;
            let e = d.value.exp();
            Ok(Dual {
                value: e,
                deriv: e * d.deriv,
            })
        }
        "log1p" => {
            let d = one(0)?;
            if d.value <= -1.0 {
                return Err(NotAnalyzable::Unsupported("log1p 要求 x > -1".into()));
            }
            Ok(Dual {
                value: d.value.ln_1p(),
                deriv: d.deriv / (1.0 + d.value),
            })
        }
        "log" => {
            let d = one(0)?;
            if d.value <= 0.0 {
                return Err(NotAnalyzable::Unsupported("`log` 定义域是正数".to_string()));
            }
            Ok(Dual {
                value: d.value.ln(),
                deriv: d.deriv / d.value,
            })
        }
        "abs" => {
            let d = one(0)?;
            Ok(Dual {
                value: d.value.abs(),
                deriv: if d.value > 0.0 {
                    d.deriv
                } else if d.value < 0.0 {
                    -d.deriv
                } else {
                    0.0
                },
            })
        }
        "min" | "max" => {
            if args.len() != 2 {
                return Err(NotAnalyzable::Rank(format!("`{name}` 的数组归约")));
            }
            let l = one(0)?;
            let r = one(1)?;
            let pick_left = if name == "min" {
                l.value <= r.value
            } else {
                l.value >= r.value
            };
            let chosen = if pick_left { l } else { r };
            Ok(Dual {
                value: chosen.value,
                deriv: chosen.deriv,
            })
        }
        "clamp" => {
            if args.len() != 3 {
                return Err(NotAnalyzable::Unsupported("`clamp` 需要三个参数".to_string()));
            }
            let d = one(0)?;
            let low = one(1)?;
            let high = one(2)?;
            let in_range = d.value >= low.value && d.value <= high.value;
            Ok(Dual {
                value: d.value.clamp(low.value, high.value),
                deriv: if in_range { d.deriv } else { 0.0 },
            })
        }
        "pow" => {
            if args.len() != 2 {
                return Err(NotAnalyzable::Unsupported("`pow` 需要两个参数".to_string()));
            }
            let base = one(0)?;
            match &args[1] {
                Expr::Number(k, _) => Ok(Dual {
                    value: base.value.powf(*k),
                    deriv: k * base.value.powf(*k - 1.0) * base.deriv,
                }),
                _ => Err(NotAnalyzable::Unsupported(
                    "`pow` 的指数必须是字面常数才有标量导数规则".to_string(),
                )),
            }
        }
        other if crate::eval::ARRAY_KERNELS.contains(&other) => {
            Err(NotAnalyzable::Kernel(format!("{other}（数组/核，无标量导数规则）")))
        }
        other => Err(NotAnalyzable::Kernel(other.to_string())),
    }
}

/// `expr` 对 `var` 的偏导数（把 `var` 沿自身方向、其余按 `env` 取值）。
///
/// 单调性判定的来源：若 [`partial`] 在 `var` 的整个取值范围保持定号，`expr` 在该区间上单调。
pub fn partial(
    expr: &Expr,
    var: &str,
    point: f64,
    env: &BTreeMap<&str, Dual>,
    lib: &Library,
) -> Result<f64, NotAnalyzable> {
    let mut seeded = env.clone();
    seeded.insert(var, Dual::variable(point));
    Ok(jvp(expr, &seeded, lib)?.deriv)
}

#[cfg(test)]
mod tests;
