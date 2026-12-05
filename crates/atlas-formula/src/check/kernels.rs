//! 原语调用的类型规则：按**原语**（sum / softmax / contract / gather …）给出单位与命名轴结果。
//!
//! 这里是数学原语的类型内核，不是算子白名单：具体量的名字与算式住在
//! `formulas/*.atlas`，新增一个量不需要动本文件（设计 §2.1 / §2.2）。

use super::*;
use super::binary_rules::*;
use super::inference::*;
use crate::dimension::Verdict;

mod linalg;
mod spectral;

pub(super) fn call(
    name: &str,
    slots: &[Slot],
    ast_args: &[Expr],
    lib: &BTreeMap<String, Signature>,
    subst: &mut Subst,
    context: &str,
) -> Result<Inferred, FormulaError> {
    let literals: Vec<bool> = slots
        .iter()
        .map(|slot| matches!(slot, Slot::Value(_, literal) if *literal))
        .collect();
    match name {
        // 归约内核共用同一条类型规则：数组归约为它的元素单位；带轴名时去掉那条轴。
        // 这是内核对单位多态的陈述，不是估计量白名单——估计量名字住在公式数据里。
        "sum" | "mean" | "median" | "prod" => match slots.len() {
            1 => full_reduction(context, name, slots[0].value(context, name, 0)?, subst),
            2 => reduction_with_axis(context, name, slots, subst),
            got => Err(arity_error(context, name, 1, got)),
        },
        "dot" => {
            if slots.len() != 2 {
                return Err(arity_error(context, name, 2, slots.len()));
            }
            let left = slots[0].value(context, name, 0)?;
            let right = slots[1].value(context, name, 1)?;
            require_array(context, name, left)?;
            require_array(context, name, right)?;
            if left.rank != right.rank {
                return Err(rank_error(
                    context,
                    "dot",
                    left,
                    right,
                    "点积把两侧逐元素相乘后全体求和，秩必须相同",
                ));
            }
            if !axes_compatible(&left.axes, &right.axes) {
                return Err(rank_error(context, "dot", left, right, "两侧的命名轴不一致"));
            }
            Ok(Inferred {
                dim: normalize(&left.dim, subst).mul(&normalize(&right.dim, subst)),
                rank: Rank::Scalar,
                unit: None,
                axes: Vec::new(),
            })
        }
        // 谱 / 轴族原语住 `check/kernels/spectral.rs`（逐字节搬走，臂体未改）。
        "sort_desc" | "eigvalsh" | "svdvals" | "row_span_residual" | "norm_rows"
        | "norm_cols" | "mean_axis0" | "var_axis0" => {
            spectral::spectral(name, slots, ast_args, subst, context)
        }
        // 逐元素计数谓词：任何 ≥ 1 的秩都数得出零 / 非零元素的个数；带轴名时数每条切片。
        // 两者类型规则同一条：操作数是任何单位，结果永远是 count。
        "count_zero" | "count_true" => {
            let value = slots[0].value(context, name, 0)?;
            match (slots.len(), axis_expected(slots.get(1), context, name, 1)?) {
                (1, None) => {
                    require_array(context, name, value)?;
                    Ok(Inferred {
                        dim: UnitExpr::of(&Unit::from_name("count")),
                        rank: Rank::Scalar,
                        unit: Some(Unit::Count),
                        axes: Vec::new(),
                    })
                }
                (2, Some(axis)) => {
                    let reduced = axis_reduction(context, name, value, &axis)?;
                    Ok(Inferred {
                        dim: UnitExpr::of(&Unit::from_name("count")),
                        unit: Some(Unit::Count),
                        ..reduced
                    })
                }
                _ => Err(arity_error(context, name, 1, slots.len())),
            }
        }
        "sqrt" => {
            if slots.len() != 1 {
                return Err(arity_error(context, name, 1, slots.len()));
            }
            let value = slots[0].value(context, name, 0)?;
            Ok(Inferred {
                dim: normalize(&value.dim, subst).sqrt(),
                rank: value.rank,
                unit: None,
                axes: value.axes.clone(),
            })
        }
        "abs" => {
            if slots.len() != 1 {
                return Err(arity_error(context, name, 1, slots.len()));
            }
            Ok(slots[0].value(context, name, 0)?.clone())
        }
        "min" | "max" => match slots.len() {
            // 单数组参数：与 `sum` 同一类型规则的归约（数组 → 元素单位）。
            1 => full_reduction(context, name, slots[0].value(context, name, 0)?, subst),
            // 两个标量：逐点选择；第二参数是轴名则改为按轴归约（与 sum 同规则）。
            2 => {
                if let Some(axis) = axis_slot(slots, 1) {
                    let value = slots[0].value(context, name, 0)?;
                    return axis_reduction(context, name, value, &axis);
                }
                if slots.len() != 2 {
                    return Err(arity_error(context, name, 2, slots.len()));
                }
                let left = slots[0].value(context, name, 0)?;
                let right = slots[1].value(context, name, 1)?;
                for arg in [left, right] {
                    if arg.rank != Rank::Scalar {
                        return Err(FormulaError::new(
                            "unit",
                            usize::MAX,
                            format!(
                                "公式 `{context}` 的 `{name}` 需要两个标量，收到{}；秩不靠展平或重塑补齐",
                                arg.rank.label()
                            ),
                        ));
                    }
                }
                let values = [left.clone(), right.clone()];
                unify_skipping_literals(name, &values, &literals, subst, context)?;
                Ok(literal_aware_result(&values, &literals, subst))
            }
            got => Err(FormulaError::new(
                "arity",
                usize::MAX,
                format!("`{name}` 需要一个数组、两个标量或「数组 + 轴名」，收到 {got} 个参数"),
            )),
        },
        // clamp(x, low, high)：x 可以是任意秩；low / high 是标量边界，逐元素广播。
        // 这是熵类公式「clamp 下限是显式口径参数」写法的前提。
        "clamp" => {
            if slots.len() != 3 {
                return Err(arity_error(context, name, 3, slots.len()));
            }
            let value = slots[0].value(context, name, 0)?;
            let low = slots[1].value(context, name, 1)?;
            let high = slots[2].value(context, name, 2)?;
            for arg in [low, high] {
                if arg.rank != Rank::Scalar {
                    return Err(FormulaError::new(
                        "unit",
                        usize::MAX,
                        format!(
                            "公式 `{context}` 的 `{name}` 边界需要标量，收到{}；边界不是数组",
                            arg.rank.label()
                        ),
                    ));
                }
            }
            // 边界与操作数只统一**维度**（秩已单独要求为标量）；字面量边界不逼出单位。
            for (bound, literal) in [low, high].iter().zip([literals[1], literals[2]]) {
                if literal {
                    continue;
                }
                unify(
                    value,
                    &Inferred {
                        rank: value.rank,
                        axes: value.axes.clone(),
                        ..(*bound).clone()
                    },
                    subst,
                    &format!("公式 `{context}` 的 `{name}` 边界与操作数"),
                )?;
            }
            let mut result = value.clone();
            result.unit = nominal_of(value, subst);
            Ok(result)
        }
        "size" => {
            if slots.len() != 1 {
                return Err(arity_error(context, name, 1, slots.len()));
            }
            let value = slots[0].value(context, name, 0)?;
            require_array(context, name, value)?;
            Ok(Inferred {
                dim: UnitExpr::of(&Unit::from_name("count")),
                rank: Rank::Scalar,
                unit: Some(Unit::Count),
                axes: Vec::new(),
            })
        }
        // log / log1p / exp：无量纲闸。log(x) 自然对数；log(x, base) 换底，
        // base 必须是标量。结果与输入同形状、无量纲。
        "log" | "log1p" | "exp" => {
            let want_len = if name == "log" { 2 } else { 1 };
            if slots.is_empty() || slots.len() > want_len {
                return Err(FormulaError::new(
                    "arity",
                    usize::MAX,
                    format!(
                        "公式 `{context}` 调用 `{name}` 需要 1 个参数（`log` 可带标量底数，共 2 个），收到 {}",
                        slots.len()
                    ),
                ));
            }
            let value = slots[0].value(context, name, 0)?;
            require_dimensionless(context, name, value, subst)?;
            if name == "log" && slots.len() == 2 {
                let base = slots[1].value(context, name, 1)?;
                if base.rank != Rank::Scalar {
                    return Err(FormulaError::new(
                        "unit",
                        usize::MAX,
                        format!(
                            "公式 `{context}` 的 `log` 底数需要标量，收到{}",
                            base.rank.label()
                        ),
                    ));
                }
            }
            Ok(Inferred {
                dim: UnitExpr::one(),
                rank: value.rank,
                unit: None,
                axes: value.axes.clone(),
            })
        }
        // sin / cos：与 log / exp 同一条无量纲闸（三角函数的参量是弧度，无量纲）。
        // 结果与输入同形状、无量纲。区间 / AD 端没有这两个内核的规则，
        // 它们如实产出 `Unsupported`（缺后端），不在这里冒充可分析。
        "sin" | "cos" => {
            if slots.len() != 1 {
                return Err(arity_error(context, name, 1, slots.len()));
            }
            let value = slots[0].value(context, name, 0)?;
            require_dimensionless(context, name, value, subst)?;
            Ok(Inferred {
                dim: UnitExpr::one(),
                rank: value.rank,
                unit: None,
                axes: value.axes.clone(),
            })
        }
        // pow(base, exponent)：指数的**数值字面量**折进单位代数（`UnitExpr::pow`，
        // 精确有理指数）；指数不是数字字面量就没有可核对的维度，拒绝而不是猜。
        // `pow(x, 2)` 在 `x: count[]` 上给出 `count^2[]`。
        "pow" => {
            if slots.len() != 2 {
                return Err(arity_error(context, name, 2, slots.len()));
            }
            let base = slots[0].value(context, name, 0)?;
            let exponent = slots[1].value(context, name, 1)?;
            if exponent.rank != Rank::Scalar {
                return Err(FormulaError::new(
                    "unit",
                    usize::MAX,
                    format!(
                        "公式 `{context}` 的 `pow` 指数需要标量，收到{}",
                        exponent.rank.label()
                    ),
                ));
            }
            let Some(exponent_value) = ast_args.get(1).and_then(literal_number) else {
                return Err(FormulaError::new(
                    "unit",
                    usize::MAX,
                    format!(
                        "公式 `{context}` 的 `pow` 指数必须是数字字面量（如 2、0.5）；\
                         变量指数无法在类型层折进单位代数，不做约定式放行"
                    ),
                ));
            };
            if !exponent_value.is_finite() {
                return Err(FormulaError::new(
                    "value",
                    usize::MAX,
                    format!("`pow` 的指数 {exponent_value} 不是有限数"),
                ));
            }
            let factor = BigRational::from_float(exponent_value).ok_or_else(|| {
                FormulaError::new("value", usize::MAX, "指数无法写成精确有理数".to_string())
            })?;
            Ok(Inferred {
                dim: normalize(&base.dim, subst).pow(&factor),
                rank: base.rank,
                unit: None,
                axes: base.axes.clone(),
            })
        }
        // 张量代数族住 `check/kernels/linalg.rs`（逐字节搬走，臂体未改）。
        "softmax" | "log_softmax" | "norm" | "contract" | "matmul" | "gather"
        | "argmax" => linalg::linalg(name, slots, subst, context),
        // where(cond, a, b)：cond 是 flag（比较结果）或无量纲载荷（非零 = 真）；
        // a / b 统一单位与命名轴；结果取两者的类型。
        "where" => {
            if slots.len() != 3 {
                return Err(arity_error(context, name, 3, slots.len()));
            }
            let cond = slots[0].value(context, name, 0)?;
            let a = slots[1].value(context, name, 1)?;
            let b = slots[2].value(context, name, 2)?;
            let cond_dim = normalize(&cond.dim, subst);
            let cond_flag = cond.unit.as_ref().is_some_and(|unit| unit.as_str() == "flag");
            let cond_site = format!("公式 `{context}` 的 `where` 条件（必须 `flag` 或无量纲）");
            if cond_dim.is_unknown() {
                // 缺声明不冒充一致，也不拒绝：如实记未判定。
                subst.record(Finding::new(
                    cond_site,
                    cond_dim.label(),
                    "1",
                    Verdict::Unknown,
                ));
            } else if cond_flag || cond_dim.is_dimensionless() {
                subst.record(Finding::new(
                    cond_site,
                    cond_dim.label(),
                    "1",
                    Verdict::Consistent,
                ));
            } else if !cond_dim
                .variables()
                .iter()
                .any(|factor| UnitExpr::is_variable_name(factor))
            {
                subst.record(Finding::new(
                    cond_site,
                    cond_dim.label(),
                    "1",
                    Verdict::Inconsistent,
                ));
                return Err(FormulaError::new(
                    "unit",
                    usize::MAX,
                    format!(
                        "公式 `{context}` 的 `where` 条件需要 `flag` 或无量纲载荷，收到 `{}`",
                        cond.label()
                    ),
                ));
            }
            let merged_rank = a.rank.max(b.rank);
            let anchor = if a.rank.arity() >= b.rank.arity() { a } else { b };
            if cond.rank != Rank::Scalar && cond.rank != merged_rank && !named_subset(cond, anchor) {
                return Err(FormulaError::new(
                    "unit",
                    usize::MAX,
                    format!(
                        "公式 `{context}` 的 `where` 条件秩（{}）与分支秩（{}）不一致；条件必须与载荷同形或标量",
                        cond.rank.label(),
                        merged_rank.label()
                    ),
                ));
            }
            let values = [a.clone(), b.clone()];
            let pair_literals = [literals[1], literals[2]];
            unify_skipping_literals(name, &values, &pair_literals, subst, context)?;
            if a.rank == b.rank && !axes_compatible(&a.axes, &b.axes) {
                return Err(FormulaError::new(
                    "unit",
                    usize::MAX,
                    format!(
                        "公式 `{context}` 的 `where` 两个分支命名轴不一致（`{}` 与 `{}`）",
                        a.label(),
                        b.label()
                    ),
                ));
            }
            let mut result = literal_aware_result(&values, &pair_literals, subst);
            result.rank = merged_rank;
            result.axes = if a.rank.arity() >= b.rank.arity() {
                a.axes.clone()
            } else {
                b.axes.clone()
            };
            Ok(result)
        }
        _ => {
            let signature = lib.get(name).ok_or_else(|| {
                FormulaError::new(
                    "unknown_name",
                    usize::MAX,
                    format!("公式 `{context}` 调用了未定义的名字 `{name}`"),
                )
            })?;
            if signature.params.len() != slots.len() {
                return Err(FormulaError::new(
                    "arity",
                    usize::MAX,
                    format!(
                        "公式 `{context}` 调用 `{name}` 需要 {} 个参数，收到 {}",
                        signature.params.len(),
                        slots.len()
                    ),
                ));
            }
            let (params, ret) = instantiate(signature);
            for slot in slots {
                if let Slot::Axis(axis) = slot {
                    return Err(FormulaError::new(
                        "axis",
                        usize::MAX,
                        format!(
                            "公式 `{context}` 调用 `{name}` 不接受轴名实参 `{axis}`；轴名只属于归约 / 缩并内核",
                        ),
                    ));
                }
            }
            // 标量公式的数组提升：所有参数都是标量、而实参里有非标量时，
            // 整条调用按元素求值（标量实参广播，形状保持）。这是扩充：一条标量公式
            // 因此同时覆盖标量、`u[]` 与更高秩载荷。
            let lifted = params.iter().all(|param| param.rank == Rank::Scalar)
                && slots.iter().any(|slot| {
                    matches!(slot, Slot::Value(value, _) if value.rank != Rank::Scalar)
                });
            let lifted_rank = slots
                .iter()
                .filter_map(|slot| match slot {
                    Slot::Value(value, _) => Some(value.rank),
                    Slot::Axis(_) => None,
                })
                .max()
                .unwrap_or(Rank::Scalar);
            for (index, (want, slot)) in params.iter().zip(slots).enumerate() {
                let (got, literal) = match slot {
                    Slot::Value(got, literal) => (got.clone(), *literal),
                    Slot::Axis(_) => unreachable!("上面已拒绝轴名实参"),
                };
                if literal && want.rank == Rank::Scalar {
                    continue;
                }
                let got = if lifted {
                    Inferred {
                        rank: Rank::Scalar,
                        axes: Vec::new(),
                        ..got
                    }
                } else {
                    got
                };
                unify_argument(
                    want,
                    &got,
                    subst,
                    &format!("公式 `{context}` 调用 `{name}` 的第 {index} 个参数"),
                )?;
            }
            let rank = if lifted && ret.rank == Rank::Scalar {
                lifted_rank
            } else {
                ret.rank
            };
            Ok(Inferred {
                dim: normalize(&ret.dim, subst),
                rank,
                unit: nominal_of(&ret, subst),
                axes: if rank == ret.rank {
                    ret.axes.clone()
                } else {
                    vec![String::new(); rank.arity()]
                },
            })
        }
    }
}

/// 内核只接受某一秩时用它：报错同时给出需要的秩与实参的秩。
fn require_rank(context: &str, name: &str, want: Rank, got: &Inferred) -> Result<(), FormulaError> {
    if got.rank == want {
        return Ok(());
    }
    Err(FormulaError::new(
        "unit",
        usize::MAX,
        format!(
            "公式 `{context}` 的 `{name}` 需要{}，收到{}；秩不靠展平或重塑补齐",
            want.label(),
            got.rank.label()
        ),
    ))
}

fn literal_aware_result(args: &[Inferred], literals: &[bool], subst: &Subst) -> Inferred {
    let anchor = args
        .iter()
        .zip(literals)
        .find_map(|(arg, literal)| (!literal).then_some(arg))
        .unwrap_or(&args[0]);
    let mut result = anchor.clone();
    result.unit = nominal_of(anchor, subst);
    // 选择类内核（min / max / where）的结果可能是任一分支：只要有一个分支缺单位声明，
    // 结果的量纲就没有事实，不借另一个分支的单位冒充一致。
    if args
        .iter()
        .any(|arg| normalize(&arg.dim, subst).is_unknown())
    {
        result.dim = UnitExpr::unknown();
        result.unit = None;
    }
    result
}

fn unify_skipping_literals(
    name: &str,
    args: &[Inferred],
    literals: &[bool],
    subst: &mut Subst,
    context: &str,
) -> Result<(), FormulaError> {
    let mut anchor: Option<&Inferred> = None;
    for (arg, literal) in args.iter().zip(literals) {
        if *literal {
            continue;
        }
        match anchor {
            None => anchor = Some(arg),
            Some(first) => unify(
                first,
                arg,
                subst,
                &format!("公式 `{context}` 的 `{name}` 各参数"),
            )?,
        }
    }
    Ok(())
}
