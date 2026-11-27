//! 二元运算与秩/轴相容性规则（`+ - * / .*`、比较、取负的检查）。

use super::*;
use super::inference::*;

pub(super) fn binary(
    op: BinOp,
    left: &Inferred,
    right: &Inferred,
    subst: &mut Subst,
    context: &str,
) -> Result<Inferred, FormulaError> {
    let left_dim = normalize(&left.dim, subst);
    let right_dim = normalize(&right.dim, subst);
    let dim_product = left_dim.mul(&right_dim);
    let quotient = left_dim.div(&right_dim);
    match op {
        BinOp::Add | BinOp::Sub => {
            if left.rank == right.rank && !axes_compatible(&left.axes, &right.axes) {
                return Err(rank_error(
                    context,
                    op_label(op),
                    left,
                    right,
                    "两侧的命名轴不一致；同名轴才能逐元素相加",
                ));
            }
            unify(
                left,
                right,
                subst,
                &format!("公式 `{context}` 的 `{}` 两侧", op_label(op)),
            )?;
            let mut result = left.clone();
            result.unit = nominal_of(left, subst).or_else(|| nominal_of(right, subst));
            if left.rank == right.rank {
                result.axes = axes_merge(&left.axes, &right.axes);
            }
            // 缺声明会传染：一侧没声明单位，和 / 差的量纲就没有事实可言，
            // 不能借另一侧的量纲冒充「说得出结果」。判定已在 unify 里记为未判定。
            if left_dim.is_unknown() || right_dim.is_unknown() {
                result.dim = UnitExpr::unknown();
                result.unit = None;
            }
            Ok(result)
        }
        BinOp::Mul => {
            // `*` 是量纲相乘，不是矩阵乘法：两侧同时带形状就没有定义（逐元素请写 `.*`）。
            if left.rank != Rank::Scalar && right.rank != Rank::Scalar {
                return Err(rank_error(
                    context,
                    op_label(op),
                    left,
                    right,
                    "两侧都带形状时 `*` 没有定义；逐元素乘请写 `.*`",
                ));
            }
            Ok(Inferred {
                dim: dim_product,
                rank: left.rank.max(right.rank),
                unit: None,
                axes: if left.rank.arity() >= right.rank.arity() {
                    left.axes.clone()
                } else {
                    right.axes.clone()
                },
            })
        }
        BinOp::ElementMul => {
            // 逐元素乘要求同一秩（标量对两侧都一样，秩不同就必须展平或重塑）。
            if left.rank != right.rank {
                return Err(rank_error(context, op_label(op), left, right, "两侧必须同秩"));
            }
            if !axes_compatible(&left.axes, &right.axes) {
                return Err(rank_error(
                    context,
                    op_label(op),
                    left,
                    right,
                    "两侧的命名轴不一致",
                ));
            }
            Ok(Inferred {
                dim: dim_product,
                rank: left.rank,
                unit: None,
                axes: axes_merge(&left.axes, &right.axes),
            })
        }
        BinOp::Div => {
            let both_shaped = left.rank != Rank::Scalar && right.rank != Rank::Scalar;
            if both_shaped && left.rank != right.rank {
                // 跨秩只允许**按名字的广播**：分母轴全部命名、唯一匹配分子的轴，
                // 沿分子缺失的轴重复分母（`x / norm(x, feat)` 这类按轴归一化）。
                // 匿名轴不猜位置；其余跨秩组合维持「需要展平」的旧口径拒绝。
                if named_subset(right, left) {
                    return Ok(Inferred {
                        dim: quotient,
                        rank: left.rank,
                        unit: None,
                        axes: left.axes.clone(),
                    });
                }
                return Err(rank_error(
                    context,
                    op_label(op),
                    left,
                    right,
                    "逐元素除法两侧必须同秩；标量分母照常，跨秩只认全命名轴的按名字广播",
                ));
            }
            if both_shaped && !axes_compatible(&left.axes, &right.axes) {
                return Err(rank_error(
                    context,
                    op_label(op),
                    left,
                    right,
                    "两侧的命名轴不一致",
                ));
            }
            Ok(Inferred {
                dim: quotient,
                rank: left.rank.max(right.rank),
                unit: None,
                axes: if left.rank.arity() >= right.rank.arity() {
                    left.axes.clone()
                } else {
                    right.axes.clone()
                },
            })
        }
        BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne => {
            // 比较：两侧必须统一成同一单位**且**同一命名轴；一侧标量按广播参与。
            // 结果是单位标签 `flag` 的无量纲布尔载荷（0 / 1）。
            if left.rank != right.rank && left.rank != Rank::Scalar && right.rank != Rank::Scalar
            {
                return Err(rank_error(
                    context,
                    op_label(op),
                    left,
                    right,
                    "比较两侧必须同秩（或一侧是标量阈值）",
                ));
            }
            if left.rank == right.rank && !axes_compatible(&left.axes, &right.axes) {
                return Err(rank_error(
                    context,
                    op_label(op),
                    left,
                    right,
                    "比较两侧的命名轴不一致",
                ));
            }
            let merged_rank = left.rank.max(right.rank);
            let aligned_left = Inferred {
                rank: merged_rank,
                axes: if left.rank == merged_rank {
                    left.axes.clone()
                } else {
                    vec![String::new(); merged_rank.arity()]
                },
                ..left.clone()
            };
            let aligned_right = Inferred {
                rank: merged_rank,
                axes: if right.rank == merged_rank {
                    right.axes.clone()
                } else {
                    vec![String::new(); merged_rank.arity()]
                },
                ..right.clone()
            };
            unify(
                &aligned_left,
                &aligned_right,
                subst,
                &format!("公式 `{context}` 的比较 `{}` 两侧", op_label(op)),
            )?;
            let axes = if left.rank.arity() >= right.rank.arity() {
                &left.axes
            } else {
                &right.axes
            };
            let flag = Unit::from_name("flag");
            Ok(Inferred {
                dim: UnitExpr::of(&flag),
                rank: merged_rank,
                unit: Some(flag),
                axes: axes.clone(),
            })
        }
    }
}

pub(super) fn rank_error(
    context: &str,
    what: &str,
    left: &Inferred,
    right: &Inferred,
    why: &str,
) -> FormulaError {
    FormulaError::new(
        "unit",
        usize::MAX,
        format!(
            "公式 `{context}` 的 `{what}` 秩不成立（`{}` {} 与 `{}` {}）；{why}，\
             Atlas 不展平也不重塑",
            left.label(),
            left.rank.label(),
            right.label(),
            right.rank.label(),
        ),
    )
}

pub(super) fn op_label(op: BinOp) -> &'static str {
    match op {
        BinOp::Add => "+",
        BinOp::Sub => "-",
        BinOp::Mul => "*",
        BinOp::Div => "/",
        BinOp::ElementMul => ".*",
        BinOp::Lt => "<",
        BinOp::Le => "<=",
        BinOp::Gt => ">",
        BinOp::Ge => ">=",
        BinOp::Eq => "==",
        BinOp::Ne => "!=",
    }
}
