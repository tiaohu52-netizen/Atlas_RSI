//! 张量代数内核的类型规则（`check/kernels.rs` 中 `softmax` / `norm` / `contract` /
//! `matmul` / `gather` / `argmax` 这一族）：形状由秩与命名轴决定，单位是输入单位的代数组合。

use super::*;

pub(super) fn linalg(
    name: &str,
    slots: &[Slot],
    subst: &mut Subst,
    context: &str,
) -> Result<Inferred, FormulaError> {
    match name {
        // softmax / log_softmax：log-sum-exp 写法保持完整形状（分母沿轴归一）；
        // 输入必须无量纲，结果也是无量纲（概率 / 对数概率）。
        "softmax" | "log_softmax" => {
            if slots.is_empty() || slots.len() > 2 {
                return Err(FormulaError::new(
                    "arity",
                    usize::MAX,
                    format!(
                        "公式 `{context}` 的 `{name}` 需要 1 个数组（可选轴名），收到 {}",
                        slots.len()
                    ),
                ));
            }
            let value = slots[0].value(context, name, 0)?;
            require_dimensionless(context, name, value, subst)?;
            require_array(context, name, value)?;
            if let Some(axis) = axis_expected(slots.get(1), context, name, 1)? {
                require_axis_position(context, name, value, &axis)?;
            }
            Ok(Inferred {
                dim: UnitExpr::one(),
                rank: value.rank,
                unit: None,
                axes: value.axes.clone(),
            })
        }
        // norm(x)：全体 L2 → 标量；norm(x, axis)：沿命名轴的 L2 → 去掉那条轴。
        "norm" => match slots.len() {
            1 => {
                let value = slots[0].value(context, name, 0)?;
                require_array(context, name, value)?;
                Ok(Inferred {
                    dim: value.dim.clone(),
                    rank: Rank::Scalar,
                    unit: nominal_of(value, subst),
                    axes: Vec::new(),
                })
            }
            2 => {
                let value = slots[0].value(context, name, 0)?;
                let axis = axis_expected(slots.get(1), context, name, 1)?;
                match axis {
                    Some(axis) => axis_reduction(context, name, value, &axis),
                    None => Err(FormulaError::new(
                        "axis",
                        usize::MAX,
                        format!(
                            "公式 `{context}` 的 `norm` 第 1 参数需要轴名；\
                             全体 L2 请写 `norm(x)`"
                        ),
                    )),
                }
            }
            got => Err(arity_error(context, name, 1, got)),
        },
        // contract(x, y, axis)：命名轴缩并（einsum-lite）。共享轴必须**两侧都命名同名**；
        // 结果轴 = x 去轴 ++ y 去轴；单位是乘积。长度一致是运行时事实（不广播）。
        "contract" => {
            if slots.len() != 3 {
                return Err(arity_error(context, name, 3, slots.len()));
            }
            let left = slots[0].value(context, name, 0)?;
            let right = slots[1].value(context, name, 1)?;
            require_array(context, name, left)?;
            require_array(context, name, right)?;
            let axis = axis_expected(slots.get(2), context, name, 2)?.ok_or_else(|| {
                FormulaError::new(
                    "axis",
                    usize::MAX,
                    format!("公式 `{context}` 的 `contract` 第 2 参数必须是两侧共享的轴名"),
                )
            })?;
            let position_left = require_axis_position(context, name, left, &axis)?;
            let position_right = require_axis_position(context, name, right, &axis)?;
            let reduced_left = left.without_axis(position_left);
            let reduced_right = right.without_axis(position_right);
            let mut axes = reduced_left.axes;
            axes.extend(reduced_right.axes);
            Ok(Inferred {
                dim: normalize(&left.dim, subst).mul(&normalize(&right.dim, subst)),
                rank: Rank::from_arity(axes.len()).unwrap_or(Rank::Scalar),
                unit: None,
                axes,
            })
        }
        // matmul(x, y)：x 的最后一条轴与 y 的第一条轴配对求和（匿名秩 2 的矩阵乘是
        // 它的特例；命名轴场景请显式用 contract）。长度一致在运行时核对。
        "matmul" => {
            if slots.len() != 2 {
                return Err(arity_error(context, name, 2, slots.len()));
            }
            let left = slots[0].value(context, name, 0)?;
            let right = slots[1].value(context, name, 1)?;
            require_array(context, name, left)?;
            require_array(context, name, right)?;
            let reduced_left = left.without_axis(left.rank.arity() - 1);
            let reduced_right = right.without_axis(0);
            let mut axes = reduced_left.axes;
            axes.extend(reduced_right.axes);
            Ok(Inferred {
                dim: normalize(&left.dim, subst).mul(&normalize(&right.dim, subst)),
                rank: Rank::from_arity(axes.len()).unwrap_or(Rank::Scalar),
                unit: None,
                axes,
            })
        }
        // gather(x, idx, axis)：沿命名轴取值；idx 必须是 `index` 单位、布局 = x 去掉该轴。
        // 结果保持 x 的单位与其余轴（按声明顺序）。
        "gather" => {
            if slots.len() != 3 {
                return Err(arity_error(context, name, 3, slots.len()));
            }
            let value = slots[0].value(context, name, 0)?;
            let index = slots[1].value(context, name, 1)?;
            require_array(context, name, value)?;
            let axis = axis_expected(slots.get(2), context, name, 2)?.ok_or_else(|| {
                FormulaError::new(
                    "axis",
                    usize::MAX,
                    format!("公式 `{context}` 的 `gather` 第 2 参数必须是轴名"),
                )
            })?;
            let position = require_axis_position(context, name, value, &axis)?;
            require_index_unit(context, name, index, subst)?;
            Ok(value.without_axis(position))
        }
        // argmax(x, axis)：沿命名轴取 argmax → `index` 单位载荷；并列取最小下标。
        "argmax" => {
            if slots.len() != 2 {
                return Err(arity_error(context, name, 2, slots.len()));
            }
            let value = slots[0].value(context, name, 0)?;
            require_array(context, name, value)?;
            let axis = axis_expected(slots.get(1), context, name, 1)?.ok_or_else(|| {
                FormulaError::new(
                    "axis",
                    usize::MAX,
                    format!("公式 `{context}` 的 `argmax` 第 1 参数必须是轴名"),
                )
            })?;
            let position = require_axis_position(context, name, value, &axis)?;
            let index = Unit::from_name("index");
            Ok(Inferred {
                dim: UnitExpr::of(&index),
                unit: Some(index),
                ..value.without_axis(position)
            })
        }
        other => unreachable!("`linalg` 只接张量代数原语，收到 `{other}`"),
    }
}
