//! 通用张量形状数学：命名轴解析、按轴归约、按名字广播、缩并、索引 / 切片。
//!
//! 这里是内核对**任意秩**同一条实现的地方：`Scalar` / `Vector` / 匿名 `Matrix` 先
//! [`crate::Value::to_tensor`] 成匿名轴张量，形状数学完成后 [`crate::Value::demote`]
//! 降回旧形态——只要结果轴数 ≤ 2 且全部匿名，返回的仍是旧调用点认识的载荷。
//! 求和顺序口径：全体遍历按行主序（外层轴在前），与旧的逐元素实现逐位一致；
//! 按轴遍历沿该轴下标递增收集，切片取到的元素顺序与旧 `norm_rows` / `mean_axis0`
//! 的内层循环一致。

use crate::{Axis, FormulaError, Tensor, Value};

/// 行主序 stride（最外层轴 stride 最大）。
pub(crate) fn strides(shape: &[usize]) -> Vec<usize> {
    let mut out = vec![1usize; shape.len()];
    for index in (1..shape.len()).rev() {
        out[index - 1] = out[index].checked_mul(shape[index]).unwrap_or(usize::MAX);
    }
    out
}

/// 声明轴与元素数是否一致；不一致是载荷与声明矛盾，报错，不截断也不补齐。
pub(crate) fn check_tensor(tensor: &Tensor, what: &str) -> Result<(), FormulaError> {
    let Some(count) = tensor.element_count() else {
        return Err(shape_error(&format!("{what}的轴长度乘积溢出")));
    };
    if count != tensor.data.len() {
        return Err(shape_error(&format!(
            "{what}声明形状 {:?} 与元素数 {} 不一致",
            tensor.shape(),
            tensor.data.len()
        )));
    }
    Ok(())
}

fn shape_error(message: &str) -> FormulaError {
    FormulaError::new("value", usize::MAX, message.to_string())
}

fn axis_error(message: &str) -> FormulaError {
    FormulaError::new("axis", usize::MAX, message.to_string())
}

/// 值载荷入口检查：转成张量并核对声明。
pub(crate) fn as_tensor(value: &Value, what: &str) -> Result<Tensor, FormulaError> {
    let tensor = value.to_tensor();
    check_tensor(&tensor, what)?;
    Ok(tensor)
}

/// 按名字解析轴下标；匿名轴不参与名字查找。
pub(crate) fn resolve_axis(tensor: &Tensor, name: &str) -> Result<usize, FormulaError> {
    tensor
        .axes
        .iter()
        .position(|axis| axis.name.as_deref() == Some(name))
        .ok_or_else(|| {
            axis_error(&format!(
                "轴 `{name}` 在实参形状 {:?}（轴 {:?}）里没有对应的命名维度；\
                 匿名轴不靠位置猜测补名，缺名字就是缺类型信息",
                tensor.shape(),
                tensor
                    .axes
                    .iter()
                    .map(|axis| axis.name.clone().unwrap_or_default())
                    .collect::<Vec<_>>()
            ))
        })
}

/// 移除一条轴后的轴声明。
pub(crate) fn axes_without(tensor: &Tensor, axis: usize) -> Vec<Axis> {
    tensor
        .axes
        .iter()
        .enumerate()
        .filter(|(index, _)| *index != axis)
        .map(|(_, axis)| axis.clone())
        .collect()
}

/// 沿一条轴收集第 `outer` 个外部位置的元素（下标沿轴递增，顺序稳定）。
fn slice_along(tensor: &Tensor, axis: usize, outer: usize) -> Vec<f64> {
    // outer 是「去掉 axis 后」的线性序号；换算回原坐标 = 把 outer 的 odometer
    // 按 axis 位置插入 0，再沿轴逐格前进。
    let mut coords = decode(outer, &tensor.axes, axis);
    let mut out = Vec::with_capacity(tensor.axes[axis].len);
    let base_axis = coords[axis];
    for k in 0..tensor.axes[axis].len {
        coords[axis] = base_axis + k;
        out.push(tensor.data[encode(&coords, &tensor.axes)]);
    }
    out
}

/// 把「去掉 axis 后的线性序号」展开成原坐标（axis 位置填 0）。
/// 线性序号按剩余轴的行主序排列（最后一条剩余轴变化最快）。
fn decode(linear: usize, axes: &[Axis], axis: usize) -> Vec<usize> {
    let mut coords = vec![0usize; axes.len()];
    let mut remaining = linear;
    for target in (0..axes.len()).filter(|index| *index != axis).rev() {
        let len = axes[target].len.max(1);
        coords[target] = remaining % len;
        remaining /= len;
    }
    coords
}

/// 坐标 → 行主序线性下标。
fn encode(coords: &[usize], axes: &[Axis]) -> usize {
    let mut index = 0usize;
    let mut stride = 1usize;
    for (coord, axis) in coords.iter().zip(axes).rev() {
        index += coord * stride;
        stride *= axis.len.max(1);
    }
    index
}

/// 按轴归约：对每个外部位置调用 `fold`（收到沿轴顺序排列的元素），产出去掉该轴的张量。
pub(crate) fn reduce_axis<F>(tensor: &Tensor, axis: usize, mut fold: F) -> Result<Tensor, FormulaError>
where
    F: FnMut(&[f64]) -> Result<f64, FormulaError>,
{
    let rest_count: usize = tensor
        .axes
        .iter()
        .enumerate()
        .filter(|(index, _)| *index != axis)
        .map(|(_, a)| a.len)
        .product();
    let mut data = Vec::with_capacity(rest_count);
    for outer in 0..rest_count {
        let values = slice_along(tensor, axis, outer);
        data.push(fold(&values)?);
    }
    Ok(Tensor {
        axes: axes_without(tensor, axis),
        data,
    })
}

/// 按轴映射：对每个外部位置的切片调用 `map`（返回同长度数组），产出**保持形状**的张量。
pub(crate) fn map_axis<F>(tensor: &Tensor, axis: usize, mut map: F) -> Result<Tensor, FormulaError>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, FormulaError>,
{
    let rest_count: usize = tensor
        .axes
        .iter()
        .enumerate()
        .filter(|(index, _)| *index != axis)
        .map(|(_, a)| a.len)
        .product();
    let mut data = vec![0.0f64; tensor.data.len()];
    for outer in 0..rest_count {
        let values = slice_along(tensor, axis, outer);
        let mapped = map(&values)?;
        if mapped.len() != values.len() {
            return Err(shape_error("按轴映射改变了轴长度；这不是该内核的语义"));
        }
        let mut coords = decode(outer, &tensor.axes, axis);
        let base_axis = coords[axis];
        for (k, item) in mapped.into_iter().enumerate() {
            coords[axis] = base_axis + k;
            data[encode(&coords, &tensor.axes)] = item;
        }
    }
    Ok(Tensor {
        axes: tensor.axes.clone(),
        data,
    })
}

/// 轴是否全部命名且名字互不相同（名字广播的前提）。
fn all_named_unique(axes: &[Axis]) -> bool {
    let mut names: Vec<&str> = Vec::new();
    axes.iter().all(|axis| match &axis.name {
        Some(name) if names.contains(&name.as_str()) => false,
        Some(name) => {
            names.push(name);
            true
        }
        None => false,
    })
}

/// 把小操作数按**名字**扩充到大操作数的轴布局上（沿缺失轴重复，不是展平也不是重塑：
/// 只有当小侧的轴全部命名、名字互不相同且唯一匹配大侧时才成立）。
pub(crate) fn expand_to(tensor: &Tensor, target_axes: &[Axis]) -> Result<Tensor, FormulaError> {
    if tensor.axes.len() == target_axes.len()
        && tensor
            .axes
            .iter()
            .zip(target_axes)
            .all(|(mine, want)| mine.len == want.len && names_agree(mine, want))
    {
        return Ok(tensor.clone());
    }
    if tensor.axes.is_empty() {
        let value = tensor
            .data
            .first()
            .copied()
            .ok_or_else(|| shape_error("零轴张量没有元素可广播"))?;
        let total: usize = target_axes.iter().map(|axis| axis.len).product();
        return Ok(Tensor {
            axes: target_axes.to_vec(),
            data: vec![value; total],
        });
    }
    if !all_named_unique(&tensor.axes) {
        return Err(shape_error(&format!(
            "逐元素运算的两侧形状不同（{:?} 与 {:?}）；只有全命名且不重名的轴才能按名字扩充，\
             Atlas 不展平也不重塑",
            tensor.shape(),
            target_axes
                .iter()
                .map(|axis| axis.len)
                .collect::<Vec<_>>()
        )));
    }
    let mut slots = Vec::with_capacity(tensor.axes.len());
    for axis in &tensor.axes {
        let position = target_axes
            .iter()
            .position(|want| want.name == axis.name)
            .ok_or_else(|| {
                shape_error(&format!(
                    "轴 `{}` 在大侧没有同名维度；不猜位置",
                    axis.name.clone().unwrap_or_default()
                ))
            })?;
        if target_axes[position].len != axis.len {
            return Err(shape_error(&format!(
                "轴 `{}` 在两侧长度不同（{} 与 {}）；按名字扩充只重复缺失的轴，不改轴长",
                axis.name.clone().unwrap_or_default(),
                axis.len,
                target_axes[position].len
            )));
        }
        if tensor.axes.len() == target_axes.len() {
            return Err(shape_error(
                "两侧轴数相同但布局不同；按名字扩充要求小侧确有缺失的轴，Atlas 不重塑",
            ));
        }
        slots.push(position);
    }
    let total: usize = target_axes.iter().map(|axis| axis.len).product();
    let small_stride = strides(&tensor.shape());
    let mut data = Vec::with_capacity(total);
    let mut coords = vec![0usize; target_axes.len()];
    for _linear in 0..total {
        let mut index = 0usize;
        for (slot, position) in slots.iter().enumerate() {
            index += coords[*position] * small_stride[slot];
        }
        data.push(tensor.data[index]);
        for position in (0..target_axes.len()).rev() {
            coords[position] += 1;
            if coords[position] < target_axes[position].len {
                break;
            }
            coords[position] = 0;
        }
    }
    Ok(Tensor {
        axes: target_axes.to_vec(),
        data,
    })
}

fn names_agree(mine: &Axis, want: &Axis) -> bool {
    mine.name.is_none() || want.name.is_none() || mine.name == want.name
}

/// 合并两侧的轴布局为同一目标：同秩逐槽核对（长度必须一致、名字不得冲突）；
/// 跨秩时大侧定义布局，小侧由 `expand_to` 核对是否可按名字扩充。
fn merge_axes(left: &Tensor, right: &Tensor) -> Result<Vec<Axis>, FormulaError> {
    if left.axes.len() == right.axes.len() {
        let mut out = Vec::with_capacity(left.axes.len());
        for (mine, other) in left.axes.iter().zip(&right.axes) {
            if mine.len != other.len {
                return Err(shape_error(&format!(
                    "逐元素运算的两侧形状不同（{:?} 与 {:?}）；Atlas 不展平也不重塑",
                    left.shape(),
                    right.shape()
                )));
            }
            if mine.name.is_some() && other.name.is_some() && mine.name != other.name {
                return Err(shape_error(
                    "逐元素运算的两侧命名轴冲突；只有同名轴才是同一条维度，不猜位置",
                ));
            }
            out.push(Axis {
                name: mine.name.clone().or_else(|| other.name.clone()),
                len: mine.len,
            });
        }
        return Ok(out);
    }
    Ok(if left.axes.len() > right.axes.len() {
        left.axes.clone()
    } else {
        right.axes.clone()
    })
}

/// 逐元素二元运算：先把两侧并入同一目标布局（标量广播、同形直算、其余按名字扩充），
/// 再按**左操作数在前**的顺序逐点求值——顺序对 `-` / `/` 这类非交换运算是语义的一部分。
pub(crate) fn elementwise2<F>(left: &Tensor, right: &Tensor, mut op: F) -> Result<Tensor, FormulaError>
where
    F: FnMut(f64, f64) -> Result<f64, FormulaError>,
{
    let target = merge_axes(left, right)?;
    let a = expand_to(left, &target)?;
    let b = expand_to(right, &target)?;
    let mut data = Vec::with_capacity(b.data.len());
    for index in 0..b.data.len() {
        data.push(op(a.data[index], b.data[index])?);
    }
    Ok(Tensor { axes: target, data })
}

/// 索引：沿一条轴取单点，移除该轴。越界报错，不钳位。
pub(crate) fn index_at(tensor: &Tensor, axis: usize, at: usize) -> Result<Tensor, FormulaError> {
    if at >= tensor.axes[axis].len {
        return Err(FormulaError::new(
            "value",
            usize::MAX,
            format!(
                "索引 {at} 越出轴 {:?}（长度 {}）的范围；越界是错误，不钳位",
                tensor.axes[axis].name.clone().unwrap_or_default(),
                tensor.axes[axis].len
            ),
        ));
    }
    let rest_count: usize = tensor
        .axes
        .iter()
        .enumerate()
        .filter(|(index, _)| *index != axis)
        .map(|(_, a)| a.len)
        .product();
    let mut data = Vec::with_capacity(rest_count);
    for outer in 0..rest_count {
        let mut coords = decode(outer, &tensor.axes, axis);
        coords[axis] = at;
        data.push(tensor.data[encode(&coords, &tensor.axes)]);
    }
    Ok(Tensor {
        axes: axes_without(tensor, axis),
        data,
    })
}

/// 切片：沿一条轴取 `[lo, hi)`，保留该轴（长度 `hi - lo`）。越界报错，不钳位。
/// 结果保持行主序：按原始线性顺序过滤，绝不重排（`x[:]` 恒等）。
pub(crate) fn slice_range(
    tensor: &Tensor,
    axis: usize,
    lo: usize,
    hi: usize,
) -> Result<Tensor, FormulaError> {
    let len = tensor.axes[axis].len;
    if lo > hi || hi > len {
        return Err(FormulaError::new(
            "value",
            usize::MAX,
            format!(
                "切片 [{lo}:{hi}) 越出轴长度 {len} 或区间为空向；越界是错误，不钳位",
            ),
        ));
    }
    let mut data = Vec::with_capacity(tensor.data.len() * (hi - lo) / len.max(1));
    let mut coords = vec![0usize; tensor.axes.len()];
    for item in &tensor.data {
        if lo <= coords[axis] && coords[axis] < hi {
            data.push(*item);
        }
        for position in (0..tensor.axes.len()).rev() {
            coords[position] += 1;
            if coords[position] < tensor.axes[position].len {
                break;
            }
            coords[position] = 0;
        }
    }
    let mut axes = tensor.axes.clone();
    axes[axis].len = hi - lo;
    Ok(Tensor { axes, data })
}

/// 命名轴缩并（einsum-lite）：`sum over 共享轴 of x .* y`。
/// 结果轴 = x 去掉该轴 ++ y 去掉该轴；共享轴长度不一致是错误，绝不广播。
pub(crate) fn contract(x: &Tensor, y: &Tensor, axis_x: usize, axis_y: usize) -> Result<Tensor, FormulaError> {
    let k = x.axes[axis_x].len;
    if y.axes[axis_y].len != k {
        return Err(shape_error(&format!(
            "缩并的共享轴长度不一致：{} 与 {}；Atlas 不广播也不补零",
            k,
            y.axes[axis_y].len
        )));
    }
    let mut axes = axes_without(x, axis_x);
    axes.extend(axes_without(y, axis_y));
    let count_x: usize = axes_without(x, axis_x).iter().map(|axis| axis.len).product();
    let count_y: usize = axes_without(y, axis_y).iter().map(|axis| axis.len).product();
    let mut data = Vec::with_capacity(count_x * count_y);
    for i in 0..count_x {
        let mut coords = decode(i, &x.axes, axis_x);
        let base_x = coords[axis_x];
        for j in 0..count_y {
            let mut coords_y = decode(j, &y.axes, axis_y);
            let base_y = coords_y[axis_y];
            let mut acc = 0.0f64;
            for value_k in 0..k {
                coords[axis_x] = base_x + value_k;
                coords_y[axis_y] = base_y + value_k;
                acc += x.data[encode(&coords, &x.axes)] * y.data[encode(&coords_y, &y.axes)];
            }
            data.push(acc);
        }
    }
    Ok(Tensor { axes, data })
}

/// `gather(x, idx, axis)`：`idx` 的轴布局 = `x` 去掉 `axis`；越界 / 非整数是错误。
pub(crate) fn gather(x: &Tensor, idx: &Tensor, axis: usize) -> Result<Tensor, FormulaError> {
    let rest_shape: Vec<usize> = axes_without(x, axis).iter().map(|axis| axis.len).collect();
    if idx.axes.len() != rest_shape.len() || idx.shape() != rest_shape {
        return Err(shape_error(&format!(
            "gather 的索引载荷形状 {:?} 与被gather轴之外的布局 {:?} 不一致；不重塑",
            idx.shape(),
            rest_shape
        )));
    }
    let len = x.axes[axis].len;
    let mut data = Vec::with_capacity(idx.data.len());
    for (outer, raw) in idx.data.iter().enumerate() {
        if !raw.is_finite() || raw.fract() != 0.0 || *raw < 0.0 {
            return Err(FormulaError::new(
                "value",
                usize::MAX,
                format!("索引 {raw} 不是整数位置；索引载荷必须是整数"),
            ));
        }
        let at = *raw as usize;
        if at >= len {
            return Err(FormulaError::new(
                "value",
                usize::MAX,
                format!("索引 {at} 越出轴长度 {len} 的范围；越界是错误，不钳位"),
            ));
        }
        let mut coords = decode(outer, &x.axes, axis);
        coords[axis] = at;
        data.push(x.data[encode(&coords, &x.axes)]);
    }
    Ok(Tensor {
        axes: idx.axes.clone(),
        data,
    })
}
