//! 查询行在保留右奇异向量补空间上的残差（行空间残差内核）。

use super::super::*;

/// Project query rows onto the complement of the retained right singular vectors.
pub(super) fn row_span_residual(args: &[EvalArg]) -> Result<Value, FormulaError> {
    let name = "row_span_residual";
    if args.len() != 3 {
        return Err(arity_error(name, 3, args.len()));
    }
    let span_value = args[0].value(name, 0)?;
    let query_value = args[1].value(name, 1)?;
    let span = tensor::as_tensor(span_value, name)?;
    let queries = tensor::as_tensor(query_value, name)?;
    if span.axes.len() != 2 {
        return Err(type_error(name, "矩阵", span_value));
    }
    if queries.axes.len() != 2 {
        return Err(type_error(name, "矩阵", query_value));
    }
    let width = span.axes[1].len;
    if width != queries.axes[1].len {
        return Err(FormulaError::new("value", usize::MAX, "row_span_residual 的特征轴长度不同"));
    }
    let cutoff = match args[2].value(name, 2)? {
        Value::Scalar(value) if value.is_finite() && *value >= 0.0 => *value,
        value => return Err(type_error(name, "有限的非负标量阈值", value)),
    };
    let svd = atlas_nla_core::svd::svd_vectors(&span.data, span.axes[0].len, width)
        .map_err(|error| FormulaError::new("value", usize::MAX, format!("{name}：{error}")))?;
    let stride = svd.values.len();
    let threshold = cutoff * svd.values[0];
    let rank = svd.values.iter().take_while(|&&value| value > threshold).count();
    let mut data = queries.data.clone();
    for (query, remainder) in queries.data.chunks_exact(width).zip(data.chunks_exact_mut(width)) {
        for column in 0..rank {
            let direction = svd.right.chunks_exact(stride).map(|row| row[column]);
            let coefficient: f64 = query.iter().zip(direction.clone()).map(|(x, v)| x * v).sum();
            for (out, v) in remainder.iter_mut().zip(direction) {
                *out -= coefficient * v;
            }
        }
    }
    Ok(Value::demote(finite_tensor(Tensor::new(queries.axes, data))?))
}

