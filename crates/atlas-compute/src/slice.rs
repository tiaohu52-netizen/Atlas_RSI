//! 切片代数：把「参数 / 向量空间」从清单变成可读数（AUDIT_20261024 §9.1/§9.5）。
//!
//! 逐算子的数学定义与返回单位由公式库承载（`atlas-formula/formulas/slice.atlas`），
//! 本模块只保留与单位无关的形状工具（`flatten` / `rebuild`）：给定操作数就能算出
//! 确定的值，不需要 matched null、不需要经验常数。任何「有效秩 > k」「能量占比 > x」
//! 这类判断都必须先在图上带出参照与 null band，才能进 L3——所以本模块不提供带阈值的 rank。
//!
//! 下表是这些算子在 wire 上的名字（公式名加 `atlas.` 前缀）与单位口径：
//!
//! | op | 操作数 | 输出单位 |
//! |---|---|---|
//! | `atlas.slice_diff` | 两个同形同单位数组 | 同单位（逐元素差） |
//! | `atlas.slice_norm` | 一个数组 | 同单位（Euclid 范数） |
//! | `atlas.slice_dot` | 两个数组（可不同单位） | `u*v`（单位乘积） |
//! | `atlas.slice_cos` | 两个同单位数组 | `cosine`（夹角，无量纲） |
//! | `atlas.slice_proj` | 一个向量 + 一个同单位的**方向** | 同单位（沿方向的投影） |
//! | `atlas.slice_align` | 两个同形同单位数组 | `ratio`（正交对齐的相对残差上界） |
//! | `atlas.slice_affordance` | 形式读数 + 任务需求（两个标量） | `share`（饱和份额） |
//!
//! 单位由算子声明 / 公式签名承载，这里不重复维护单位表：点积的返回单位就是两个
//! 操作数单位的乘积（`slice_dot<u,v> -> u*v`），想比较方向就用 `slice_cos`。

/// 解析成扁平数值与形状；非矩形 / 非数值返回 `None`。
///
/// 只接受数字与**矩形**数字嵌套数组：锯齿数组没有确定的范数与点积语义，
/// 与其猜一个，不如报错让调用方修正。
pub(crate) fn flatten(value: &serde_json::Value) -> Option<(Vec<f64>, Vec<usize>)> {
    let mut values = Vec::new();
    let mut shape = Vec::new();
    collect(value, &mut values, &mut shape, 0)?;
    Some((values, shape))
}

fn collect(
    value: &serde_json::Value,
    values: &mut Vec<f64>,
    shape: &mut Vec<usize>,
    depth: usize,
) -> Option<()> {
    match value {
        serde_json::Value::Number(number) => {
            values.push(number.as_f64()?);
            Some(())
        }
        serde_json::Value::Array(items) => {
            if shape.len() == depth {
                shape.push(items.len());
            } else if shape[depth] != items.len() {
                return None;
            }
            for item in items {
                collect(item, values, shape, depth + 1)?;
            }
            Some(())
        }
        _ => None,
    }
}

/// 把扁平数值按形状还原成 JSON；形状与数量对不上、或含非有限数时返回 `None`。
pub(crate) fn rebuild(shape: &[usize], values: &[f64]) -> Option<serde_json::Value> {
    let mut cursor = 0usize;
    let value = build_level(shape, values, 0, &mut cursor)?;
    (cursor == values.len()).then_some(value)
}

fn build_level(
    shape: &[usize],
    values: &[f64],
    depth: usize,
    cursor: &mut usize,
) -> Option<serde_json::Value> {
    if depth == shape.len() {
        let value = *values.get(*cursor)?;
        *cursor += 1;
        return serde_json::Number::from_f64(value).map(serde_json::Value::Number);
    }
    let mut items = Vec::with_capacity(shape[depth]);
    for _ in 0..shape[depth] {
        items.push(build_level(shape, values, depth + 1, cursor)?);
    }
    Some(serde_json::Value::Array(items))
}

#[cfg(test)]
mod tests;
