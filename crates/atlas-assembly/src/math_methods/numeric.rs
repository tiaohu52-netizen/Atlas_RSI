//! JSON/atlas-formula value transport only. The formula library owns all arithmetic.

use super::MathArgument;
use atlas_formula::{Axis, Tensor, Value as Number};
use serde_json::Value;
use std::collections::BTreeMap;

/// The schema + field address defines raw domain operands. Canonical `value` operands also
/// have a self-described identity. Do not silently cast one such operand to another.
pub(super) fn select(
    object: &Value, arg: &MathArgument, subject: &Value, context: &BTreeMap<String, Value>,
) -> Result<Number, String> {
    let mut at = object;
    let mut canonical = None;
    let mut prefix_shape = Vec::new();
    for token in arg.pointer.split('/').skip(1) {
        if canonical.is_some() {
            prefix_shape.push(at.as_array().ok_or("canonical numeric /value must not contain an object")?.len());
        } else if token == "value" && at.is_object() {
            canonical = Some(at);
        }
        // serde_json applies RFC 6901 escaping and array-index rules (e.g. rejects `01`).
        at = at.pointer(&format!("/{token}")).ok_or_else(|| format!("missing numeric pointer `{}`", arg.pointer))?;
    }
    let expected_shape = match canonical {
        Some(parent) => {
            if parent.get("subject").is_some_and(|upstream| upstream != subject) {
                return Err("physical subject differs from the selected upstream value".into());
            }
            if let Some(upstream) = parent.get("context") {
                for (key, value) in upstream.as_object().ok_or("expected a named upstream context")? {
                    if context.get(key) != Some(value) {
                        return Err(format!("upstream physical context `{key}` is missing or different in this binding"));
                    }
                }
            }
            check_identity(parent, &prefix_shape, arg)?
        }
        None => None,
    };
    let mut lengths: Vec<Option<usize>> = vec![None; arg.rank];
    let mut data = Vec::new();
    read_numbers(at, &mut lengths, &mut data)?;
    let shape: Vec<usize> = lengths.into_iter().enumerate().map(|(i, actual)| {
        let declared = expected_shape.as_ref().map(|s| s[i]);
        match (actual, declared) {
            (Some(a), Some(b)) if a != b => Err(format!("axis {i} has length {a}, declared {b}")),
            (Some(a), _) | (None, Some(a)) => Ok(a),
            (None, None) => Err(format!("axis {i} length unknown behind an empty axis; supply explicit shape")),
        }
    }).collect::<Result<_, _>>()?;
    if shape.is_empty() { return Ok(Number::Scalar(data[0])); }
    let axes = arg.axes.iter().zip(shape).map(|(name, len)| {
        if name.is_empty() { Axis::anonymous(len) } else { Axis::named(name, len) }
    }).collect();
    let tensor = Tensor::new(axes, data);
    if tensor.element_count() != Some(tensor.data.len()) { return Err("shape and element count disagree".into()); }
    Ok(Number::Tensor(tensor))
}

fn check_identity(parent: &Value, prefix_shape: &[usize], arg: &MathArgument) -> Result<Option<Vec<usize>>, String> {
    let consumed = prefix_shape.len();
    for (key, expected) in [("quantity", &arg.quantity), ("estimator", &arg.estimator), ("unit", &arg.unit)] {
        if parent.get(key).and_then(Value::as_str) != Some(expected.as_str()) {
            return Err(format!("/value {key} must be `{expected}`, got {}; no implicit substitution", parent.get(key).unwrap_or(&Value::Null)));
        }
    }
    let axes = parent.get("axes").and_then(Value::as_array).ok_or("/value requires sibling axes")?;
    if axes.len().checked_sub(consumed) != Some(arg.rank) || axes.iter().any(|a| !a.is_string())
        || axes[consumed..].iter().zip(&arg.axes).any(|(a, b)| a.as_str() != Some(b.as_str())) {
        return Err(format!("/value axes after {consumed} explicit indices do not match {:?}", arg.axes));
    }
    if let Some(rank) = parent.get("rank") {
        if rank.as_u64() != Some(axes.len() as u64) { return Err("/value rank contradicts axes".into()); }
    }
    let Some(shape) = parent.get("shape") else { return Ok(None); };
    let shape = shape.as_array().ok_or("/value shape must be an array of axis lengths")?;
    if shape.len() != axes.len() { return Err("/value shape contradicts axes".into()); }
    let shape = shape.iter().map(|n| n.as_u64().and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| "invalid /value shape extent".to_string())).collect::<Result<Vec<_>, _>>()?;
    if !shape.starts_with(prefix_shape) {
        return Err(format!("/value shape {shape:?} contradicts indexed extents {prefix_shape:?}"));
    }
    Ok(Some(shape[consumed..].to_vec()))
}

/// Enforce the declared rank during descent, including an explicit rectangularity check.
fn read_numbers(value: &Value, lengths: &mut [Option<usize>], data: &mut Vec<f64>) -> Result<(), String> {
    match lengths.split_first_mut() {
        None => {
            let number = value.as_f64().filter(|x| x.is_finite()).ok_or("expected finite scalar at declared depth")?;
            data.push(number);
        }
        Some((length, inner)) => {
            let items = value.as_array().ok_or("expected numeric array at declared depth; no flattening or reshaping")?;
            if length.is_some_and(|len| len != items.len()) { return Err("ragged numeric array".into()); }
            *length = Some(items.len());
            for item in items { read_numbers(item, inner, data)?; }
        }
    }
    Ok(())
}

pub(super) fn encode(value: &Number, axes: &[String]) -> Result<(Vec<usize>, Value), String> {
    let (actual_axes, shape) = value.shape();
    if actual_axes.len() != axes.len() || actual_axes.iter().zip(axes).any(|(axis, expected)| {
        axis.name.as_deref().unwrap_or("") != expected.as_str()
    }) { return Err(format!("formula result axes {actual_axes:?} do not match declared axes {axes:?}")); }
    let elements = value.elements();
    if shape.iter().try_fold(1usize, |n, &len| n.checked_mul(len)) != Some(elements.len()) {
        return Err("formula result shape and element count disagree".into());
    }
    fn nest(shape: &[usize], data: &mut std::slice::Iter<'_, f64>) -> Result<Value, String> {
        match shape.split_first() {
            Some((&len, rest)) => (0..len).map(|_| nest(rest, data)).collect::<Result<Vec<_>, _>>().map(Value::Array),
            None => data.next().and_then(|&n| serde_json::Number::from_f64(n)).map(Value::Number)
                .ok_or_else(|| "formula result missing a finite element".into()),
        }
    }
    let payload = nest(&shape, &mut elements.iter())?;
    Ok((shape, payload))
}
