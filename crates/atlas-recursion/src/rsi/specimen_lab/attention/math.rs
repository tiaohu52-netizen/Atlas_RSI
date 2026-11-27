//! Small adapters for the existing formula library. A missing or failed
//! primitive is an error, never an empty distribution or a zero readout.

use atlas_formula::{library, Value};

pub(super) fn finite(x: f64, what: &str) -> Result<f64, String> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(format!("{what}: non-finite binary64 value"))
    }
}

pub(super) fn matrix_width(name: &str, rows: &[Vec<f64>], count: usize) -> Result<usize, String> {
    let width = rows
        .first()
        .ok_or_else(|| format!("{name}: empty projection"))?
        .len();
    if rows.len() != count || width == 0 || rows.iter().any(|r| r.len() != width) {
        return Err(format!(
            "{name}: expected {count} nonempty rectangular rows"
        ));
    }
    if rows.iter().flatten().any(|v| !v.is_finite()) {
        return Err(format!("{name}: non-finite projection coefficient"));
    }
    Ok(width)
}

/// One causal row: only the already selected prefix is passed as the key
/// matrix. Scale is that of the actual head width, not the prefix length.
pub(super) fn attn_row(
    query: Vec<f64>,
    keys: &[f64],
    key_count: usize,
) -> Result<Vec<f64>, String> {
    let width = query.len();
    if width == 0 || key_count == 0 || width.checked_mul(key_count) != Some(keys.len()) {
        return Err("attn: incompatible query/key payload or empty prefix".into());
    }
    let q = Value::Matrix {
        rows: 1,
        cols: width,
        data: query,
    };
    let k = Value::Matrix {
        rows: key_count,
        cols: width,
        data: keys.to_vec(),
    };
    let scale = Value::Scalar(1.0 / (width as f64).sqrt());
    let probabilities = library()
        .eval("attn", &[q, k, scale])
        .ok_or("atlas_formula: missing built-in attn")?
        .map_err(|e| format!("atlas_formula::attn: {e}"))?;
    match probabilities {
        Value::Tensor(t)
            if t.axes.len() == 2
                && t.axes[0].name.as_deref() == Some("query")
                && t.axes[0].len == 1
                && t.axes[1].name.as_deref() == Some("key")
                && t.axes[1].len == key_count
                && t.data.len() == key_count
                && t.data.iter().all(|p| p.is_finite()) =>
        {
            Ok(t.data)
        }
        other => Err(format!(
            "atlas_formula::attn: expected finite [query:1,key:{key_count}], got {:?}",
            other.shape()
        )),
    }
}

pub(super) fn dot(a: &[f64], b: &[f64], label: &str) -> Result<f64, String> {
    if a.len() != b.len() || a.is_empty() {
        return Err(format!("{label}: dot requires equal nonempty vectors"));
    }
    finite(a.iter().zip(b).map(|(x, y)| x * y).sum(), label)
}
