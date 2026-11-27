//! One call-site type check shared by registration and inspection; no formula evaluation here.

use super::{CompatibleSignature, MathSignatureInput, SignatureExclusion, SignatureSurvey, SCHEMA_MATH_SIGNATURE_SURVEY};
use atlas_core::Unit;
use atlas_formula::{check, Library, Rank, ShapedArg};
use std::collections::BTreeSet;

/// Inspect real definitions in `Library::names()` order. `budget` bounds checks, not the
/// set of expressible formulas: the unchecked suffix remains named in `deferred`.
pub fn compatible_signatures(
    library: &Library,
    inputs: &[MathSignatureInput],
    budget: Option<usize>,
) -> SignatureSurvey {
    let shaped = shaped_args(inputs);
    let mut report = SignatureSurvey {
        schema: SCHEMA_MATH_SIGNATURE_SURVEY.into(), inputs: inputs.to_vec(), budget,
        total: 0, checked: 0, compatible: Vec::new(), excluded: Vec::new(), deferred: Vec::new(),
        interpretation: "Signature compatibility only: not estimator equivalence, physical applicability, numeric-domain verification, or authorization to replace a method.".into(),
    };
    for name in library.names() {
        report.total += 1;
        if budget.is_some_and(|limit| report.checked >= limit) {
            report.deferred.push(name.to_owned());
            continue;
        }
        report.checked += 1;
        let result = match &shaped {
            Ok(args) => check_call(library, name, inputs, args),
            Err(reason) => Err(reason.clone()),
        };
        match result {
            Ok(signature) => report.compatible.push(signature),
            Err(reason) => report.excluded.push(SignatureExclusion { formula: name.into(), reason }),
        }
    }
    report
}

pub(super) fn instantiate(
    library: &Library, name: &str, inputs: &[MathSignatureInput],
) -> Result<CompatibleSignature, String> {
    check_call(library, name, inputs, &shaped_args(inputs)?)
}

fn shaped_args(inputs: &[MathSignatureInput]) -> Result<Vec<ShapedArg>, String> {
    inputs.iter().map(|input| {
        identity_label("role", &input.role)?;
        identity_label("quantity", &input.quantity)?;
        identity_label("estimator", &input.estimator)?;
        validate_shape(&input.unit, input.rank, &input.axes)?;
        Ok(ShapedArg {
            unit: Unit::from_name(&input.unit),
            rank: Rank::from_arity(input.rank).ok_or_else(|| format!("unsupported rank {}", input.rank))?,
        })
    }).collect()
}

pub(super) fn identity_label(field: &str, label: &str) -> Result<(), String> {
    if label.trim().is_empty() || label.trim() != label {
        return Err(format!("{field} must be a nonempty explicit identity without surrounding whitespace"));
    }
    Ok(())
}

pub(super) fn validate_shape(unit: &str, rank: usize, axes: &[String]) -> Result<(), String> {
    identity_label("unit", unit)?;
    if unit == atlas_formula::UNDECLARED_UNIT { return Err("unknown unit is not an established unit".into()); }
    if rank != axes.len() { return Err(format!("rank {rank} needs {rank} axis slots, got {}", axes.len())); }
    let mut names = BTreeSet::new();
    for axis in axes.iter().filter(|a| !a.is_empty()) {
        identity_label("axis", axis)?;
        if !names.insert(axis) { return Err(format!("duplicate named axis `{axis}`")); }
    }
    Ok(())
}

fn check_call(
    library: &Library, name: &str, inputs: &[MathSignatureInput], shaped: &[ShapedArg],
) -> Result<CompatibleSignature, String> {
    let c = library.get(name).ok_or_else(|| format!("`{name}` is not an evaluable formula"))?;
    let sig = &c.signature;
    if let Some(attr) = c.formula.attrs.iter().find(|a| a.name == "effect" && a.value.text() != "read") {
        return Err(format!("`{name}` declares effect `{}`, not a read-only calculation", attr.value.text()));
    }
    // This is the library's actual unit/rank specialization, including same-unit variables,
    // rank lower bounds and scalar lifting. Do not infer the result from the first operand.
    let (unit, rank) = check::specialize_shape(c, shaped).map_err(|e| format!("`{name}`: {e}"))?;
    if unit.as_str() == atlas_formula::UNDECLARED_UNIT {
        return Err(format!("`{name}` does not establish a concrete return unit"));
    }
    if sig.same_quantity && inputs.windows(2).any(|w| {
        w[0].quantity != w[1].quantity || w[0].estimator != w[1].estimator || w[0].axes != w[1].axes
            || !atlas_formula::equivalent_units(&Unit::from_name(&w[0].unit), &Unit::from_name(&w[1].unit))
    }) {
        return Err(format!("`{name}` requires same_quantity: quantity, estimator, unit and axes must agree; a common shape is not a common estimator"));
    }
    for (i, (param, input)) in sig.params.iter().zip(inputs).enumerate() {
        // An anonymous formal places no name constraint on the value. A named formal
        // cannot rename an anonymous or conflicting physical coordinate by position.
        if param.has_named_axes() && (param.axes.len() != input.axes.len() || param.axes.iter()
            .zip(&input.axes).any(|(want, got)| !want.is_empty() && want != got)) {
            return Err(format!("axis mismatch in `{name}` parameter {i} ({}): {:?} vs {:?}", input.role, param.axes, input.axes));
        }
    }
    let lift = sig.params.iter().all(|p| p.rank == Rank::Scalar) && inputs.iter().any(|i| i.rank > 0);
    let return_axes = if lift {
        let mut arrays = inputs.iter().filter(|i| i.rank > 0);
        let axes = &arrays.next().expect("lift has an array").axes;
        if arrays.any(|i| &i.axes != axes) {
            return Err(format!("`{name}` scalar lifting requires matching nonscalar axis layouts"));
        }
        if sig.ret.rank != Rank::Scalar { return Err(format!("`{name}` cannot lift a nonscalar return element")); }
        axes.clone()
    } else { sig.ret.axes.clone() };
    Ok(CompatibleSignature {
        formula: name.into(),
        parameters: c.formula.params.iter().zip(&sig.params)
            .map(|(formal, ty)| format!("{}: {}", formal.name, ty.label())).collect(),
        declared_return: sig.ret.label(), return_unit: unit.as_str().into(), return_rank: rank.arity(),
        return_axes, same_quantity: sig.same_quantity,
    })
}
