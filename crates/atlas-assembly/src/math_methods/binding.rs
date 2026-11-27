//! Registration-time validation of physical bindings, independent of runtime input values.

use super::{signature, MathArgument, MathMethod};
use atlas_core::Unit;
use atlas_formula::Library;

pub(super) fn validate(method: &MathMethod, library: &Library) -> Result<(), String> {
    signature::identity_label("operation id", &method.id)?;
    if method.ports.is_empty() { return Err("at least one subject-bearing port is required".into()); }
    let check_schema = |id: &str| -> Result<(), String> {
        if !id.rsplit_once('/').is_some_and(|(name, version)| !name.is_empty() && !version.is_empty()) {
            return Err(format!("unversioned port schema `{id}`"));
        }
        // TypedValue permits pack-local schema identities. All inputs still have to
        // match that versioned identity in both their outer and inner tags at invocation.
        Ok(())
    };
    // Each port must witness each shared physical coordinate using its *own* address.
    let first = method.ports.values().next().expect("nonempty ports");
    for (name, port) in &method.ports {
        signature::identity_label("port", name)?;
        check_schema(&port.schema)?;
        pointer(&port.subject_pointer)?;
        if !port.context_pointers.keys().eq(first.context_pointers.keys()) {
            return Err(format!("port `{name}` declares different required physical context coordinates"));
        }
        for (key, p) in &port.context_pointers { signature::identity_label("context key", key)?; pointer(p)?; }
        for (p, expected) in &port.requires {
            pointer(p)?;
            if expected.is_null() { return Err(format!("port `{name}` precondition `{p}` requires null, not physical evidence")); }
        }
        for (source, p) in &port.source_digests {
            if source == name || !method.ports.contains_key(source) {
                return Err(format!("invalid source digest `{source}` on port `{name}`"));
            }
            pointer(p)?;
        }
    }
    for arg in &method.args {
        if !method.ports.contains_key(&arg.port) { return Err(format!("undeclared input port `{}`", arg.port)); }
        pointer(&arg.pointer)?;
    }
    let out = &method.output;
    check_schema(&out.schema)?;
    signature::identity_label("output quantity", &out.quantity)?;
    signature::identity_label("output estimator", &out.estimator)?;
    signature::validate_shape(&out.unit, out.rank, &out.axes)?;
    let args: Vec<_> = method.args.iter().map(MathArgument::signature_input).collect();
    let sig = signature::instantiate(library, &method.formula, &args)?;
    if !atlas_formula::equivalent_units(&Unit::from_name(&sig.return_unit), &Unit::from_name(&out.unit)) || sig.return_rank != out.rank {
        return Err(format!("formula returns unit {} / rank {}, method declares {} / {}", sig.return_unit, sig.return_rank, out.unit, out.rank));
    }
    // An anonymous return slot doesn't claim a physical name. If the method expects a
    // name in such a slot, the evaluator must actually return it; runtime never relabels.
    if sig.return_axes.iter().zip(&out.axes).any(|(from, to)| !from.is_empty() && from != to) {
        return Err(format!("formula return axes {:?} conflict with declared {:?}", sig.return_axes, out.axes));
    }
    Ok(())
}

/// All method selectors address a member of a typed object. Reject malformed RFC 6901
/// escapes at registration instead of accepting an accidental match on bad syntax.
fn pointer(p: &str) -> Result<(), String> {
    if !p.starts_with('/') { return Err(format!("`{p}` must be a non-root RFC 6901 JSON pointer")); }
    let mut bytes = p.bytes();
    while let Some(byte) = bytes.next() {
        if byte == b'~' && !matches!(bytes.next(), Some(b'0' | b'1')) {
            return Err(format!("invalid escape in JSON pointer `{p}`"));
        }
    }
    Ok(())
}
