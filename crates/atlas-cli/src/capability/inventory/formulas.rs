//! Inspect the compiler's signatures and explicit typed projections.

use super::{recipes::Call, Inventory};
use crate::Fault;
use atlas_assembly::math_methods::{
    additional_formula_sources, bundled_manifest, method_library, MathMethodManifest,
};
use atlas_formula::{
    ast::{Base, Ty},
    Library, Signature,
};
use serde_json::{json, Value};

fn unit(ty: &Ty) -> Option<&str> {
    match &ty.base {
        Base::Named(unit) => Some(unit.as_str()),
        _ => None,
    }
}

fn params(names: &[String], signature: &Signature) -> Vec<Value> {
    names
        .iter()
        .zip(&signature.params)
        .map(|(name, ty)| json!({"name":name,"type":ty.label(),"unit":unit(ty)}))
        .collect()
}

pub(super) fn add(
    inventory: &mut Inventory,
    extra: Option<&MathMethodManifest>,
) -> Result<(), Fault> {
    let bundled = bundled_manifest().map_err(Fault::Runtime)?;
    let manifest = extra.unwrap_or(&bundled);
    let library = method_library(manifest).map_err(Fault::Runtime)?;
    let shipped = atlas_formula::library();
    let additional: Vec<_> = additional_formula_sources(manifest).collect();
    for name in library.names() {
        let Some(compiled) = library.get(name) else {
            continue;
        };
        let names: Vec<_> = compiled
            .formula
            .params
            .iter()
            .map(|param| param.name.clone())
            .collect();
        let op = format!("atlas.{name}");
        let sources = if shipped.get(name).is_some() {
            &[][..]
        } else {
            &additional[..]
        };
        let digest = atlas_formula::normalize::definition_digest(name);
        let call = call(&library, &op, &names, &compiled.signature, sources, digest);
        inventory.entry("formula", name, json!({
            "params":params(&names, &compiled.signature), "return":compiled.signature.ret.label(),
            "same_quantity":compiled.signature.same_quantity, "digest":digest,
            "op":op, "source":if sources.is_empty() { "shipped" } else { "math_method_library" },
        }), call);
    }
    for declaration in library.ops() {
        let sources = if shipped.op_decl(&declaration.op).is_some() {
            &[][..]
        } else {
            &additional[..]
        };
        let carrier = declaration
            .formula
            .as_deref()
            .or(declaration.fold_formula.as_deref());
        let digest = carrier.and_then(atlas_formula::normalize::definition_digest);
        let call = call(
            &library,
            &declaration.op,
            &declaration.param_names,
            &declaration.signature,
            sources,
            digest,
        );
        let id = inventory.entry(
            "operator",
            &declaration.op,
            json!({
                "formula":declaration.formula, "fold_formula":declaration.fold_formula,
                "family":declaration.family,"level":declaration.level,"effect":declaration.effect,
                "params":params(&declaration.param_names,&declaration.signature),
                "return":declaration.signature.ret.label(), "arity":declaration.arity,
                "comparability":declaration.comparability,"same_quantity":declaration.same_quantity,
                "source_param":declaration.source_param,"kernel":declaration.kernel,
            }),
            call,
        );
        if let Some(formula) = carrier {
            inventory.link(&id, &format!("formula:{formula}"), "uses_formula");
        }
    }
    for method in bundled
        .methods
        .iter()
        .chain(extra.iter().flat_map(|pack| &pack.methods))
    {
        let operation = format!("operation:{}", method.id);
        if let Some(entry) = inventory.entries.get_mut(&operation) {
            entry.declaration["math_method"] = json!(method);
            inventory.link(
                &operation,
                &format!("formula:{}", method.formula),
                "uses_formula",
            );
        }
    }
    inventory.sources.insert(
        "formulas".into(),
        json!({
            "status":"loaded", "shipped":shipped.names().count(),
            "method_library":library.names().count(), "typed_method_extension":extra.is_some(),
        }),
    );
    Ok(())
}

fn call(
    library: &Library,
    op: &str,
    names: &[String],
    signature: &Signature,
    sources: &[&str],
    digest: Option<&str>,
) -> Option<Call> {
    let declaration = library.op_decl(op)?;
    let effect = declaration
        .effect
        .as_deref()
        .or_else(|| declaration.formula.is_some().then_some("read"));
    if effect != Some("read") {
        return None;
    }
    let mut required = Vec::new();
    let inputs: Vec<_> = names
        .iter()
        .zip(&signature.params)
        .enumerate()
        .map(|(index, (name, ty))| {
            required.push(format!("/inputs/{index}/value"));
            let argument_unit = unit(ty);
            if argument_unit.is_none() {
                required.push(format!("/inputs/{index}/unit"));
            }
            json!({"id":name,"role":"artifact","unit":argument_unit,"value":null})
        })
        .collect();
    let args: Vec<_> = names
        .iter()
        .map(|name| json!({"port":name,"input":name}))
        .collect();
    let mut parameters = serde_json::Map::new();
    if let Some(source) = &declaration.source_param {
        parameters.insert(source.clone(), Value::Null);
        required.push(format!(
            "/nodes/0/params/{}",
            super::recipes::pointer_token(source)
        ));
    }
    let result_unit = unit(&signature.ret);
    if result_unit.is_none() {
        required.push("/nodes/0/outputs/0/identity/unit".into());
    }
    let mut request = json!({
        "schema":atlas_compute::SCHEMA_COMPUTATION,"id":op,"inputs":inputs,"local_formulas":sources,
        "nodes":[{"id":"result","op":op, "level":declaration.level.to_lowercase(),
                  "args":args,"params":parameters,"outputs":[{"name":"value","identity":{
                      "unit":result_unit,"estimator":digest.unwrap_or(op),
                  }}]}],
        "outputs":[{"id":"output","node":"result","port":"value","quantity":op}],
    });
    // Structure and slice operators have contracts other than inline algebraic operands.
    // Let the caller supply the registered computation inputs rather than posit a shape.
    if declaration.is_declare_only()
        && declaration.source_param.is_none()
        && declaration.fold_formula.is_none()
        || atlas_compute::op_meta::is_slice_operator(op, library)
    {
        request["inputs"] = json!([]);
        request["nodes"][0]["args"] = json!([]);
        required.retain(|path| !path.starts_with("/inputs/"));
        required.push("/nodes/0/args/0".into());
    }
    let mut call = Call::file(
        &["compute", "run"],
        request,
        required,
        json!({
            "effect":effect, "arity":declaration.arity,
            "implementation": if declaration.formula.is_some() { "formula" }
                else if declaration.kernel.is_some() { "declared_kernel" } else { "needs_backend" },
            "validation":"提交执行前可用 atlas compute check 核对输入、单位与绑定",
            "contract":"结构和切片算子需提交声明要求的对象、定位符或实际参数；公式需绑定真实数值和单位。",
        }),
    );
    call.fix("/schema", json!(atlas_compute::SCHEMA_COMPUTATION));
    call.fix("/nodes/0/op", json!(op));
    Some(call)
}
