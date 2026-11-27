//! Inspect signatures in the library that supplies the current math-method declarations.

use crate::{Args, Fault, jsonio};
use atlas_assembly::math_methods::{MathSignatureInput, bundled_manifest, compatible_signatures, method_library};

pub(super) fn run(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    let [path] = args.positional.as_slice() else {
        return Err(Fault::Usage("formula survey 需要一份有序具名输入签名 JSON".into()));
    };
    for flag in args.flags.keys() {
        if flag != "limit" && flag != "out" { return Err(Fault::Usage(format!("未知参数 --{flag}"))); }
    }
    let arguments: Vec<MathSignatureInput> = jsonio::read_json(path)?;
    let limit = args.flag("limit").map(str::parse::<usize>).transpose()
        .map_err(|_| Fault::Usage("--limit 需要非负整数".into()))?;
    let manifest = match crate::catalog::method_extension()? {
        Some(extra) => extra,
        None => bundled_manifest().map_err(Fault::Runtime)?,
    };
    let library = method_library(&manifest).map_err(Fault::Runtime)?;
    let report = compatible_signatures(&library, &arguments, limit);
    jsonio::emit(&args, &report)
}
