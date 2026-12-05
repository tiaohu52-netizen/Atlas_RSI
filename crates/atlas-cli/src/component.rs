//! Component catalog, uniform operation routing, composition and definition registration.

use crate::{Args, Fault};
use atlas_assembly::{
    compose, run_shared_plan_with_options_and_bridge, Catalog, Composition, CompositionDefinition,
    SharedPlan,
};
use atlas_store::Store;
use serde_json::json;
use std::path::{Path, PathBuf};

mod invoke;
mod pure;
pub(crate) use invoke::Invoker;

/// native 面在 `component catalog` 里的来源：discover() 之后再注册 `--definition`。
const NATIVE_SOURCE: &str =
    "component catalog：crate::catalog::discover() + --definition 注册后的同一份目录";

const USAGE: &str =
    "atlas component —— 组件目录、通用操作路由、组合求值与组合 operation 登记

用法：
  atlas component catalog [--component <id>] [--definition <a.json,b.json>] [--probe] [--out <文件>]
  atlas component index [--backends <目录>] [--out <文件>]
  atlas component explain <组件 id> [--index <文件>] [--json]
  atlas component check-index <索引.json> [--json]
  atlas component define <定义.json> [--out <文件>]
  atlas component invoke <请求.json> [--definition <a.json,b.json>] [--variant <名>] [--store <目录>] [--out <文件>]
  atlas component invoke --stream [--definition <a.json,b.json>] [--variant <名>] [--store <目录>] [--pure-contracts <输入schema=输出schema,...>] [--auto-promote]
  atlas component compose <组合.json> [--store <目录>] [--out <文件>]
  atlas component plan <共享计划.json> [--store <目录>] [--cache <文件>] [--cache-max-entries N] [--roots <逗号分隔>] [--out <文件>]
  atlas component schema [--out <文件>]

--definition 接受逗号分隔的定义，按给出顺序加载。一个组合引用的其他组合应排在它前面。
--probe 让 catalog_scope 现场把 worker.* 挂到目录克隆上测一次；默认只报 native 目录，
不探测 worker，worker.* 与 manifest 的数量给 null 而不是 0。
--stream 从标准输入逐行读取请求，每次调用后立即输出一行结果。各次调用共享组件目录和存储。
--pure-contracts 仅接受指定签名的单 request 操作，逐次核对当前实现及组合各步均为确定性只读操作。
操作失败时返回该次错误。遇到无法解析的 JSON 行时结束。

ATLAS_COMPOSITIONS=<目录> 指定要加载的组合定义。目录中的 *.json 按文件名排序加载，
供组件目录和计划命令共同使用。component define 检查并输出规范化的定义。决定采用某个组合后，
把输出放入该目录。任一定义校验失败时，命令会报告错误。
";

/// Generic component operation entry.
pub fn run(argv: &[String]) -> Result<(), Fault> {
    if crate::args::print_help(USAGE, argv) {
        return Ok(());
    }
    let args = Args::parse(argv, &["json", "stream", "auto-promote", "probe"])?;
    let command = args.positional.first().map(String::as_str);
    if args.switch("stream") && command != Some("invoke") {
        return Err(Fault::Usage("--stream 用于 component invoke".into()));
    }
    if args.switch("auto-promote") && !(command == Some("invoke") && args.switch("stream")) {
        return Err(Fault::Usage("--auto-promote 用于 component invoke --stream".into()));
    }
    if args.flag("pure-contracts").is_some() && !(command == Some("invoke") && args.switch("stream")) {
        return Err(Fault::Usage("--pure-contracts 用于 component invoke --stream".into()));
    }
    match command {
        Some("catalog") => {
            let (mut catalog, _) = crate::catalog::discover()?;
            register_definitions(&mut catalog, args.flag("definition"))?;
            // 同一份目录的 native 面 + （可选的）worker 挂载面：数字全部来自这次测量
            // （见 capability::scope），清单本身仍只列 native。默认不探测 worker，
            // `--probe` 才现场挂一次；没测的字段是 null，不折成 0 或 native 数。
            let scope = if args.switch("probe") {
                crate::capability::scope::CatalogScope::with_worker_probe(&catalog)
            } else {
                crate::capability::scope::CatalogScope::native_only(&catalog)
            };
            let mut value = match args.flag("component") {
                Some(id) => json!({"operations": catalog.matching_operations(Some(id), None)}),
                None => catalog.manifest(),
            };
            let mut published = scope.to_json(NATIVE_SOURCE);
            published["count_scope"] = scope.listing_count_scope();
            value["catalog_scope"] = published;
            write(&value, args.flag("out").map(Path::new))
        }
        Some("index") => {
            let (catalog, _) = crate::catalog::discover()?;
            let backends = args.flag("backends").map(Path::new).map(atlas_backend::BackendRegistry::load_dir).transpose().map_err(|error| Fault::Runtime(error.to_string()))?;
            let index = atlas_assembly::ComponentIndex::from_catalog(&catalog, backends.as_ref());
            write(&index, args.flag("out").map(Path::new))
        }
        Some("explain") => {
            let id = args.positional.get(1).ok_or_else(|| Fault::Usage("component explain 需要组件 id".into()))?;
            let index = match args.flag("index") {
                Some(path) => read_json(Path::new(path))?,
                None => atlas_assembly::ComponentIndex::from_catalog(&crate::catalog::discover()?.0, None),
            };
            let record = index.explain(id).ok_or_else(|| Fault::Usage(format!("索引中没有组件 `{id}`")))?;
            write(record, None)
        }
        Some("check-index") => {
            let path = args.positional.get(1).ok_or_else(|| Fault::Usage("component check-index 需要索引 JSON".into()))?;
            let index: atlas_assembly::ComponentIndex = read_json(Path::new(path))?;
            let errors = index.check(&crate::catalog::discover()?.0);
            let report = json!({"ok": errors.is_empty(), "errors": errors});
            write(&report, args.flag("out").map(Path::new))?;
            if report["ok"] == false { return Err(Fault::Runtime("component index 校验失败".into())); }
            Ok(())
        }
        Some("define") => {
            let definition_path = args
                .positional
                .get(1)
                .ok_or_else(|| Fault::Usage("component define 需要定义 JSON".into()))?;
            let definition: CompositionDefinition = read_json(Path::new(definition_path))?;
            let (mut catalog, _) = crate::catalog::discover()?;
            let normalized = catalog.register_composition(definition).map_err(|errors| {
                Fault::Usage(format!("组合定义无效：{}", errors.join("；")))
            })?;
            write(&normalized, args.flag("out").map(Path::new))
        }
        Some("invoke") => invoke::run(&args),
        Some("compose") => {
            let composition_path = args
                .positional
                .get(1)
                .ok_or_else(|| Fault::Usage("component compose 需要组合 JSON".into()))?;
            let composition: Composition = read_json(Path::new(composition_path))?;
            let store_path = args.flag("store").map(Path::new);
            let store = open_store(store_path)?;
            let mut catalog = crate::catalog::discover()?.0;
            let has_worker_ops = composition
                .steps
                .iter()
                .any(|step| step.operation.starts_with("worker."));
            if has_worker_ops {
                crate::catalog::attach_worker_bridge(
                    &mut catalog,
                    store.as_ref().map(|s| s.root()).or(store_path),
                    None,
                    true,
                )?;
            }
            let result = compose(&catalog, store.as_ref(), &composition);
            let complete = result.complete;
            write(&result, args.flag("out").map(Path::new))?;
            if complete {
                Ok(())
            } else {
                Err(Fault::Runtime(
                    "组合只产生部分结果；未算出的步骤保留 needs_input/error".into(),
                ))
            }
        }
        Some("plan") => {
            let plan_path = args
                .positional
                .get(1)
                .ok_or_else(|| Fault::Usage("component plan 需要共享计划 JSON".into()))?;
            let plan: SharedPlan = read_json(Path::new(plan_path))?;
            let store = open_store(args.flag("store").map(Path::new))?;
            let cache = args.flag("cache").map(Path::new);
            let cache_max_entries = args
                .flag("cache-max-entries")
                .map(|value| value.parse::<usize>())
                .transpose()
                .map_err(|_| Fault::Usage("--cache-max-entries 必须是正整数".into()))?;
            if cache_max_entries == Some(0) {
                return Err(Fault::Usage("--cache-max-entries 必须 ≥ 1".into()));
            }
            let roots = args
                .flag("roots")
                .map(|value| value.split(',').map(str::trim).filter(|item| !item.is_empty()).map(str::to_string).collect())
                .unwrap_or_else(|| plan.roots.clone());
            let mut catalog = crate::catalog::discover()?.0;
            let has_worker_ops = plan
                .nodes
                .iter()
                .any(|node| node.operation.starts_with("worker."));
            let executor = crate::worker::lazy_shared_executor(
                store.as_ref().map(|s| s.root()),
                None,
            );
            catalog.set_worker_bridge(Some(executor.clone()));
            if has_worker_ops {
                crate::catalog::register_worker_operations(&mut catalog, executor.clone())?;
            }
            let bridge = executor.as_ref() as &atlas_assembly::WorkerBridge<'_>;
            let result = run_shared_plan_with_options_and_bridge(
                &catalog,
                store.as_ref(),
                &plan,
                &roots,
                cache,
                cache_max_entries,
                Some(bridge),
            )
            .map_err(Fault::Runtime)?;
            let complete = result.complete;
            write(&result, args.flag("out").map(Path::new))?;
            if complete {
                Ok(())
            } else {
                Err(Fault::Runtime(
                    "shared plan 只产生部分结果；未算出的 cell 保留 ready 以外的状态".into(),
                ))
            }
        }
        Some("schema") => {
            let value = json!({
                "invocation": atlas_assembly::invocation_schema(),
                "composition": atlas_assembly::composition_schema(),
                "component_definition": atlas_assembly::component_definition_schema(),
                "shared_plan": atlas_assembly::shared_plan_schema(),
            });
            write(&value, args.flag("out").map(Path::new))
        }
        _ => Err(Fault::Usage(
            "component catalog|define|invoke|compose|plan|schema [--out 文件]".into(),
        )),
    }
}

fn register_definitions(catalog: &mut Catalog, paths: Option<&str>) -> Result<(), Fault> {
    let Some(paths) = paths else {
        return Ok(());
    };
    for path in paths.split(',').map(str::trim).filter(|item| !item.is_empty()) {
        let definition: CompositionDefinition = read_json(Path::new(path))?;
        catalog.register_composition(definition).map_err(|errors| {
            Fault::Usage(format!("{path} 注册失败：{}", errors.join("；")))
        })?;
    }
    Ok(())
}

pub(crate) fn open_store(path: Option<&Path>) -> Result<Option<Store>, Fault> {
    match path
        .map(Path::to_path_buf)
        .or_else(|| std::env::var_os("ATLAS_STORE").map(PathBuf::from))
    {
        Some(path) => Store::open(path)
            .map(Some)
            .map_err(|error| Fault::Runtime(error.to_string())),
        None => Ok(None),
    }
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, Fault> {
    let bytes = std::fs::read(path)
        .map_err(|error| Fault::Runtime(format!("读取 {}：{error}", path.display())))?;
    serde_json::from_slice(&bytes)
        .map_err(|error| Fault::Usage(format!("{} 不符合组件契约：{error}", path.display())))
}

fn write<T: serde::Serialize>(value: &T, out: Option<&Path>) -> Result<(), Fault> {
    let bytes =
        serde_json::to_vec_pretty(value).map_err(|error| Fault::Runtime(error.to_string()))?;
    match out {
        Some(path) => std::fs::write(path, bytes)
            .map_err(|error| Fault::Runtime(format!("写入 {}：{error}", path.display()))),
        None => {
            println!(
                "{}",
                String::from_utf8(bytes).map_err(|error| Fault::Runtime(error.to_string()))?
            );
            Ok(())
        }
    }
}
