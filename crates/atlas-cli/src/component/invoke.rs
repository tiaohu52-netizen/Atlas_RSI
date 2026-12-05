//! File and incremental invocation share the same resolver and live catalog.

use super::{open_store, read_json, register_definitions, write};
use super::pure::PureContracts;
use crate::{Args, Fault};
use atlas_assembly::{
    Catalog, InputValue, Invocation, OperationResult, Resolver, ResultStatus, TypedValue,
};
use atlas_store::Store;
use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};
use std::path::Path;

pub(super) fn run(args: &Args) -> Result<(), Fault> {
    let request: Option<Invocation> = if args.switch("stream") {
        if args.positional.len() != 1 || args.flag("out").is_some() {
            return Err(Fault::Usage(
                "component invoke --stream 使用 stdin 和 stdout".into(),
            ));
        }
        None
    } else {
        let path = args
            .positional
            .get(1)
            .ok_or_else(|| Fault::Usage("component invoke 需要请求 JSON".into()))?;
        Some(read_json(Path::new(path))?)
    };
    let contracts = args.flag("pure-contracts").map(PureContracts::parse).transpose()?;
    let auto_promote = args.switch("auto-promote");
    let mut invoker = Invoker::open(args.flag("store").map(Path::new), args.flag("definition"))?;
    if contracts.is_some() {
        invoker.catalog.enforce_pure_execution();
    }
    let completed = BTreeMap::new();

    if let Some(request) = request {
        let result = evaluate_invocation(&invoker, &contracts, &request, args.flag("variant"), &completed)?;
        write(&result, args.flag("out").map(Path::new))?;
        return if result.status == ResultStatus::Ready {
            Ok(())
        } else {
            Err(Fault::Runtime(
                "组件操作未产生 ready 值；查看结构化 issues".into(),
            ))
        };
    }
    stream(io::stdin().lock(), io::stdout().lock(), |request| {
        let result = evaluate_invocation(&invoker, &contracts, &request, args.flag("variant"), &completed)?;
        if auto_promote {
            // 提升失败必须让这一轮停下来：解析失败不能伪装成「没有可提升组合」。
            invoker.promote_from_result(&result)?;
        }
        Ok(result)
    })
}

fn evaluate_invocation(
    invoker: &Invoker,
    contracts: &Option<PureContracts>,
    request: &Invocation,
    variant: Option<&str>,
    completed: &BTreeMap<String, TypedValue>,
) -> Result<OperationResult, Fault> {
    match contracts {
        Some(contracts) => Ok(contracts.evaluate(&invoker.catalog, request, || {
            invoker.call_in(&invoker.catalog, request, variant, completed)
        })),
        None => invoker.call(request, variant, completed),
    }
}

fn stream(
    source: impl BufRead,
    mut output: impl Write,
    mut evaluate: impl FnMut(Invocation) -> Result<OperationResult, Fault>,
) -> Result<(), Fault> {
    for (index, line) in source.lines().enumerate() {
        let line = line.map_err(|error| Fault::Runtime(format!("读取组件请求流：{error}")))?;
        if line.trim().is_empty() {
            continue;
        }
        let request = serde_json::from_str(&line).map_err(|error| {
            Fault::Usage(format!(
                "组件请求流第 {} 行不符合调用契约：{error}",
                index + 1
            ))
        })?;
        let result = evaluate(request)?;
        serde_json::to_writer(&mut output, &result)
            .map_err(|error| Fault::Runtime(format!("写出组件结果：{error}")))?;
        output
            .write_all(b"\n")
            .and_then(|()| output.flush())
            .map_err(|error| Fault::Runtime(format!("发送组件结果：{error}")))?;
    }
    Ok(())
}

/// The lazily expanded catalogs cache the registration failure as a value, and `Fault`
/// is not `Clone`; re-emitting the same variant keeps the exit-code contract (usage
/// versus runtime failure) intact for every reader.
fn fault_copy(error: &Fault) -> Fault {
    match error {
        Fault::Usage(message) => Fault::Usage(message.clone()),
        Fault::Runtime(message) => Fault::Runtime(message.clone()),
        Fault::Exit(code) => Fault::Exit(*code),
    }
}

pub(crate) struct Invoker {
    catalog: Catalog,
    store: Option<Store>,
    worker_catalog: std::sync::OnceLock<Result<Catalog, Fault>>,
    native_catalog: std::sync::OnceLock<Result<Catalog, Fault>>,
}

impl Invoker {
    pub(crate) fn open(store: Option<&Path>, definitions: Option<&str>) -> Result<Self, Fault> {
        Self::open_with_task_root(store, definitions, None)
    }

    pub(crate) fn open_with_task_root(
        store: Option<&Path>,
        definitions: Option<&str>,
        task_root: Option<&Path>,
    ) -> Result<Self, Fault> {
        let store_path = store.map(Path::to_path_buf);
        let store = open_store(store)?;
        let (mut catalog, _) = crate::catalog::discover()?;
        register_definitions(&mut catalog, definitions)?;
        let active_store = store
            .as_ref()
            .map(|s| s.root().to_path_buf())
            .or(store_path);
        crate::catalog::attach_worker_bridge(
            &mut catalog,
            active_store.as_deref(),
            task_root,
            false,
        )?;
        Ok(Self {
            catalog,
            store,
            worker_catalog: std::sync::OnceLock::new(),
            native_catalog: std::sync::OnceLock::new(),
        })
    }

    /// The catalog every caller reads: the compiled components **plus** the
    /// `worker.*` operations the Worker declares. Worker operations are registered
    /// on an expanded copy of the catalog, so reading the base catalog alone hides
    /// them from callers that look for operations by goal.
    /// A failed registration is an error on every read, never an empty surface. A
    /// caller that reads zero `worker.*` operations while the declarations could not
    /// be read would conclude the Worker declared nothing, and then report an unknown
    /// operation instead of the registration failure that actually happened.
    /// The compiled components, before the `worker.*` and `native.*` expansions.
    /// A caller that looks up a native operation by id reads this surface, so a
    /// worker registration failure cannot turn a readable native contract into a
    /// failed tool call: the native contract does not depend on the Worker.
    pub(crate) fn base_catalog(&self) -> &Catalog {
        &self.catalog
    }

    pub(crate) fn catalog(&self) -> Result<&Catalog, Fault> {
        self.worker_catalog()
    }

    pub(crate) fn worker_catalog(&self) -> Result<&Catalog, Fault> {
        self.worker_catalog
            .get_or_init(|| {
                let mut expanded = self.catalog.clone();
                match expanded.worker_bridge().cloned() {
                    Some(executor) => {
                        crate::catalog::register_worker_operations(&mut expanded, executor)
                            .map(|()| expanded)
                    }
                    None => Ok(expanded),
                }
            })
            .as_ref()
            .map_err(fault_copy)
    }

    pub(crate) fn native_catalog(&self) -> Result<&Catalog, Fault> {
        self.native_catalog
            .get_or_init(|| {
                let mut expanded = self.catalog.clone();
                crate::catalog::register_native_groups(&mut expanded).map(|()| expanded)
            })
            .as_ref()
            .map_err(fault_copy)
    }

    fn effective_catalog(&self, operation_id: &str) -> Result<&Catalog, Fault> {
        if operation_id.starts_with("worker.") && self.catalog.operation(operation_id).is_none() {
            return self.worker_catalog();
        }
        if operation_id.starts_with("native.") && self.catalog.operation(operation_id).is_none() {
            return self.native_catalog();
        }
        Ok(&self.catalog)
    }

    pub(crate) fn save_output(&self, value: &TypedValue) -> Result<InputValue, Fault> {
        let store = self
            .store
            .as_ref()
            .ok_or_else(|| Fault::Runtime("保存组件结果需要 Atlas 存储".into()))?;
        let object = store
            .put_json(&value.value)
            .map_err(|error| Fault::Runtime(error.to_string()))?;
        Ok(InputValue::Artifact {
            object: object.0,
            schema: value.schema.clone(),
        })
    }

    pub(crate) fn call(
        &self,
        request: &Invocation,
        variant: Option<&str>,
        completed: &BTreeMap<String, TypedValue>,
    ) -> Result<OperationResult, Fault> {
        let catalog = self.effective_catalog(&request.operation)?;
        Ok(self.call_in(catalog, request, variant, completed))
    }

    /// Invoke against a catalog the caller already resolved. The pure-contract guard
    /// hands its own catalog snapshot here so the callback cannot escape that surface.
    fn call_in(
        &self,
        catalog: &Catalog,
        request: &Invocation,
        variant: Option<&str>,
        completed: &BTreeMap<String, TypedValue>,
    ) -> OperationResult {
        let globals = BTreeMap::new();
        let store = self.store.as_ref();
        let resolver = Resolver::new(store, &globals, completed);
        let mut inputs = BTreeMap::new();
        for (name, binding) in &request.inputs {
            match resolver.resolve_named(name, binding) {
                Ok(value) => {
                    inputs.insert(name.clone(), value);
                }
                Err(issue) => {
                    if let Some(operation) = catalog.operation(&request.operation) {
                        let status = match issue.code.as_str() {
                            "missing_input" | "missing_artifact" | "needs_store"
                            | "unresolved_binding" => ResultStatus::NeedsInput,
                            _ => ResultStatus::Error,
                        };
                        return atlas_assembly::failure(
                            operation,
                            status,
                            &issue.code,
                            &issue.path,
                            issue.message,
                            &issue.unlock,
                        );
                    }
                    break;
                }
            }
        }
        match variant {
            Some(variant) => catalog.invoke_variant(&request.operation, variant, &inputs),
            None => catalog.invoke_with_store(&request.operation, &inputs, store),
        }
    }

    /// Promote validated formulas (`rsi.discovery`/`rsi.jump`/`recursion.closed_loop`) and
    /// crystallized compositions (`capability.crystallize`) into the live session catalog.
    pub(crate) fn promote_from_result(&mut self, result: &OperationResult) -> Result<Vec<String>, Fault> {
        if result.status != ResultStatus::Ready {
            return Ok(Vec::new());
        }
        let Some(output) = &result.output else {
            return Ok(Vec::new());
        };
        let mut promoted = Vec::new();
        match output.schema.as_str() {
            "atlas.rsi_discovery/1" => {
                if let Some(items) = output.value.get("discovered").and_then(serde_json::Value::as_array) {
                    promoted.extend(self.promote_formula_items(items)?);
                }
            }
            "atlas.rsi_jump/1" => {
                if let Some(items) = output.value.pointer("/discovery/discovered").and_then(serde_json::Value::as_array) {
                    promoted.extend(self.promote_formula_items(items)?);
                }
            }
            "atlas.rsi_closed_loop/1" => {
                if let Some(rounds) = output.value.get("rounds").and_then(serde_json::Value::as_array) {
                    for round in rounds {
                        if let Some(items) = round.pointer("/jump/discovery/discovered").and_then(serde_json::Value::as_array) {
                            promoted.extend(self.promote_formula_items(items)?);
                        }
                    }
                }
            }
            "atlas.plan_crystal/1" => {
                // 解析失败不是「没有可提升组合」：输出不合 PlanCrystal 契约必须报错。
                let crystal = serde_json::from_value::<atlas_capability::PlanCrystal>(
                    output.value.clone(),
                )
                .map_err(|error| {
                    Fault::Runtime(format!(
                        "atlas.plan_crystal/1 输出无法按 PlanCrystal 解析：{error}"
                    ))
                })?;
                for candidate in crystal.candidates {
                    let id = candidate.composition.id.clone();
                    match self.catalog.promote_composition(candidate.composition) {
                        Ok(true) => promoted.push(id),
                        Ok(false) => {}
                        Err(errors) => {
                            return Err(Fault::Runtime(format!(
                                "自动提升组合 `{id}` 失败：{}",
                                errors.join("；")
                            )));
                        }
                    }
                }
            }
            _ => {}
        }
        if !promoted.is_empty() {
            self.worker_catalog = std::sync::OnceLock::new();
        }
        Ok(promoted)
    }

    fn promote_formula_items(&mut self, items: &[serde_json::Value]) -> Result<Vec<String>, Fault> {
        let mut owned: Vec<(String, String, String)> = Vec::new();
        for item in items {
            let Some(name) = item.get("name").and_then(serde_json::Value::as_str) else {
                continue;
            };
            let Some(source) = item.get("source").and_then(serde_json::Value::as_str) else {
                continue;
            };
            let kind = item
                .get("solves_kinds")
                .and_then(serde_json::Value::as_array)
                .and_then(|arr| arr.first())
                .and_then(serde_json::Value::as_str)
                .unwrap_or(name);
            owned.push((name.to_string(), source.to_string(), kind.to_string()));
        }
        if owned.is_empty() {
            return Ok(Vec::new());
        }
        let borrowed: Vec<(&str, &str, &str)> = owned
            .iter()
            .map(|(n, s, k)| (n.as_str(), s.as_str(), k.as_str()))
            .collect();
        self.catalog
            .promote_discovered_formulas(&borrowed)
            .map_err(Fault::Runtime)
    }
}
