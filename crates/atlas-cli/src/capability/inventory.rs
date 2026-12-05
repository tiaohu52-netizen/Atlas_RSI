//! Search over the declared Atlas surfaces without starting a study.

mod data;
mod formulas;
mod recipes;

use super::graph::build_graph;
use super::worker_inventory::{self, WorkerMetadata};
use crate::{jsonio, Args, Fault};
use atlas_assembly::{CapabilityEdge, CapabilityNode, ComponentIndex};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::Path;

#[derive(Serialize)]
struct Entry {
    #[serde(flatten)]
    node: CapabilityNode,
    declaration: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    call: Option<recipes::Call>,
    #[serde(skip_serializing_if = "Option::is_none")]
    research_step: Option<Value>,
}

#[derive(Default)]
struct Inventory {
    entries: BTreeMap<String, Entry>,
    links: BTreeSet<(String, String, String)>,
    sources: BTreeMap<String, Value>,
}

impl Inventory {
    fn entry(
        &mut self,
        kind: &str,
        name: &str,
        declaration: Value,
        call: Option<recipes::Call>,
    ) -> String {
        let id = format!("{kind}:{name}");
        self.entries.insert(
            id.clone(),
            Entry {
                node: CapabilityNode {
                    id: id.clone(),
                    kind: kind.into(),
                    label: name.into(),
                    family: None,
                },
                declaration,
                call,
                research_step: None,
            },
        );
        id
    }

    fn link(&mut self, from: &str, to: &str, relation: &str) {
        self.links.insert((from.into(), to.into(), relation.into()));
    }

    fn ensure_schema(&mut self, schema: &str) -> String {
        let id = format!("schema:{schema}");
        self.entries.entry(id.clone()).or_insert_with(|| Entry {
            node: CapabilityNode {
                id: id.clone(),
                kind: "schema".into(),
                label: schema.into(),
                family: None,
            },
            declaration: json!({"schema_id":schema,"registry_kind":null}),
            call: None,
            research_step: None,
        });
        id
    }

    fn edge_rows(&self) -> impl Iterator<Item = CapabilityEdge> + '_ {
        self.links
            .iter()
            .map(|(from, to, relation)| CapabilityEdge {
                from: from.clone(),
                to: to.clone(),
                relation: relation.clone(),
            })
    }

    fn load(args: &Args) -> Result<Self, Fault> {
        let (catalog, approved, methods) = crate::catalog::discover_with_methods()?;
        let registry_dir = crate::backend::read_registry_dir(args.flag("backends"))?;
        let registry = registry_dir
            .as_deref()
            .map(crate::backend::load_registry)
            .transpose()?;
        let manifests: Vec<_> = registry
            .iter()
            .flat_map(|r| r.entries())
            .map(|entry| entry.manifest.clone())
            .collect();
        let graph = build_graph(&ComponentIndex::from_catalog(&catalog, None), &manifests);
        let mut inventory = Self::default();
        inventory.sources.insert(
            "catalog".into(),
            json!({
                "status":"loaded", "approved_compositions":approved, "counts":graph.generated_from,
            }),
        );
        inventory.sources.insert("backends".into(), match registry_dir {
            Some(ref path) => json!({"status":"loaded", "directory":path}),
            None => json!({"status":"missing", "reason":"需要 --backends、ATLAS_BACKENDS 或随运行时提供的声明目录"}),
        });
        for node in graph.nodes {
            inventory.entries.insert(
                node.id.clone(),
                Entry {
                    node,
                    declaration: Value::Null,
                    call: None,
                    research_step: None,
                },
            );
        }
        for edge in graph.edges {
            inventory.link(&edge.from, &edge.to, &edge.relation);
        }
        for component in catalog.components() {
            let entry = inventory
                .entries
                .get_mut(&format!("component:{}", component.id))
                .ok_or_else(|| Fault::Runtime(format!("能力图缺少组件 {}", component.id)))?;
            entry.declaration =
                json!({"version":component.version,"non_authorities":component.non_authorities});
            entry.call = Some(recipes::Call::bare(vec![
                "component".into(),
                "catalog".into(),
                "--component".into(),
                component.id,
            ]));
        }
        for operation in catalog.operations() {
            let entry = inventory
                .entries
                .get_mut(&format!("operation:{}", operation.id))
                .ok_or_else(|| Fault::Runtime(format!("能力图缺少操作 {}", operation.id)))?;
            entry.declaration = json!(operation);
            entry.call = Some(recipes::operation(&operation));
            let variants = catalog.variants(&operation.id);
            if !variants.is_empty() {
                entry.declaration["variants"] = json!(variants);
            }
        }
        for schema in atlas_registry::entries() {
            let entry = inventory
                .entries
                .get_mut(&format!("schema:{}", schema.schema_id))
                .ok_or_else(|| Fault::Runtime(format!("能力图缺少类型 {}", schema.schema_id)))?;
            entry.declaration = json!({"schema_id":schema.schema_id,"registry_kind":schema.kind,"family":schema.family});
            entry.call = Some(recipes::Call::bare(vec![
                "schema".into(),
                "--kind".into(),
                schema.kind.into(),
            ]));
        }
        for rule in atlas_check::rules() {
            if let Some(entry) = inventory.entries.get_mut(&format!("rule:{}", rule.id)) {
                entry.declaration = json!({
                    "id":rule.id, "kind":rule.kind, "threshold":rule.threshold,
                    "remediation":rule.remediation,
                });
            }
        }
        if let Some(registry) = &registry {
            for entry in registry.entries() {
                inventory.backends(&entry.manifest, &entry.source, registry_dir.as_deref());
            }
        }
        let routes: Value = serde_json::from_str(include_str!("../../data/command_routes.json"))
            .map_err(|error| Fault::Runtime(error.to_string()))?;
        if let Some(routes) = routes["routes"].as_object() {
            for (name, rule) in routes {
                inventory.entry(
                    "command",
                    name,
                    rule.clone(),
                    Some(recipes::Call::bare(vec![name.clone(), "--help".into()])),
                );
            }
        }
        formulas::add(&mut inventory, methods.as_ref())?;
        inventory.workers(args);
        data::add(&mut inventory, args.flag("data"))?;
        inventory.adapters(args);
        let (root,collections,issues)=super::archive::collections(args)?;
        inventory.sources.insert("research_collections".into(),json!({
            "root":root,"count":collections.len(),"status":if issues.is_empty() {"loaded"} else {"partial"},"issues":issues}));
        for name in collections {
            let call=recipes::Call::bare(vec!["capability".into(),"artifacts".into(),name.clone(),
                "--work".into(),root.to_string_lossy().into_owned(),"--json".into()]);
            inventory.entry("collection",&name,json!({"root":root,"path":root.join(&name),
                "derive":{"archives":[{"collection":name,"work":root}]}}),Some(call));
        }
        Ok(inventory)
    }

    fn backends(
        &mut self,
        manifest: &atlas_backend::BackendManifest,
        source: &str,
        dir: Option<&Path>,
    ) {
        let backend_id = format!("backend:{}", manifest.id);
        if let Some(backend) = self.entries.get_mut(&backend_id) {
            backend.declaration = json!({"source":source,"manifest":manifest});
            backend.call = Some(recipes::backend_request(
                Some(manifest),
                (manifest.capabilities.len() == 1).then(|| &manifest.capabilities[0]),
                None,
                dir,
            ));
        }
        self.backend_ports(&backend_id, &manifest.protocol);
        for (position, capability) in manifest.capabilities.iter().enumerate() {
            let record = self.entry(
                "backend_capability",
                &format!("{}/{}", manifest.id, position),
                json!(capability),
                Some(recipes::backend(manifest, capability, dir)),
            );
            self.link(&backend_id, &record, "owns");
            self.backend_ports(&record, &capability.protocol);
            self.link(
                &record,
                &format!("quantity:{}", capability.quantity),
                "provides",
            );
            if let Some(quantity) = self
                .entries
                .get_mut(&format!("quantity:{}", capability.quantity))
            {
                quantity.declaration = json!({"quantity":capability.quantity});
                quantity.call = Some(recipes::backend_request(
                    None,
                    None,
                    Some(&capability.quantity),
                    dir,
                ));
            }
        }
    }

    fn backend_ports(&mut self, id: &str, protocol: &atlas_backend::ComponentProtocol) {
        if let Some(input) = protocol
            .input_schema
            .as_deref()
            .filter(|schema| !schema.is_empty())
        {
            let port = self.ensure_schema(input);
            self.link(&port, id, "consumes");
        }
        if let Some(output) = protocol
            .output_schema
            .as_deref()
            .filter(|schema| !schema.is_empty())
        {
            let port = self.ensure_schema(output);
            self.link(id, &port, "produces");
        }
    }

    fn workers(&mut self, args: &Args) {
        let (done, workers) = match worker_inventory::load(args).and_then(|done| {
            let mut workers = WorkerMetadata::from_index(&done)?;
            if let Some(rows)=done.get("mode_index") {
                workers.extend(WorkerMetadata::from_rows(rows)?);
            }
            Ok((done, workers))
        }) {
            Ok(discovery) => discovery,
            Err(error) => {
                self.sources.insert(
                    "worker".into(),
                    json!({"status":"missing","reason":error.to_string()}),
                );
                return;
            }
        };
        self.sources.insert(
            "worker".into(),
            json!({"status":"loaded","operations":workers.iter().filter(|w|w.mode.is_none()).count(),
                "modes":workers.iter().filter(|w|w.mode.is_some()).count()}),
        );
        for worker in workers {
            let (kind,label)=match &worker.mode {
                Some(mode)=>("worker_mode",format!("{}/{}",worker.name,mode)),
                None=>("worker",worker.name.clone()),
            };
            let id = self.entry(
                kind,
                &label,
                json!(worker),
                Some(recipes::worker(&worker, args)),
            );
            if worker.mode.is_some() {
                self.link(&format!("worker:{}",worker.name), &id,"offers");
            }
            for goal in &worker.goals {
                let goal_id=format!("goal:{goal}");
                if !self.entries.contains_key(&goal_id) {
                    self.entry("goal",goal,json!({"goal":goal}),Some(recipes::Call::bare(vec![
                        "agent".into(),"research".into(),"--goal".into(),goal.clone(),"--json".into()])));
                }
                self.link(&id,&goal_id,"answers");
            }
            if let Some(ports) = &worker.ports {
                for port in ports.inputs.values() {
                    let input = self.ensure_schema(&port.schema);
                    self.link(&input, &id, "consumes");
                }
                if let Some(schema) = &ports.output {
                    let output = self.ensure_schema(schema);
                    self.link(&id, &output, "produces");
                }
                if worker.entry.is_none() {
                    let step = recipes::worker_step(&worker, args);
                    if let Some(entry) = self.entries.get_mut(&id) {
                        entry.research_step = Some(step);
                    }
                }
            }
        }
        self.projections(&done, args);
        let model = &done["model_commands"];
        self.sources.insert(
            "model".into(),
            json!({"status":model["status"], "reason":model["reason"]}),
        );
        for group in ["modules", "api"] {
            for command in model[group].as_array().into_iter().flatten() {
                if let Some(name) = command["command"].as_str() {
                    self.entry(
                        "model",
                        name,
                        command.clone(),
                        Some(recipes::model(name, command, args, group == "api")),
                    );
                }
            }
        }
    }

    fn projections(&mut self, done: &Value, args: &Args) {
        let Some(rows) = done["projection_index"].as_array() else {
            self.sources.insert(
                "projections".into(),
                json!({
                    "status":"missing", "reason":"Worker 未提供 projection_index",
                }),
            );
            return;
        };
        self.sources.insert(
            "projections".into(),
            json!({"status":"loaded","count":rows.len()}),
        );
        for row in rows {
            let Some(name) = row["name"].as_str() else {
                continue;
            };
            let (call, view) = recipes::projection(name, row, args);
            let mut declaration =
                Value::Object(row["declaration"].as_object().cloned().unwrap_or_default());
            for field in ["module", "status", "reason"] {
                if let Some(value) = row.get(field) {
                    declaration[field] = value.clone();
                }
            }
            declaration["derive_view"] = view;
            let available = row["status"] == "declared";
            let id = self.entry("projection", name, declaration, available.then_some(call));
            if self.entries.contains_key("worker:forward_observe") {
                self.link("worker:forward_observe", &id, "offers");
            }
            if available {
                if let Some(schema) = row["declaration"]["output_schema"]
                    .as_str()
                    .filter(|schema| !schema.trim().is_empty())
                {
                    let output = self.ensure_schema(schema);
                    self.link(&id, &output, "produces");
                }
            }
        }
    }

    /// 适配器 manifest 的 `execution` 自述：判定与能力路由同一份（`atlas_capability::execution_verdict`）。
    ///
    /// 自述进不去执行路径的适配器照样列出来，`execution_path` 里带它自己的 `status` 与 `reason`；
    /// 不折成 false，也不替它补一个没给的原因。
    fn adapters(&mut self, args: &Args) {
        let declared = args
            .flag("adapters")
            .map(str::to_string)
            .or_else(|| std::env::var("ATLAS_ADAPTERS").ok())
            .filter(|path| !path.trim().is_empty());
        let Some(path) = declared else {
            self.sources.insert(
                "adapters".into(),
                json!({
                    "status": "missing",
                    "reason": "需要 --adapters、ATLAS_ADAPTERS 或 `atlas model adapters --out <文件>` 产出的适配器索引",
                }),
            );
            return;
        };
        let rows = match adapter_index_rows(Path::new(&path)) {
            Ok(rows) => rows,
            Err(reason) => {
                self.sources.insert(
                    "adapters".into(),
                    json!({"status": "missing", "reason": reason}),
                );
                return;
            }
        };
        self.sources.insert(
            "adapters".into(),
            json!({"status": "loaded", "path": path, "count": rows.len()}),
        );
        for row in rows {
            let name = row["name"]
                .as_str()
                .or_else(|| row["id"].as_str())
                .unwrap_or("?")
                .to_string();
            let manifest = row
                .get("extensions")
                .and_then(|extensions| extensions.get("adapter"))
                .cloned()
                .unwrap_or_else(|| row.clone());
            let execution = atlas_capability::execution_verdict(&manifest);
            self.entry(
                "adapter",
                &name,
                json!({
                    "name": name,
                    "index_status": row.get("status").cloned().unwrap_or(Value::Null),
                    "manifest": manifest,
                    "execution_path": execution,
                }),
                None,
            );
        }
    }

    fn find(&self, query: &str) -> Result<&Entry, Fault> {
        if let Some(entry) = self.entries.get(query) {
            return Ok(entry);
        }
        let mut matches = self
            .entries
            .values()
            .filter(|entry| entry.node.label == query);
        let first = matches.next().ok_or_else(|| {
            Fault::Usage(format!(
                "目录中找不到 {query}；使用 atlas capability inventory --query 查看可用声明"
            ))
        })?;
        if matches.next().is_some() {
            // Preserve the original graph shorthand for its existing namespaces.
            for kind in ["operation", "schema", "component", "rule"] {
                if let Some(entry) = self.entries.get(&format!("{kind}:{query}")) {
                    return Ok(entry);
                }
            }
            return Err(Fault::Usage(format!(
                "名称 {query} 有多个声明，请指定带前缀的 id"
            )));
        }
        Ok(first)
    }

    fn paths(&self, id: &str, depth: usize, backwards: bool) -> BTreeMap<String, Vec<String>> {
        let mut adjacent: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
        for (from, to, relation) in &self.links {
            if matches!(
                relation.as_str(),
                "consumes" | "produces" | "declares_value"
            ) {
                let (start, end) = if backwards { (to, from) } else { (from, to) };
                adjacent.entry(start).or_default().push(end);
            }
        }
        let mut paths = BTreeMap::new();
        let mut queue = VecDeque::from([(id, Vec::new())]);
        while let Some((start, path)) = queue.pop_front() {
            if path.len() == depth {
                continue;
            }
            for &target in adjacent.get(start).into_iter().flatten() {
                if target != id && !paths.contains_key(target) {
                    let mut route: Vec<String> = path.clone();
                    route.push(target.into());
                    paths.insert(target.into(), route.clone());
                    queue.push_back((target, route));
                }
            }
        }
        paths
    }
}

/// 读适配器索引：`atlas model adapters --out` 写出的数组、`{"components": […]}` 信封或单条记录。
fn adapter_index_rows(path: &Path) -> Result<Vec<Value>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| format!("读 {}：{error}", path.display()))?;
    let value: Value = serde_json::from_str(&text)
        .map_err(|error| format!("{} 不是合法 JSON：{error}", path.display()))?;
    let rows = match value {
        Value::Array(rows) => rows,
        Value::Object(mut object) => {
            match object
                .remove("components")
                .or_else(|| object.remove("adapters"))
            {
                Some(Value::Array(rows)) => rows,
                Some(_) => {
                    return Err(format!("{} 的 components/adapters 不是数组", path.display()))
                }
                None if object.contains_key("id") || object.contains_key("name") => {
                    vec![Value::Object(object)]
                }
                None => {
                    return Err(format!(
                        "{} 里没有适配器记录数组（components / adapters）",
                        path.display()
                    ))
                }
            }
        }
        _ => {
            return Err(format!(
                "{} 不是适配器索引（顶层既不是数组也不是对象）",
                path.display()
            ))
        }
    };
    Ok(rows)
}
pub(super) fn list(args: &Args) -> Result<(), Fault> {
    let inventory = Inventory::load(args)?;
    let query = args.flag("query").map(str::to_lowercase);
    let mut counts = BTreeMap::new();
    let entries: Vec<_> = inventory
        .entries
        .values()
        .filter(|entry| {
            *counts.entry(&entry.node.kind).or_insert(0usize) += 1;
            args.flag("kind")
                .map_or(true, |kind| entry.node.kind == kind)
                && query.as_deref().map_or(true, |query| {
                    entry.node.id.to_lowercase().contains(query)
                        || entry.declaration.to_string().to_lowercase().contains(query)
                })
        })
        .collect();
    jsonio::emit(
        args,
        &json!({"entries":entries,"counts":counts,"sources":inventory.sources}),
    )
}

pub(super) fn explain(args: &Args) -> Result<(), Fault> {
    let id = args.at(1, "目录节点 id")?;
    let depth = match args.flag("depth") {
        Some(raw) => raw
            .parse::<usize>()
            .map_err(|_| Fault::Usage("--depth 必须为非负整数".into()))?,
        None => 0usize,
    };
    let inventory = Inventory::load(args)?;
    let entry = inventory.find(id)?;
    let id = &entry.node.id;
    let incoming: Vec<_> = inventory
        .edge_rows()
        .filter(|edge| &edge.to == id)
        .collect();
    let outgoing: Vec<_> = inventory
        .edge_rows()
        .filter(|edge| &edge.from == id)
        .collect();
    let plan = (entry.node.kind == "schema").then(|| {
        json!({
            "argv":["atlas","capability","plan","--to",entry.node.label],
            "inputs":"--from / --named 或 --session；计划会报告缺失及约束。适用于原生类型化目录。",
        })
    });
    jsonio::emit(
        args,
        &json!({
            "node":entry.node,"declaration":entry.declaration,"call":entry.call,
            "research_step":entry.research_step,"incoming":incoming,"outgoing":outgoing,
            "dataflow":{"depth":depth, "upstream":inventory.paths(id, depth, true),
                        "downstream":inventory.paths(id, depth, false), "plan":plan},
            "sources":inventory.sources,
        }),
    )
}

pub(super) fn prepare(args: &Args) -> Result<(), Fault> {
    let id = args.at(1, "目录节点 id")?;
    let inventory = Inventory::load(args)?;
    let entry = inventory.find(id)?;
    let call = entry.call.as_ref().ok_or_else(|| {
        // 适配器自述「进不去执行路径」⇒ 能力面按它自己的 reason 具名拒绝。
        if entry.node.kind == "adapter" {
            let path = &entry.declaration["execution_path"];
            if path["enterable"].as_bool() == Some(false) {
                return Fault::Runtime(format!(
                    "{} 自述不能进执行路径（execution.status={}）：{}",
                    entry.node.id,
                    path["status"].as_str().unwrap_or("?"),
                    path["reason"]
                        .as_str()
                        .unwrap_or("（适配器没有给出 reason）"),
                ));
            }
        }
        Fault::Usage(format!(
            "{} 没有直接调用入口；请查看 capability explain 的相邻声明",
            entry.node.id
        ))
    })?;
    let report = call.prepare(args)?;
    jsonio::emit(
        args,
        &json!({"id":entry.node.id,"call":report,"research_step":entry.research_step}),
    )
}
