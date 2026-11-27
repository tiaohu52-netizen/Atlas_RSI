//! 分片执行：把派发包按后端能力切成 shard，逐个 exec 后合并。
//!
//! 落地的 实现依赖 `atlas_compute::shard / build_shard / merge_shards`：  - 切分只发生在 `needs_backend` 节点上，片间没有未解析依赖； - 每片从声明覆盖其输出的后端里按稳定顺序选取； 自动分片还要求声明支持分片协议； - 分片结果缺输出 / 内外不一致由 `merge_shards` 记 `error` 并指名，不静默通过； - `--cache <dir>` 按内容寻址复用执行结果（键 = backend + manifest + 规范化载荷）。 这里不复制 `compute` 的覆盖判定与错误文案：`backend_coverage` 从 `compute.rs` 复用，单后端的整包执行也走同一个 [`exec_backend`]。

use crate::backend;
use crate::{Args, Fault};
use atlas_backend::exec;
use atlas_backend::registry::BackendEntry;
use atlas_compute::{
    build_shard, merge_shards, Computation, ComputationDispatch, ComputationResult, Evaluation,
    ExecutionReceipt, ShardOutcome, SCHEMA_COMPUTATION_RESULT, SCHEMA_COMPUTATION_SHARD,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

/// 分片执行：把派发包按后端能力切成 shard，逐个 exec 后合并。
///
/// `allowed` 是 `--backend id1,id2` 给出的候选集合；`None` 表示不限定。
pub(super) fn run_shards(
    args: &Args,
    computation: &Computation,
    evaluation: &Evaluation,
    dispatch: &ComputationDispatch,
    allowed: Option<&[String]>,
) -> Result<ComputationResult, Fault> {
    let registry = backend::load_registry(&backend::registry_dir(args)?)?;
    let shards = atlas_compute::shard(dispatch).map_err(Fault::Runtime)?;
    // 在启动任何执行器之前，先确认每一片都有明确的后端及可序列化载荷。
    // 否则后面某片缺能力时，前面已经开始了不可撤回的外部测量。
    let mut assignments = Vec::with_capacity(shards.shards.len());
    for (position, shard) in shards.shards.iter().enumerate() {
        let scoped: Vec<_> = computation
            .outputs
            .iter()
            .filter(|output| shard.nodes.iter().any(|node| node == &output.node))
            .collect();
        if scoped.is_empty() {
            return Err(Fault::Runtime(format!(
                "分片 `{}` 没有声明输出可派发（这是 Atlas 的 bug）",
                shard.id
            )));
        }
        let mut full = Vec::new();
        let mut notes = Vec::new();
        for entry in registry.entries() {
            if let Some(ids) = allowed {
                if !ids.iter().any(|id| id == &entry.manifest.id) {
                    continue;
                }
            } else if !supports_shards(entry) {
                notes.push(format!(
                    "{}：未声明支持 {SCHEMA_COMPUTATION_SHARD}",
                    entry.manifest.id
                ));
                continue;
            }
            let coverage = super::backend_coverage(&registry, entry, computation, &scoped);
            if coverage.is_full() {
                full.push(entry.manifest.id.clone());
            } else {
                notes.push(format!("{}：{}", entry.manifest.id, coverage.gaps_text()));
            }
        }
        if full.is_empty() {
            return Err(Fault::Runtime(format!(
                "分片 `{}`（{} 条输出）没有后端能全覆盖：\n  {}",
                shard.id,
                scoped.len(),
                notes.join("\n  ")
            )));
        }
        full.sort();
        let backend_id = full[position % full.len()].clone();
        let entry = registry
            .get(&backend_id)
            .ok_or_else(|| {
                Fault::Runtime(format!(
                    "后端 `{backend_id}` 在装载后消失（这是 Atlas 的 bug）"
                ))
            })?
            .clone();
        let packet = build_shard(dispatch, &shard.id).map_err(Fault::Runtime)?;
        let payload = serde_json::to_vec(&packet).map_err(|err| {
            Fault::Runtime(format!(
                "分片包 `{}`（{SCHEMA_COMPUTATION_SHARD}）序列化失败：{err}",
                shard.id
            ))
        })?;
        let request_digest = ExecutionReceipt::request_digest(&packet);
        let inputs_digest = ExecutionReceipt::resolved_inputs_digest(&shard.resolved_inputs);
        assignments.push((shard, entry, payload, request_digest, inputs_digest));
    }

    let mut outcomes = Vec::new();
    let mut cache_notes: Vec<Value> = Vec::new();
    let mut cache_misses = 0usize;
    for (shard, entry, payload, request_digest, inputs_digest) in assignments {
        let backend_id = entry.manifest.id.clone();
        let run = exec_backend(
            args,
            &entry,
            &payload,
            Some(&shard.id),
            &request_digest,
            &inputs_digest,
        )?;
        if let Some(key) = run.cache_key.as_ref() {
            if !run.cache_hit {
                cache_misses += 1;
            }
            cache_notes.push(json!({
                "shard": shard.id,
                "backend": backend_id,
                "cache_key": key,
                "hit": run.cache_hit,
            }));
        }
        eprintln!(
            "[shard] {} → {}（exit={}，{} ms{}）",
            shard.id,
            backend_id,
            run.exit_code
                .map(|code| code.to_string())
                .unwrap_or_else(|| "-".to_string()),
            run.elapsed_ms,
            if run.cache_hit { "，cache hit" } else { "" }
        );
        outcomes.push(ShardOutcome {
            backend: backend_id,
            shard_id: shard.id.clone(),
            result: run.result,
            elapsed_ms: Some(run.elapsed_ms),
        });
    }

    let mut merged = merge_shards(dispatch, evaluation, &outcomes).map_err(Fault::Runtime)?;
    if !cache_notes.is_empty() {
        merged
            .meta
            .insert("cache".to_string(), Value::Array(cache_notes));
        merged
            .provenance
            .meta
            .insert("cache_hit".to_string(), Value::Bool(cache_misses == 0));
    }
    Ok(merged)
}

/// 自动派发只相信后端显式声明的输入协议；旧后端不被猜成分片执行器。
pub(super) fn supports_shards(entry: &BackendEntry) -> bool {
    entry
        .manifest
        .meta
        .get("dispatch_schemas")
        .and_then(Value::as_array)
        .is_some_and(|schemas| {
            schemas
                .iter()
                .any(|schema| schema.as_str() == Some(SCHEMA_COMPUTATION_SHARD))
        })
}

/// 一次外部执行的产出（结果 + 审计信息）。
pub(super) struct BackendRun {
    /// 外部回传的结果。
    pub(super) result: ComputationResult,
    /// 实际耗时（毫秒）；缓存命中为 0。
    pub(super) elapsed_ms: u64,
    /// 子进程退出码；缓存命中为 `None`。
    pub(super) exit_code: Option<i32>,
    /// 是否命中内容寻址缓存。
    pub(super) cache_hit: bool,
    /// 缓存键；未给 `--cache` 时为 `None`。
    pub(super) cache_key: Option<String>,
}

/// 执行一条 JSON 派发载荷；给了 `--cache <dir>` 时按内容寻址复用结果。
pub(super) fn exec_backend(
    args: &Args,
    entry: &BackendEntry,
    payload: &[u8],
    shard_id: Option<&str>,
    request_digest: &str,
    inputs_digest: &str,
) -> Result<BackendRun, Fault> {
    let bound = backend::execution_entry(entry)?;
    let entry = bound.as_ref();
    let backend_id = entry.manifest.id.as_str();
    let cache_dir = args.flag("cache").map(std::path::PathBuf::from);
    let cache_key = cache_dir.as_ref().map(|_| cache_key(entry, payload));
    if let (Some(dir), Some(key)) = (cache_dir.as_ref(), cache_key.as_ref()) {
        let path = dir.join(format!("{key}.json"));
        if path.exists() {
            let text = std::fs::read_to_string(&path).map_err(|err| {
                Fault::Runtime(format!("读缓存 `{}` 失败：{err}", path.display()))
            })?;
            let value: Value = serde_json::from_str(&text).map_err(|err| {
                Fault::Runtime(format!("缓存 `{}` 不是 JSON：{err}", path.display()))
            })?;
            let mut result = atlas_compute::load_result(&value).map_err(|err| {
                Fault::Runtime(format!(
                    "缓存 `{}` 不是 {SCHEMA_COMPUTATION_RESULT}：{err}",
                    path.display()
                ))
            })?;
            result
                .meta
                .insert("cache_hit".to_string(), Value::Bool(true));
            result
                .meta
                .insert("cache_key".to_string(), Value::String(key.clone()));
            result
                .provenance
                .meta
                .insert("cache_hit".to_string(), Value::Bool(true));
            result
                .provenance
                .meta
                .insert("cache_key".to_string(), Value::String(key.clone()));
            // 缓存键刻意忽略易变的 provenance，因此命中时回执仍绑定旧请求摘要。
            // 把同一内容请求的回执重绑到当前摘要，并留下 cache_rebound 痕迹；
            // outputs_digest 仍由缓存结果本身校验，不能借重绑改写载荷。
            if let Some(receipt) = result.provenance.receipt.as_mut() {
                receipt.request_digest = request_digest.to_string();
                receipt.inputs_digest = inputs_digest.to_string();
                receipt
                    .meta
                    .insert("cache_rebound".to_string(), Value::Bool(true));
            }
            eprintln!(
                "[cache] hit `{backend_id}`{} key={key}",
                shard_id
                    .map(|id| format!(" shard={id}"))
                    .unwrap_or_default()
            );
            return Ok(BackendRun {
                result,
                elapsed_ms: 0,
                exit_code: None,
                cache_hit: true,
                cache_key: Some(key.clone()),
            });
        }
    }

    let timeout = backend::timeout_of(args)?;
    let capture = exec::run(&entry.manifest, payload, timeout).map_err(|failure| {
        let tail = failure.stderr_tail.trim();
        let tail = if tail.is_empty() {
            String::new()
        } else {
            format!("；stderr 尾部：{}", super::head(tail, 800))
        };
        Fault::Runtime(format!(
            "外部执行器 `{backend_id}` 失败：{}{tail}",
            failure.reason
        ))
    })?;

    let trimmed = capture.stdout.trim();
    if trimmed.is_empty() {
        return Err(Fault::Runtime(format!(
            "外部执行器 `{backend_id}` 的 stdout 为空；exec 后端必须在 stdout 写一条 {SCHEMA_COMPUTATION_RESULT} JSON，日志走 stderr"
        )));
    }
    let value: Value = serde_json::from_str(trimmed).map_err(|err| {
        Fault::Runtime(format!(
            "外部执行器 `{backend_id}` 的 stdout 不是 JSON：{err}；stdout 头部：`{}`",
            super::head(trimmed, 512)
        ))
    })?;
    let external = atlas_compute::load_result(&value).map_err(|err| {
        Fault::Runtime(format!(
            "外部执行器 `{backend_id}` 的 stdout 不是 {SCHEMA_COMPUTATION_RESULT}：{err}；stdout 头部：`{}`",
            super::head(trimmed, 512)
        ))
    })?;

    if let (Some(dir), Some(key)) = (cache_dir.as_ref(), cache_key.as_ref()) {
        std::fs::create_dir_all(dir).map_err(|err| {
            Fault::Runtime(format!("创建缓存目录 `{}` 失败：{err}", dir.display()))
        })?;
        let path = dir.join(format!("{key}.json"));
        let bytes = serde_json::to_vec(&external)
            .map_err(|err| Fault::Runtime(format!("缓存结果序列化失败：{err}")))?;
        std::fs::write(&path, bytes)
            .map_err(|err| Fault::Runtime(format!("写缓存 `{}` 失败：{err}", path.display())))?;
        eprintln!(
            "[cache] miss `{backend_id}`{} → {key}",
            shard_id
                .map(|id| format!(" shard={id}"))
                .unwrap_or_default()
        );
    }

    Ok(BackendRun {
        result: external,
        elapsed_ms: capture.elapsed_ms,
        exit_code: capture.exit_code,
        cache_hit: false,
        cache_key,
    })
}

/// 缓存键 = backend id + manifest + 规范化派发载荷的 SHA-256。
///
/// 载荷里的 `elapsed_ms` 是每次运行的波动值，不能进入键：否则同一输入永远
/// 命中不了。其余字段（子图、参数、resolved inputs、测量身份）逐字节参与。
fn cache_key(entry: &BackendEntry, payload: &[u8]) -> String {
    let manifest = serde_json::to_vec(&entry.manifest).unwrap_or_default();
    let canonical = canonical_payload(payload);
    let mut hasher = Sha256::new();
    hasher.update(b"atlas.backend_cache/1\0");
    hasher.update(entry.manifest.id.as_bytes());
    hasher.update(b"\0");
    hasher.update(&manifest);
    hasher.update(b"\0");
    hasher.update(&canonical);
    hex::encode(hasher.finalize())
}

/// 去掉不影响结果的波动字段（递归删除 `elapsed_ms`）。
fn canonical_payload(payload: &[u8]) -> Vec<u8> {
    let Ok(mut value) = serde_json::from_slice::<Value>(payload) else {
        return payload.to_vec();
    };
    strip_elapsed(&mut value);
    serde_json::to_vec(&value).unwrap_or_else(|_| payload.to_vec())
}

/// 递归删除不影响结果的波动字段。
fn strip_elapsed(value: &mut Value) {
    match value {
        Value::Object(map) => {
            map.remove("elapsed_ms");
            for (_, inner) in map.iter_mut() {
                strip_elapsed(inner);
            }
        }
        Value::Array(items) => {
            for item in items.iter_mut() {
                strip_elapsed(item);
            }
        }
        _ => {}
    }
}
