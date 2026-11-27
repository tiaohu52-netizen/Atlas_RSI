//! 后端注册表：从目录装载 manifest、拒绝重复 id、把请求解析到能力。
//!
//! 解析只回答「谁能接」与「谁不能接、为什么」，不启动任何进程。
//! 启动与结果校验在 [`crate::exec`]；注册表本身不执行、不缓存、不补值。

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::contract::{
    BackendCapability, BackendManifest, BackendMatch, BackendMiss, BackendRequest,
    BackendSelection, CorpusSelector, ModelSelector,
};
use crate::SCHEMA_BACKEND_SELECTION;

/// 一条已装载的 manifest 及其来源。
#[derive(Debug, Clone, PartialEq)]
pub struct BackendEntry {
    /// 声明。
    pub manifest: BackendManifest,
    /// 来源（文件路径或 `<memory>`）。
    pub source: String,
}

/// 后端层错误。
#[derive(Debug, thiserror::Error)]
pub enum BackendError {
    /// 读文件失败。
    #[error("读 `{path}` 失败：{source}")]
    Io {
        /// 路径。
        path: String,
        /// 原始错误。
        source: std::io::Error,
    },
    /// JSON 解析失败。
    #[error("`{path}` 不是合法 backend manifest：{source}")]
    Json {
        /// 路径。
        path: String,
        /// 原始错误。
        source: serde_json::Error,
    },
    /// 声明不合格。
    #[error("`{path}` 的 manifest 不合格：{}", detail.join("；"))]
    Invalid {
        /// 路径。
        path: String,
        /// 全部违规。
        detail: Vec<String>,
    },
    /// 后端 id 重复。
    #[error("后端 id `{id}` 重复：`{first}` 与 `{second}`；id 必须全局唯一")]
    DuplicateId {
        /// 重复的 id。
        id: String,
        /// 先出现的来源。
        first: String,
        /// 后出现的来源。
        second: String,
    },
    /// 注册目标已存在且内容不同。
    #[error("注册目标 `{path}` 已存在且内容不同；确认要覆盖时加 --force")]
    Conflict {
        /// 目标路径。
        path: String,
    },
}

/// 一组后端声明。
#[derive(Debug, Clone, Default)]
pub struct BackendRegistry {
    entries: Vec<BackendEntry>,
}

impl BackendRegistry {
    /// 从一个目录装载全部 `*.json` manifest。
    ///
    /// 任何一份读不了 / 解析不了 / 不合格都会让装载失败：静默跳过一份坏声明，
    /// 会让「没有后端能算」看起来像「后端都说不能算」，两者不是一回事。
    pub fn load_dir(dir: &Path) -> Result<Self, BackendError> {
        let read_dir = fs::read_dir(dir).map_err(|source| BackendError::Io {
            path: dir.display().to_string(),
            source,
        })?;
        let mut paths: Vec<PathBuf> = Vec::new();
        for entry in read_dir {
            let entry = entry.map_err(|source| BackendError::Io {
                path: dir.display().to_string(),
                source,
            })?;
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            if path.extension().and_then(|ext| ext.to_str()) == Some("json") {
                paths.push(path);
            }
        }
        paths.sort();

        let mut manifests = Vec::with_capacity(paths.len());
        for path in paths {
            let source = path.display().to_string();
            let text = fs::read_to_string(&path).map_err(|source_err| BackendError::Io {
                path: source.clone(),
                source: source_err,
            })?;
            let manifest: BackendManifest =
                serde_json::from_str(&text).map_err(|source_err| BackendError::Json {
                    path: source.clone(),
                    source: source_err,
                })?;
            let violations = manifest.violations();
            if !violations.is_empty() {
                return Err(BackendError::Invalid {
                    path: source,
                    detail: violations,
                });
            }
            manifests.push((manifest, source));
        }
        Self::from_loaded(manifests)
    }

    /// 从内存里的声明构造（测试与上游直接调用）。
    pub fn from_manifests(manifests: Vec<BackendManifest>) -> Result<Self, BackendError> {
        let loaded: Vec<(BackendManifest, String)> = manifests
            .into_iter()
            .map(|manifest| (manifest, "<memory>".to_string()))
            .collect();
        Self::from_loaded(loaded)
    }

    fn from_loaded(loaded: Vec<(BackendManifest, String)>) -> Result<Self, BackendError> {
        let mut seen: BTreeMap<String, String> = BTreeMap::new();
        let mut entries = Vec::with_capacity(loaded.len());
        for (manifest, source) in loaded {
            let violations = manifest.violations();
            if !violations.is_empty() {
                return Err(BackendError::Invalid {
                    path: source,
                    detail: violations,
                });
            }
            if let Some(first) = seen.get(&manifest.id) {
                return Err(BackendError::DuplicateId {
                    id: manifest.id.clone(),
                    first: first.clone(),
                    second: source,
                });
            }
            seen.insert(manifest.id.clone(), source.clone());
            entries.push(BackendEntry { manifest, source });
        }
        Ok(Self { entries })
    }

    /// 全部条目（按分配置文件名排序）。
    pub fn entries(&self) -> &[BackendEntry] {
        &self.entries
    }

    /// 按 id 查条目。
    pub fn get(&self, id: &str) -> Option<&BackendEntry> {
        self.entries.iter().find(|entry| entry.manifest.id == id)
    }

    /// 指定后端能否承接这条请求；能则返回命中的能力，不能则返回原因。
    ///
    /// 这是 `resolve` 的单后端版本：调用方已经知道要找谁时，不必先构造
    /// 全表选择再筛。`available=false` 与能力缺口都会在这里被拒绝。
    pub fn covers(
        &self,
        backend_id: &str,
        request: &BackendRequest,
    ) -> Result<BackendCapability, String> {
        let entry = self
            .entries
            .iter()
            .find(|entry| entry.manifest.id == backend_id)
            .ok_or_else(|| format!("注册表里没有 id `{backend_id}`"))?;
        match_entry(entry, request).cloned()
    }

    /// 解析一条请求：返回全部匹配与全部缺失原因。
    pub fn resolve(&self, request: &BackendRequest) -> BackendSelection {
        let identity = request.identity();
        let mut matches = Vec::new();
        let mut misses = Vec::new();
        let explicit = !request.backend.trim().is_empty();
        let mut target_seen = false;

        for entry in &self.entries {
            if explicit && entry.manifest.id != request.backend {
                continue;
            }
            target_seen = true;
            match match_entry(entry, request) {
                Ok(capability) => matches.push(BackendMatch {
                    backend: entry.manifest.id.clone(),
                    kind: entry.manifest.kind.clone(),
                    transport: entry.manifest.transport.kind.clone(),
                    quantity: capability.quantity.clone(),
                    pathway: request.pathway.clone(),
                    units: capability.units.clone(),
                    required_parameters: capability.required_parameters.clone(),
                    available: entry.manifest.available,
                    source: entry.source.clone(),
                }),
                Err(reason) => misses.push(BackendMiss {
                    backend: entry.manifest.id.clone(),
                    reason,
                }),
            }
        }

        if explicit && !target_seen {
            misses.push(BackendMiss {
                backend: request.backend.clone(),
                reason: format!(
                    "注册表里没有 id `{}`；请先 register，或把请求的 backend 留空让 Atlas 解析",
                    request.backend
                ),
            });
        }

        BackendSelection {
            schema: SCHEMA_BACKEND_SELECTION.to_string(),
            identity,
            ok: !matches.is_empty(),
            matches,
            misses,
        }
    }
}

/// 解析一条请求到某一个条目；成功时返回命中的能力。
fn match_entry<'a>(
    entry: &'a BackendEntry,
    request: &BackendRequest,
) -> Result<&'a BackendCapability, String> {
    let manifest = &entry.manifest;
    if manifest.available == Some(false) {
        return Err("manifest 标记 available=false；需要先安装 / 启用该后端".to_string());
    }
    let candidates: Vec<&BackendCapability> = manifest
        .capabilities
        .iter()
        .filter(|capability| capability.quantity == request.quantity)
        .collect();
    if candidates.is_empty() {
        let mut declared: Vec<&str> = manifest
            .capabilities
            .iter()
            .map(|capability| capability.quantity.as_str())
            .collect();
        declared.sort_unstable();
        declared.dedup();
        return Err(format!(
            "未声明 quantity `{}`；本后端声明了 {:?}",
            request.quantity, declared
        ));
    }

    let mut first_problem: Option<String> = None;
    for capability in candidates {
        match capability_problem(capability, manifest, request) {
            None => return Ok(capability),
            Some(problem) => {
                if first_problem.is_none() {
                    first_problem = Some(problem);
                }
            }
        }
    }
    Err(first_problem
        .unwrap_or_else(|| format!("quantity `{}` 的声明无法接受这条请求", request.quantity)))
}

fn capability_problem(
    capability: &BackendCapability,
    manifest: &BackendManifest,
    request: &BackendRequest,
) -> Option<String> {
    if !capability.pathways.is_empty()
        && !capability
            .pathways
            .iter()
            .any(|pathway| pathway == &request.pathway)
    {
        return Some(format!(
            "capability `{}` 只接受 pathway {:?}；请求是 `{}`",
            capability.quantity, capability.pathways, request.pathway
        ));
    }

    let missing: Vec<&str> = capability
        .required_parameters
        .iter()
        .map(|name| name.as_str())
        .filter(|name| !request.params.contains_key(*name))
        .collect();
    if !missing.is_empty() {
        return Some(format!(
            "capability `{}` 缺少必填参数 {:?}；请写进 request.params",
            capability.quantity, missing
        ));
    }

    if let Some(want) = &request.unit {
        if !capability.units.is_empty() && !capability.units.iter().any(|unit| unit == want) {
            let units: Vec<&str> = capability.units.iter().map(|unit| unit.as_str()).collect();
            return Some(format!(
                "capability `{}` 只能返回单位 {:?}；请求要 `{}`",
                capability.quantity,
                units,
                want.as_str()
            ));
        }
    }

    let models: &[ModelSelector] = if capability.models.is_empty() {
        &manifest.models
    } else {
        &capability.models
    };
    if !models.is_empty()
        && !models
            .iter()
            .any(|selector| model_selector_matches(selector, request))
    {
        let accepted: Vec<String> = models.iter().map(ModelSelector::describe).collect();
        return Some(format!(
            "模型不匹配：后端接受 {:?}；请求 model id=`{}` format=`{}` uri=`{}`",
            accepted,
            request.model.id,
            request.model.format.as_deref().unwrap_or(""),
            request.model.uri.as_deref().unwrap_or("")
        ));
    }

    let corpora: &[CorpusSelector] = if capability.corpora.is_empty() {
        &manifest.corpora
    } else {
        &capability.corpora
    };
    if !corpora.is_empty() {
        let Some(corpus) = &request.corpus else {
            return Some(format!(
                "capability `{}` 需要 corpus，但请求没有提供",
                capability.quantity
            ));
        };
        if !corpora
            .iter()
            .any(|selector| corpus_selector_matches(selector, corpus))
        {
            let accepted: Vec<String> = corpora.iter().map(CorpusSelector::describe).collect();
            return Some(format!(
                "语料不匹配：后端接受 {:?}；请求 corpus id=`{}` format=`{}` language=`{}`",
                accepted,
                corpus.id,
                corpus.format.as_deref().unwrap_or(""),
                corpus.language.as_deref().unwrap_or("")
            ));
        }
    }

    None
}

fn model_selector_matches(selector: &ModelSelector, request: &BackendRequest) -> bool {
    if let Some(id) = &selector.id {
        if id != &request.model.id {
            return false;
        }
    }
    if let Some(format) = &selector.format {
        if request.model.format.as_deref() != Some(format.as_str()) {
            return false;
        }
    }
    if let Some(prefix) = &selector.uri_prefix {
        match &request.model.uri {
            Some(uri) if uri.starts_with(prefix) => {}
            _ => return false,
        }
    }
    meta_subset(&selector.meta, &request.model.meta)
}

fn corpus_selector_matches(selector: &CorpusSelector, corpus: &crate::CorpusRef) -> bool {
    if let Some(id) = &selector.id {
        if id != &corpus.id {
            return false;
        }
    }
    if let Some(format) = &selector.format {
        if corpus.format.as_deref() != Some(format.as_str()) {
            return false;
        }
    }
    if let Some(language) = &selector.language {
        if corpus.language.as_deref() != Some(language.as_str()) {
            return false;
        }
    }
    if let Some(prefix) = &selector.uri_prefix {
        match &corpus.uri {
            Some(uri) if uri.starts_with(prefix) => {}
            _ => return false,
        }
    }
    meta_subset(&selector.meta, &corpus.meta)
}

fn meta_subset(want: &BTreeMap<String, Value>, have: &serde_json::Map<String, Value>) -> bool {
    want.iter().all(|(key, value)| have.get(key) == Some(value))
}

/// 把一份 manifest 注册到目录：文件名固定为 `<id>.json`。
///
/// 内容完全相同 → 不重写（返回 `false`）；内容不同且没有 `force` → 拒绝覆盖。
/// 返回 `(目标路径, 是否写入)`。
pub fn register_manifest(
    dir: &Path,
    manifest: &BackendManifest,
    force: bool,
) -> Result<(PathBuf, bool), BackendError> {
    let violations = manifest.violations();
    if !violations.is_empty() {
        return Err(BackendError::Invalid {
            path: manifest.id.clone(),
            detail: violations,
        });
    }
    fs::create_dir_all(dir).map_err(|source| BackendError::Io {
        path: dir.display().to_string(),
        source,
    })?;
    let target = dir.join(format!("{}.json", manifest.id));
    if target.exists() {
        let existing = fs::read_to_string(&target)
            .ok()
            .and_then(|text| serde_json::from_str::<BackendManifest>(&text).ok());
        if existing.as_ref() == Some(manifest) {
            return Ok((target, false));
        }
        if !force {
            return Err(BackendError::Conflict {
                path: target.display().to_string(),
            });
        }
    }
    let text = serde_json::to_string_pretty(manifest).map_err(|source| BackendError::Json {
        path: target.display().to_string(),
        source,
    })?;
    fs::write(&target, format!("{text}\n")).map_err(|source| BackendError::Io {
        path: target.display().to_string(),
        source,
    })?;
    Ok((target, true))
}

#[cfg(test)]
mod tests;
