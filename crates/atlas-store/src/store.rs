//! 内容寻址产物库及其文件系统辅助。

use std::fs;
use std::path::{Path, PathBuf};

use serde::de::DeserializeOwned;
use serde::Serialize;
use serde_json::{json, Value};

use atlas_core::{BundleMeta, SnapshotManifest, SCHEMA_BUNDLE_SIDECAR};

use super::*;

/// 内容寻址产物库。
#[derive(Debug, Clone)]
pub struct Store {
    root: PathBuf,
}

impl Store {
    /// 打开（并在必要时创建）一个 store。
    pub fn open(root: impl AsRef<Path>) -> Result<Self> {
        let root = root.as_ref().to_path_buf();
        fs::create_dir_all(&root)?;
        Ok(Self { root })
    }

    /// store 根目录。
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// blob 的落盘位置：`objects/<hash[0:2]>/<hash>`。
    pub fn object_path(&self, digest: &Digest) -> Result<PathBuf> {
        validate_digest(digest)?;
        Ok(self
            .root
            .join("objects")
            .join(&digest.0[..2])
            .join(&digest.0))
    }

    /// 快照目录：`snapshots/<id>`。
    pub fn snapshot_dir(&self, id: &str) -> Result<PathBuf> {
        validate_snapshot_id(id)?;
        Ok(self.root.join("snapshots").join(id))
    }

    /// 快照清单文件：`snapshots/<id>/manifest.json`。
    pub fn snapshot_path(&self, id: &str) -> Result<PathBuf> {
        Ok(self.snapshot_dir(id)?.join("manifest.json"))
    }

    /// 写入不可变 blob，返回摘要。
    ///
    /// 已存在则不重写：内容寻址下同名即同内容，重写只会带来无谓的写放大。
    pub fn put_bytes(&self, bytes: &[u8]) -> Result<Digest> {
        let digest = Digest(sha256_hex(bytes));
        let path = self.object_path(&digest)?;
        if path.exists() {
            return Ok(digest);
        }
        write_file_atomic(&path, bytes)?;
        Ok(digest)
    }

    /// 读取 blob。
    pub fn get_bytes(&self, digest: &Digest) -> Result<Vec<u8>> {
        let path = self.object_path(digest)?;
        match fs::read(&path) {
            Ok(bytes) => Ok(bytes),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                Err(StoreError::NotFound(digest.0.clone()))
            }
            Err(err) => Err(err.into()),
        }
    }

    /// blob 是否已在库里。
    pub fn contains(&self, digest: &Digest) -> bool {
        self.object_path(digest)
            .map(|path| path.exists())
            .unwrap_or(false)
    }

    /// 写 JSON（紧凑编码）并返回摘要。
    pub fn put_json<T: Serialize>(&self, value: &T) -> Result<Digest> {
        let bytes = serde_json::to_vec(value)?;
        self.put_bytes(&bytes)
    }

    /// 按摘要读回 JSON。
    pub fn get_json<T: DeserializeOwned>(&self, digest: &Digest) -> Result<T> {
        let bytes = self.get_bytes(digest)?;
        Ok(serde_json::from_slice(&bytes)?)
    }

    /// 写 sidecar：摊平的元信息 + 值引用，返回值与 sidecar 各自的摘要。
    ///
    /// 元信息按 JSON 形态传入，函数只做一件事：把 `value` 换成值引用。
    /// 这样 CLI 可以直接把 worker 吐出来的 bundle JSON 存进库，不必先认识 atlas-core 的类型。
    ///
    /// 为什么值与 sidecar 分开存：值是大块二进制、元信息是小 JSON；
    /// 分开之后同一份值被多个 bundle 引用时只存一份，只改元信息也不会碰值。
    pub fn put_sidecar(&self, meta: &Value, value: &ValuePayload) -> Result<BundleRef> {
        let value_digest = self.put_bytes(&value.data)?;
        let mut sidecar = match meta {
            Value::Object(map) => map.clone(),
            _ => {
                return Err(StoreError::InvalidField(
                    "sidecar 元信息必须是 JSON 对象".to_string(),
                ))
            }
        };
        // sidecar 声明的是**它自己的**契约（PROTOCOL §2）：落盘形态只带 `value.digest`，
        // 与 wire 上的 `atlas.bundle/2`（值内联成 base64）形状不同 ⇒ 不能盖着 bundle 的名，
        // 否则闸门按 bundle/2 校验会把一个好产物判死。
        sidecar.insert(
            "schema".to_string(),
            json!(SCHEMA_BUNDLE_SIDECAR),
        );
        sidecar.insert(
            "value".to_string(),
            json!({
                "dtype": value.dtype,
                "shape": value.shape.clone(),
                "digest": value_digest.0.clone(),
            }),
        );
        let sidecar_digest = self.put_json(&Value::Object(sidecar))?;
        Ok(BundleRef {
            sidecar: sidecar_digest,
            value: value_digest,
        })
    }

    /// 写 bundle：元信息（atlas-core 的 `BundleMeta`）+ 值载荷，值与 sidecar 分开存。
    ///
    /// 载荷以调用方给的字节为准；`BundleMeta.value.data_base64` 只是 wire 形态，落盘时被摘要取代。
    pub fn put_bundle(&self, meta: &BundleMeta, value: &ValuePayload) -> Result<BundleRef> {
        // 声明与字节必须一致：sidecar 里记的 dtype/shape 是后来人解读字节的依据，
        // 两边对不上时，摘要再准也没用。
        if meta.value.dtype != value.dtype {
            return Err(StoreError::InvalidField(
                "值的 dtype 与 bundle 声明不一致".to_string(),
            ));
        }
        if meta.value.shape != value.shape {
            return Err(StoreError::InvalidField(
                "值的 shape 与 bundle 声明不一致".to_string(),
            ));
        }
        let mut meta_json = serde_json::to_value(meta)?;
        if let Some(obj) = meta_json.as_object_mut() {
            // 值在 sidecar 里只留摘要，字节单独存。
            obj.remove("value");
        }
        self.put_sidecar(&meta_json, value)
    }

    /// 读 sidecar 的 JSON 形态：校验器与 CLI 直接用这个，不必认识 atlas-core 的类型。
    pub fn get_sidecar_json(&self, sidecar_digest: &Digest) -> Result<Value> {
        self.get_json(sidecar_digest)
    }

    /// 读 sidecar 的类型化形态。
    pub fn get_sidecar(&self, sidecar_digest: &Digest) -> Result<BundleSidecar> {
        self.get_json(sidecar_digest)
    }

    /// 按 sidecar 的摘要取回值字节。
    pub fn get_bundle_value(&self, sidecar_digest: &Digest) -> Result<Vec<u8>> {
        let sidecar = self.get_sidecar_json(sidecar_digest)?;
        let digest = sidecar
            .get("value")
            .and_then(|value| value.get("digest"))
            .and_then(Value::as_str)
            .ok_or(StoreError::MissingField("value.digest"))?;
        self.get_bytes(&Digest(digest.to_string()))
    }

    /// 写快照清单文件，返回清单内容的摘要（便于做索引与比对）。
    ///
    /// 清单允许覆盖：同一个 id 更新一次是正常操作；但走原子写，避免读到半个 JSON。
    pub fn write_manifest_json(&self, id: &str, manifest: &Value) -> Result<Digest> {
        validate_manifest(manifest)?;
        let path = self.snapshot_path(id)?;
        let bytes = serde_json::to_vec_pretty(manifest)?;
        write_file_replace(&path, &bytes)?;
        Ok(Digest(sha256_hex(&bytes)))
    }

    /// 读快照清单的 JSON 形态。
    pub fn read_manifest_json(&self, id: &str) -> Result<Value> {
        let path = self.snapshot_path(id)?;
        match fs::read(&path) {
            Ok(bytes) => Ok(serde_json::from_slice(&bytes)?),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                Err(StoreError::NotFound(format!("snapshot:{id}")))
            }
            Err(err) => Err(err.into()),
        }
    }

    /// 写快照清单（类型化）。
    ///
    /// 清单 id 从序列化结果里取，不去假设 atlas-core 的字段结构；这样字段名微调时只改这一处。
    pub fn put_snapshot(&self, manifest: &SnapshotManifest) -> Result<Digest> {
        let value = serde_json::to_value(manifest)?;
        let id = value
            .get("snapshot_id")
            .and_then(Value::as_str)
            .or_else(|| value.get("id").and_then(Value::as_str))
            .ok_or(StoreError::MissingField("snapshot_id"))?;
        self.write_manifest_json(id, &value)
    }

    /// 读快照清单（类型化）。
    pub fn get_snapshot(&self, id: &str) -> Result<SnapshotManifest> {
        let value = self.read_manifest_json(id)?;
        Ok(serde_json::from_value(value)?)
    }

    /// 列出已有快照 id（按目录名排序）。
    pub fn list_snapshots(&self) -> Result<Vec<String>> {
        let dir = self.root.join("snapshots");
        if !dir.exists() {
            return Ok(Vec::new());
        }
        let mut ids = Vec::new();
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            if entry.path().is_dir() {
                if let Some(name) = entry.file_name().to_str() {
                    ids.push(name.to_string());
                }
            }
        }
        ids.sort();
        Ok(ids)
    }

    /// v1 条目（文件名）⇒ 摘要：在快照目录与库根的 `bundles/` 下找同名文件，按内容算摘要。
    ///
    /// 文件名会拼进路径，带分隔符的一律当作解析失败，不去猜它指向哪。
    fn resolve_v1_digest(&self, id: &str, name: &str) -> Option<Digest> {
        if name.contains('/') || name.contains('\\') || name.contains("..") {
            return None;
        }
        let bundles_dir = self.snapshot_dir(id).ok()?.join("bundles");
        let root_bundles = self.root.join("bundles");
        for dir in [&bundles_dir, &root_bundles] {
            let path = dir.join(name);
            if path.is_file() {
                if let Ok(bytes) = fs::read(&path) {
                    return Some(Digest(sha256_hex(&bytes)));
                }
            }
        }
        None
    }

    /// 读快照清单并**按 schema 决定迁移路径**（PROTOCOL §2：schema 字段决定迁移路径）。
    ///
    /// v1（`atlas.snapshot/1`）在这里迁移成 v2 的 `{key: digest}` 映射：
    /// 摘要按被引用文件的内容算，解析不出来就报错 —— 错的摘要比缺失更危险，
    /// 它会让引用指向别的东西。迁移只在内存里做，**不改盘上的清单**。
    pub fn read_manifest_migrated(&self, id: &str) -> Result<Value> {
        let raw = self.read_manifest_json(id)?;
        match raw.get("schema").and_then(Value::as_str) {
            Some(SCHEMA_SNAPSHOT_V2) => Ok(raw),
            Some(SCHEMA_SNAPSHOT_V1) => {
                migrate_v1_to_v2_with(&raw, |name| self.resolve_v1_digest(id, name))
            }
            Some(other) => Err(StoreError::UnsupportedSchema(other.to_string())),
            None => Err(StoreError::MissingField("schema")),
        }
    }

    /// 把库里的 v1 清单升级成 v2：摘要按被引用文件的内容算。
    ///
    /// 为什么先备份旧清单：迁移是单向的，写完新格式就再也看不到原来的文件名了。
    pub fn migrate_snapshot(&self, id: &str) -> Result<Value> {
        let old = self.read_manifest_json(id)?;
        let migrated = migrate_v1_to_v2_with(&old, |name| self.resolve_v1_digest(id, name))?;
        let path = self.snapshot_path(id)?;
        if path.exists() {
            let backup = self.snapshot_dir(id)?.join("manifest.v1.json");
            write_file_atomic(&backup, &serde_json::to_vec_pretty(&old)?)?;
        }
        self.write_manifest_json(id, &migrated)?;
        Ok(migrated)
    }
}

/// sha256 十六进制：唯一实现在 `atlas-digest`，这里只做转发以稳住既有调用方。
pub(crate) use atlas_digest::sha256_hex;

/// 是否是 64 位小写 hex。
pub(crate) fn is_hex64(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// 摘要必须是 64 位小写 hex。
///
/// 为什么要校验：摘要会拼进文件路径，脏输入等于任意路径写入。
fn validate_digest(digest: &Digest) -> Result<()> {
    if is_hex64(&digest.0) {
        Ok(())
    } else {
        Err(StoreError::InvalidDigest(digest.0.clone()))
    }
}

/// 快照 id 会变成目录名，所以要挡住路径穿越。
fn validate_snapshot_id(id: &str) -> Result<()> {
    let ok = !id.is_empty()
        && id != "."
        && id != ".."
        && !id.contains('/')
        && !id.contains('\\')
        && !id.chars().any(|c| c.is_control());
    if ok {
        Ok(())
    } else {
        Err(StoreError::InvalidField(format!("非法快照 id：{id}")))
    }
}

/// 清单必须能被迁移读懂：`schema` 是字符串，`bundles` 是 `{key: digest}` 映射。
///
/// 为什么写的时候就拦：清单一旦落盘就是别人（校验器、CLI）的输入，
/// 写入侧拦一次比每个读取方各写一遍判断便宜。
fn validate_manifest(manifest: &Value) -> Result<()> {
    let obj = manifest
        .as_object()
        .ok_or_else(|| StoreError::InvalidField("清单必须是 JSON 对象".to_string()))?;
    match obj.get("schema") {
        Some(Value::String(_)) => {}
        Some(_) => return Err(StoreError::InvalidField("schema 必须是字符串".to_string())),
        None => return Err(StoreError::MissingField("schema")),
    }
    match obj.get("bundles") {
        Some(Value::Object(map)) => {
            for (key, value) in map {
                let digest = value
                    .as_str()
                    .or_else(|| value.get("digest").and_then(Value::as_str))
                    .ok_or_else(|| {
                        StoreError::InvalidField(format!("bundles[{key}] 必须是摘要字符串"))
                    })?;
                if !is_hex64(digest) {
                    return Err(StoreError::InvalidDigest(digest.to_string()));
                }
            }
            Ok(())
        }
        Some(_) => Err(StoreError::InvalidField(
            "bundles 必须是 {key: digest} 映射".to_string(),
        )),
        None => Err(StoreError::MissingField("bundles")),
    }
}

/// 原子写：先写同目录临时文件再改名。
///
/// 为什么不直接 fs::write 覆盖：进程写到一半被杀会留下半个 JSON，
/// 而清单被截断比清单不存在更难排查。
fn write_file_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let file_name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "obj".to_string());
    let tmp = path.with_file_name(format!(".tmp-{}-{file_name}", std::process::id()));
    fs::write(&tmp, bytes)?;
    match fs::rename(&tmp, path) {
        Ok(()) => Ok(()),
        Err(err) => {
            let _ = fs::remove_file(&tmp);
            // 目标已存在时改名会失败；内容寻址下同名即同内容，视为成功。
            if path.exists() {
                Ok(())
            } else {
                Err(err.into())
            }
        }
    }
}

/// 覆盖写：Windows 上改名不能覆盖已存在的目标，所以先删再改名。
fn write_file_replace(path: &Path, bytes: &[u8]) -> Result<()> {
    if path.exists() {
        fs::remove_file(path)?;
    }
    write_file_atomic(path, bytes)
}
