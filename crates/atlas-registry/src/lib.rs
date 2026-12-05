//! atlas-registry —— **唯一的契约注册表**。
//!
//! 每种产物的 kind 名单、`(kind, schema id)` 对照表和 JSON Schema 都由**拥有该
//! 类型的 crate** 提供；注册表只把它们合并成一张表，供 `atlas schema` 与
//! `atlas check` 消费，不复制任何类型定义。
//!
//! 为什么必须只有一张合并表：以前每个入口各自写一份分发顺序，表一多就会漂——
//! 某个 crate 加了 schema 而入口没加，产物就被判成 `unknown` 并降级，而降级会把
//! 「没校验」伪装成「跑过了」。
//!
//! 新增一个 schema 家族 = 在 [`families()`] 里加一行（外加工具清单里的一条依赖）。
//! 家族的 kind 名单与对照表是否一致、每个 kind 能否生成 schema、每个 schema id
//! 能否反查回 kind，都由本文件的测试守住；缺任何一条是测试失败，不是静默降级。
//!
//! 为什么注册表不依赖 atlas-check / atlas-cli：依赖方向必须单向，
//! 否则注册表会变成第二个入口，或者把校验逻辑拖进契约层。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::sync::OnceLock;

use serde_json::Value;

/// 一条注册项。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchemaEntry {
    /// 产物 kind（`bundle` / `model_space` / ...）。
    pub kind: &'static str,
    /// schema 标识（`atlas.bundle/2`）。
    pub schema_id: &'static str,
    /// 拥有该 kind 的 crate 家族（`core` / `prescribe` / ...）。
    pub family: &'static str,
}

/// 一个 schema 家族：声明的 kind、`(kind, schema id)` 对照表与由类型生成 schema 的
/// 函数。三样都由拥有类型的 crate 给出，注册表不代填。
pub struct Family {
    /// 家族名，即拥有该 kind 的 crate；写进 `SchemaEntry::family` 与 `atlas schema --list`。
    pub name: &'static str,
    /// 该 crate 声明的全部 kind。
    pub kinds: &'static [&'static str],
    /// 该 crate 的 `(kind, schema id)` 对照表。
    pub ids: &'static [(&'static str, &'static str)],
    /// 由类型生成该 kind 的 JSON Schema；未知返回 `None`。
    pub schema_of: fn(&str) -> Option<Value>,
    /// 由 schema id 反查 kind；未知返回 `None`。
    pub kind_of_schema: fn(&str) -> Option<&'static str>,
    /// 该 crate 仍承认的**历史版本** `(kind, schema id)` 表（如 `bundle` 的 `/1`）。
    ///
    /// 这些 id 不在 [`Family::ids`] 里：结构已由新版 schema 覆盖（或按版本分派），
    /// 但识别入口必须留在拥有它的 crate。导出它们是为了让消费侧（Python 生成表）
    /// 不必自写历史 id——名单只在 Rust 声明一次。
    pub aliases: &'static [(&'static str, &'static str)],
}

/// `atlas-core` 用 `try_schema_of`（返回 `Result`），其余家族返回 `Option`；
/// 在这里对齐成同一种签名，注册表不记住这个差别。
fn core_schema_of(kind: &str) -> Option<Value> {
    atlas_core::try_schema_of(kind).ok()
}

/// 全部 schema 家族。**新增 crate 只需要在这里加一行。**
///
/// 顺序只影响 `atlas schema --list` 的打印次序；kind 与 schema id 的全局唯一性由
/// 本模块的测试守住，所以分发不需要顺序。
mod families_a;
mod families_b;

use families_a::FAMILIES_A;
use families_b::FAMILIES_B;

fn families() -> impl Iterator<Item = &'static Family> {
    FAMILIES_A.iter().chain(FAMILIES_B.iter())
}

/// 参与合并的家族名（`atlas schema --list` 的 family 列取值集合）。
pub fn family_names() -> Vec<&'static str> {
    families().map(|family| family.name).collect()
}

fn entries_owned() -> Vec<SchemaEntry> {
    let mut out = Vec::new();
    let mut kinds: std::collections::BTreeMap<&'static str, (&'static str, &'static str)> =
        std::collections::BTreeMap::new();
    let mut ids: std::collections::BTreeMap<&'static str, (&'static str, &'static str)> =
        std::collections::BTreeMap::new();
    for family in families() {
        for (kind, schema_id) in family.ids {
            if let Some((existing_id, existing_family)) = kinds.get(kind) {
                panic!(
                    "duplicate schema kind `{kind}`: `{existing_family}` declares `{existing_id}`, `{}` declares `{schema_id}`",
                    family.name
                );
            }
            if let Some((existing_kind, existing_family)) = ids.get(schema_id) {
                panic!(
                    "duplicate schema id `{schema_id}`: `{existing_family}` kind `{existing_kind}`, `{}` kind `{kind}`",
                    family.name
                );
            }
            kinds.insert(kind, (schema_id, family.name));
            ids.insert(schema_id, (kind, family.name));
            out.push(SchemaEntry {
                kind,
                schema_id,
                family: family.name,
            });
        }
    }
    out
}

/// 各家族承认的**历史版本** `(kind, schema id)` 全表。
///
/// 为什么要把它们导出：消费侧（如 Python 生成表）需要读写旧产物，但 PY-7 禁止它
/// 自定版本号。名单只在拥有该类型的 crate 里声明一次，这里只做合并——和
/// [`entries`] 对当前版本做的事一样。
pub fn alias_ids() -> Vec<(&'static str, &'static str)> {
    let mut out = Vec::new();
    for family in families() {
        out.extend_from_slice(family.aliases);
    }
    out
}

/// 一个产物 id 的来源档位。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdState {
    /// 当前版本（注册表里的 `(kind, schema id)`）。
    Current,
    /// 拥有该类型的 crate 仍承认的历史版本。
    Alias,
    /// 已识别但**没有 Rust 类型契约**的旧格式 id。
    Legacy,
}

impl IdState {
    /// `atlas schema --versions` 的 state 列取值。
    pub fn as_str(self) -> &'static str {
        match self {
            IdState::Current => "current",
            IdState::Alias => "alias",
            IdState::Legacy => "legacy",
        }
    }
}

/// `(名称, 版本)` → schema id 的一条可寻址记录。
///
/// 为什么需要它而不只是 [`entries`]：消费侧（Python 生成表）要能读写**特定版本**的
/// 产物，而 PY-7 禁止它自己写 `atlas.x/N` 这种字面量。这张表把三个来源（当前、
/// 家族别名、legacy 名单）合成一个按版本寻址的视图，名字与版本都只在 Rust 声明一次。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VersionedId {
    /// schema id 去掉 `atlas.` 前缀与 `/版本` 后缀之后的名称（`bundle`、`capture.taps`）。
    pub name: String,
    /// `/N` 里的版本号。
    pub version: u32,
    /// 完整 schema id。
    pub schema_id: String,
    /// 来源档位。
    pub state: IdState,
    /// 拥有该 id 的家族；legacy 没有 Rust 类型契约，因此没有家族（`None`）。
    pub family: Option<&'static str>,
}

fn split_id(schema: &str) -> Option<(String, u32)> {
    let (rest, version) = schema.rsplit_once('/')?;
    let name = rest.strip_prefix("atlas.")?;
    Some((name.to_string(), version.parse().ok()?))
}

/// 全部可寻址的产物 id（当前 + 别名 + legacy），按名称、版本排序。
///
/// 同一 `(名称, 版本)` 出现两个不同 id 是注册表自身的矛盾，由本模块的测试守住；
/// 这里不做去重兜底——静默挑一个会把矛盾藏起来。
pub fn versioned_ids() -> Vec<VersionedId> {
    let mut out = Vec::new();
    for entry in entries() {
        if let Some((name, version)) = split_id(entry.schema_id) {
            out.push(VersionedId {
                name,
                version,
                schema_id: entry.schema_id.to_string(),
                state: IdState::Current,
                family: Some(entry.family),
            });
        }
    }
    for (kind, schema) in alias_ids() {
        if let Some((name, version)) = split_id(schema) {
            out.push(VersionedId {
                name,
                version,
                schema_id: schema.to_string(),
                state: IdState::Alias,
                family: entry_of_kind(kind).map(|entry| entry.family),
            });
        }
    }
    for schema in LEGACY_IDS {
        if let Some((name, version)) = split_id(schema) {
            out.push(VersionedId {
                name,
                version,
                schema_id: schema.to_string(),
                state: IdState::Legacy,
                family: None,
            });
        }
    }
    out.sort_by(|a, b| (&a.name, a.version, a.state.as_str()).cmp(&(&b.name, b.version, b.state.as_str())));
    out
}

/// 旧格式 id：已识别、但没有 Rust 类型契约的产物。
///
/// 这不是「放行一切」：id 必须逐个列出，拼错仍然是未知。校验时
/// 只检查 `schema` 字段确实等于这些 id，字段级校验交给对应的旧工具；
/// `atlas check` 会显式输出 `legacy:unverified`（ok=false），不伪装成字段已校验。
pub const LEGACY_IDS: [&str; 26] = [
    "atlas.calibration_report/1",
    "atlas.campaign/1",
    "atlas.declaration/1",
    "atlas.declaration/2",
    "atlas.field.summary/1",
    "atlas.fusion.bridge/1",
    "atlas.fusion.complement/1",
    "atlas.fusion.inject/1",
    "atlas.fusion.steer/1",
    "atlas.h_reach_probe/1",
    "atlas.impact/1",
    "atlas.joint_lora_smoke/1",
    "atlas.model.declaration/1",
    "atlas.plan/1",
    "atlas.plan.run/1",
    "atlas.reliability/1",
    "atlas.selfdirect.controller/1",
    "atlas.selfdirect.curve/1",
    "atlas.selfdirect.discovery/1",
    "atlas.selfdirect.effective/1",
    "atlas.selfdirect.envelope/1",
    "atlas.selfdirect.proposal/1",
    "atlas.selfexpr.eval/1",
    "atlas.selfexpr.proposals/1",
    "atlas.tokenview/1",
    "atlas.variant.impact/1",
];

/// 是否是已登记的旧格式 id。
pub fn is_legacy(schema: &str) -> bool {
    LEGACY_IDS.contains(&schema)
}

/// 全量注册表（进程内只构造一次）。
pub fn entries() -> &'static [SchemaEntry] {
    static ENTRIES: OnceLock<Vec<SchemaEntry>> = OnceLock::new();
    ENTRIES.get_or_init(entries_owned)
}

/// 全部 kind。
pub fn kinds() -> Vec<&'static str> {
    entries().iter().map(|entry| entry.kind).collect()
}

/// 按 kind 查注册项。
pub fn entry_of_kind(kind: &str) -> Option<&'static SchemaEntry> {
    entries().iter().find(|entry| entry.kind == kind)
}

/// 由产物里的 `schema` 标识反查 kind。
///
/// 先查合并表；合并表没有时逐家问 owning crate（有的 crate 导出了更细粒度的
/// 内部 schema id），最后才认旧格式。都没有才是 `None`——不猜、不降级。
pub fn kind_of_schema(schema: &str) -> Option<&'static str> {
    if let Some(entry) = entries().iter().find(|entry| entry.schema_id == schema) {
        return Some(entry.kind);
    }
    for family in families() {
        if let Some(kind) = (family.kind_of_schema)(schema) {
            return Some(kind);
        }
    }
    if is_legacy(schema) {
        return Some("legacy");
    }
    None
}

/// 按产物实际版本取 schema。
///
/// `/1` 与 `/2` 的结构不同，必须按 `schema` 字段分派；没有这一步，
/// 旧产物会被新版 schema 判死（缩小范围），或者被静默跳过（假通过）。
pub fn schema_for_artifact(kind: &str, artifact: &Value) -> Option<Value> {
    match artifact.get("schema").and_then(|schema| schema.as_str()) {
        Some("atlas.bundle/1") => Some(atlas_core::legacy::schema_bundle_v1()),
        Some("atlas.snapshot/1") => Some(atlas_core::legacy::schema_snapshot_v1()),
        Some(id) if is_legacy(id) => schema_of("legacy"),
        _ => schema_of(kind),
    }
}

/// 生成任意注册 kind 的 JSON Schema；未知 kind 返回 `None`。
///
/// 分发顺序无关紧要：kind 与 schema id 在注册表里保证唯一（测试守住），
/// 所以不存在「两个 crate 抢同一个 kind」的歧义。
pub fn schema_of(kind: &str) -> Option<Value> {
    for family in families() {
        if let Some(schema) = (family.schema_of)(kind) {
            return Some(schema);
        }
    }
    if kind == "legacy" {
        return Some(serde_json::json!({
            "title": "atlas legacy artifact",
            "type": "object",
            "required": ["schema"],
            "properties": {
                "schema": {"type": "string", "enum": LEGACY_IDS.to_vec()}
            }
        }));
    }
    None
}

/// 落盘文件名（与 `schemas/` 目录一致）。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
