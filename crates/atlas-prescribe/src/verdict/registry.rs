//! `atlas.operator_registry/1` —— 外部算子注册契约与合并后的运行时注册表。
//!
//! 编译期内建六个算子不变；外部条目只能**追加**，不得覆盖内建 id 或别名。
//! 注册不是「声称能力」：每条必须带非空证据、角色必须能映射到投影场桶、
//! 容量秩只能声明为正整数。没有测量证据的算子不进入注册表。
//!
//! 这里只校验**声明**是否自洽，不验证证据文件是否真实存在；证据回执由 CLI
//! 在加载时写进 `atlas.projection_solution/1` / `atlas.verdict/1` 的
//! `evidence`，便于审计。
//!
//! 注册表同时负责把测量侧的**臂名**解析回算子：支持 id、别名、`+` 组合
//! 与历史 `_` 组合。代码里不再维护封闭的「臂名 → 算子」表；新算子只要
//! 注册了别名，就能被 fitness / projection 消费。

use std::collections::BTreeSet;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::operator::{builtin_operators, field_role, OperatorKind, OperatorOrigin, OperatorSpec};

/// 外部算子注册表的 schema 标识。
pub const SCHEMA_OPERATOR_REGISTRY: &str = "atlas.operator_registry/1";

/// 一条外部算子声明。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OperatorEntry {
    /// 稳定 id；不得与内建 id 或任何别名重复，也不得含空白、逗号或加号。
    #[schemars(length(min = 1))]
    pub id: String,
    /// 算子类型。
    pub kind: OperatorKind,
    /// 结构上能改的代数角色；支撑算子可以为空。
    pub target_roles: Vec<String>,
    /// 测量侧使用的臂名；用于把 `atlas.fitness_test/1` 的臂名解析回算子。
    /// 不得与任何算子 id 或其它别名重复，也不得含空白、逗号或加号。
    #[serde(default)]
    pub aliases: Vec<String>,
    /// 已实测容量口径的秩；没有容量测量就省略。
    #[serde(default)]
    #[schemars(range(min = 1))]
    pub measured_rank: Option<usize>,
    /// 测量证据；至少一条非空字符串。
    #[schemars(length(min = 1))]
    pub evidence: Vec<String>,
}

/// 外部算子注册表文件。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OperatorRegistryFile {
    /// 固定为 `atlas.operator_registry/1`。
    pub schema: String,
    /// 外部算子条目；不得为空。
    #[schemars(length(min = 1))]
    pub operators: Vec<OperatorEntry>,
}

/// 合并内建与外部条目后的注册表。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OperatorRegistry {
    operators: Vec<OperatorSpec>,
}

/// 解析后的测量臂。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedArm {
    /// 解析后的算子 id；组合臂用 `+` 连接。
    pub operator: String,
    /// 臂名原文切片；单算子为空。用于在同一份测量里查组成臂。
    pub components: Vec<String>,
}

impl OperatorRegistry {
    /// 只用编译期内建算子。
    pub fn builtin() -> Self {
        Self {
            operators: builtin_operators(),
        }
    }

    /// 追加一份外部注册表；重复 id/别名、覆盖内建、无证据等都会拒绝整份文件。
    pub fn with_external(file: &OperatorRegistryFile) -> Result<Self, String> {
        validate_file(file)?;
        let mut operators = builtin_operators();
        for entry in &file.operators {
            operators.push(OperatorSpec {
                id: entry.id.clone(),
                kind: entry.kind,
                target_roles: entry.target_roles.clone(),
                aliases: entry.aliases.clone(),
                measured_rank: entry.measured_rank,
                origin: OperatorOrigin::External,
                evidence: entry.evidence.clone(),
            });
        }
        Ok(Self { operators })
    }

    /// 按 id 查注册项。
    pub fn get(&self, id: &str) -> Option<&OperatorSpec> {
        self.operators.iter().find(|spec| spec.id == id)
    }

    /// 全部注册项，按内建在前、外部在后的顺序。
    pub fn all(&self) -> &[OperatorSpec] {
        &self.operators
    }

    /// 全部 id，按注册顺序。
    pub fn ids(&self) -> Vec<&str> {
        self.operators.iter().map(|spec| spec.id.as_str()).collect()
    }

    /// 按 id 或测量臂别名解析单个算子；id 优先。
    pub fn resolve_single(&self, name: &str) -> Option<&OperatorSpec> {
        self.get(name).or_else(|| {
            self.operators
                .iter()
                .find(|spec| spec.aliases.iter().any(|alias| alias == name))
        })
    }

    /// 把 `atlas.fitness_test/1` 的臂名解析成算子。
    ///
    /// 支持三种写法，**不维护封闭的臂名表**：
    /// 1. 算子 id 或别名（`lora` → `lora.attn_mlp`）；
    /// 2. `+` 连接的多个 id/别名（`lora+embed`）；
    /// 3. `_` 连接多个别名（`lora_embed`，向下兼容历史测量臂名）。
    ///
    /// 解析不到就报错并列出当前注册表的 id / 别名，绝不回退到某个默认算子。
    pub fn resolve_arm(&self, mode: &str) -> Result<ResolvedArm, String> {
        let mode = mode.trim();
        if mode.is_empty() {
            return Err("臂名为空".to_string());
        }
        if let Some(spec) = self.resolve_single(mode) {
            return Ok(ResolvedArm {
                operator: spec.id.clone(),
                components: Vec::new(),
            });
        }
        let plus: Vec<&str> = mode.split('+').map(str::trim).collect();
        if plus.len() > 1 {
            let mut ids = Vec::with_capacity(plus.len());
            for piece in &plus {
                let spec = self.resolve_single(piece).ok_or_else(|| {
                    format!(
                        "组合臂 {mode:?} 的片段 {piece:?} 未注册；可用：{}",
                        self.available_names()
                    )
                })?;
                ids.push(spec.id.clone());
            }
            return Ok(ResolvedArm {
                operator: ids.join("+"),
                components: plus.iter().map(|item| item.to_string()).collect(),
            });
        }
        if let Some(pieces) = split_underscore(self, mode) {
            let ids: Vec<String> = pieces
                .iter()
                .map(|piece| {
                    self.resolve_single(piece)
                        .map(|spec| spec.id.clone())
                        .unwrap_or_else(|| piece.clone())
                })
                .collect();
            return Ok(ResolvedArm {
                operator: ids.join("+"),
                components: pieces,
            });
        }
        Err(format!(
            "未知臂 {mode:?}：既不是已注册算子，也不能拆成已注册别名；可用：{}",
            self.available_names()
        ))
    }

    fn available_names(&self) -> String {
        let mut names = Vec::new();
        for spec in &self.operators {
            names.push(spec.id.clone());
            for alias in &spec.aliases {
                names.push(format!("{alias}→{}", spec.id));
            }
        }
        names.join(", ")
    }
}

/// 把 `_` 连接的臂名拆成能全部解析的片段。
///
/// 只做整段拆分（`lora_embed` → `lora` + `embed`），不跨 `_` 回退；
/// 带点号的算子 id 由前面的整名匹配处理。任一段解析不到就返回 None。
fn split_underscore(reg: &OperatorRegistry, mode: &str) -> Option<Vec<String>> {
    let pieces: Vec<&str> = mode.split('_').filter(|piece| !piece.is_empty()).collect();
    if pieces.len() < 2 {
        return None;
    }
    if pieces
        .iter()
        .all(|piece| reg.resolve_single(piece).is_some())
    {
        Some(pieces.into_iter().map(str::to_string).collect())
    } else {
        None
    }
}

fn validate_file(file: &OperatorRegistryFile) -> Result<(), String> {
    if file.schema != SCHEMA_OPERATOR_REGISTRY {
        return Err(format!(
            "schema 应为 {SCHEMA_OPERATOR_REGISTRY}，实际 {}",
            file.schema
        ));
    }
    if file.operators.is_empty() {
        return Err("operators 不能为空：空注册表没有追加任何能力".to_string());
    }
    // 命名空间包含内建 id 与内建别名；外部条目只能往里加新名字。
    let builtins = builtin_operators();
    let builtin_ids: BTreeSet<&str> = builtins.iter().map(|spec| spec.id.as_str()).collect();
    let mut names: BTreeSet<String> = BTreeSet::new();
    for spec in &builtins {
        names.insert(spec.id.clone());
        for alias in &spec.aliases {
            names.insert(alias.clone());
        }
    }
    for entry in &file.operators {
        validate_entry(entry, &builtin_ids)?;
        if !names.insert(entry.id.clone()) {
            return Err(format!("外部算子 id {:?} 与已注册 id 或别名重复", entry.id));
        }
        for alias in &entry.aliases {
            validate_alias(alias, &entry.id)?;
            if !names.insert(alias.clone()) {
                return Err(format!(
                    "算子 {:?} 的别名 {alias:?} 与已注册 id 或别名重复（解析会二义）",
                    entry.id
                ));
            }
        }
    }
    Ok(())
}

fn validate_alias(alias: &str, id: &str) -> Result<(), String> {
    if alias.trim().is_empty() {
        return Err(format!("算子 {id:?} 含空别名"));
    }
    if alias != alias.trim() {
        return Err(format!("算子 {id:?} 的别名 {alias:?} 不能带首尾空白"));
    }
    if alias
        .chars()
        .any(|ch| ch.is_whitespace() || ch == ',' || ch == '+')
    {
        return Err(format!(
            "算子 {id:?} 的别名 {alias:?} 不能含空白、逗号或加号：CLI 用它们分隔算子"
        ));
    }
    Ok(())
}

fn validate_entry(entry: &OperatorEntry, builtin_ids: &BTreeSet<&str>) -> Result<(), String> {
    if entry.id.trim().is_empty() {
        return Err("算子 id 不能为空".to_string());
    }
    if entry.id != entry.id.trim() {
        return Err(format!("算子 id {:?} 不能带首尾空白", entry.id));
    }
    if entry
        .id
        .chars()
        .any(|ch| ch.is_whitespace() || ch == ',' || ch == '+')
    {
        return Err(format!(
            "算子 id {:?} 不能含空白、逗号或加号：CLI 用它们分隔算子",
            entry.id
        ));
    }
    if builtin_ids.contains(entry.id.as_str()) {
        return Err(format!("外部算子 {:?} 覆盖了内建 id", entry.id));
    }
    if entry.evidence.is_empty() {
        return Err(format!("算子 {:?} 没有证据：未测量算子不得注册", entry.id));
    }
    if entry.evidence.iter().any(|item| item.trim().is_empty()) {
        return Err(format!("算子 {:?} 含空证据条目", entry.id));
    }
    if entry.measured_rank == Some(0) {
        return Err(format!("算子 {:?} 的 measured_rank 必须为正整数", entry.id));
    }
    if entry.kind != OperatorKind::Support && entry.target_roles.is_empty() {
        return Err(format!(
            "算子 {:?} 是 {:?}，必须声明至少一个 target_role",
            entry.id, entry.kind
        ));
    }
    let mut seen_roles = BTreeSet::new();
    for role in &entry.target_roles {
        if !seen_roles.insert(role.as_str()) {
            return Err(format!(
                "算子 {:?} 的 target_roles 有重复项 {role:?}",
                entry.id
            ));
        }
        match field_role(role) {
            "head" | "norm" => {
                return Err(format!(
                    "算子 {:?} 的目标角色 {role:?} 落在不可训练桶：投影场分母不含 head/norm",
                    entry.id
                ))
            }
            // 未知角色保留为它自己的桶：是否有能量由投影场实测决定，不在此处排除。
            _ => {}
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
