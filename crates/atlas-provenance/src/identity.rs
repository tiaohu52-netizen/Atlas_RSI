//! 引用 → 身份：摘要分级、分片身份与出处。
//!
//! 强度档位只由请求里带来的**算法表**（`digest_algorithms`，数据）算出来：
//! 源码里没有 `sha256 → 64` 这种表，也没有「哪种摘要算完整」的白名单。
//! 因此新增一种摘要算法不需要改 Rust；而短摘要永远不会被本模块升级成完整权重身份。

use serde_json::Value;

use crate::contract::{
    ArtifactDocument, DigestAlgorithm, DigestDecl, Identity, IdentityPart, IdentityRef, strength,
};

/// 沿点分路径与 `[index]` 取值：`objects[1].provenance.digest`。
pub fn lookup<'a>(value: &'a Value, path: &str) -> Option<&'a Value> {
    let mut current = value;
    for segment in path.split('.') {
        if segment.is_empty() {
            continue;
        }
        let (key, indices) = split_index(segment);
        if !key.is_empty() {
            if current.is_array() {
                // 数组段用数字键访问（`0.provenance` 这种写法）。
                let index: usize = key.parse().ok()?;
                current = current.get(index)?;
            } else {
                current = current.get(key)?;
            }
        }
        for index in indices {
            current = current.get(index)?;
        }
    }
    Some(current)
}

fn split_index(segment: &str) -> (&str, Vec<usize>) {
    let mut indices = Vec::new();
    let mut head = segment;
    while let Some(rest) = head.strip_suffix(']') {
        let open = match rest.rfind('[') {
            Some(found) => found,
            None => break,
        };
        if let Ok(index) = rest[open + 1..].trim().parse::<usize>() {
            indices.insert(0, index);
            head = &rest[..open];
        } else {
            break;
        }
    }
    (head, indices)
}

/// 一条摘要的分级结果。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Classified {
    /// 摘要文本（原样）。
    pub digest: Option<String>,
    /// 算法名（来自显式字段或 `algo:` 前缀）。
    pub algorithm: Option<String>,
    /// 强度档位。
    pub strength: String,
    /// 具名问题（为什么没升级）。
    pub issues: Vec<String>,
}

fn hex_length(algorithms: &[DigestAlgorithm], name: &str) -> Option<u32> {
    algorithms
        .iter()
        .find(|item| item.name == name)
        .map(|item| item.hex_length)
}

/// 分级一条摘要声明。缺摘要 / 算法未声明 / 非十六进制 / 短摘要 各说各话，不折叠。
pub fn classify(digest: Option<&DigestDecl>, algorithms: &[DigestAlgorithm]) -> Classified {
    let Some(decl) = digest else {
        return Classified {
            strength: strength::MISSING.into(),
            issues: vec!["没有摘要：身份停在缺测，不猜、不借名字冒充".into()],
            ..Default::default()
        }
    };
    // `algo:hex` 写法在算法字段缺省时兜住。
    let (prefix_value, prefix_algorithm) = match (&decl.algorithm, decl.value.split_once(':')) {
        (None, Some((name, rest))) => (rest.to_string(), Some(name.to_string())),
        _ => (decl.value.clone(), None),
    };
    let algorithm = decl
        .algorithm
        .clone()
        .or(prefix_algorithm)
        // 表里只有一种算法时按那一种解释长度；多种就不解释（不猜）。
        .or_else(|| algorithms.first().filter(|_| algorithms.len() == 1).map(|item| item.name.clone()));
    let text = prefix_value.trim().to_ascii_lowercase();
    if text.is_empty() {
        return Classified {
            strength: strength::MISSING.into(),
            issues: vec!["摘要是空串：等同于没有摘要，不当成「长度为 0 的完整摘要」".into()],
            algorithm,
            ..Default::default()
        };
    }
    let name = match algorithm.as_ref() {
        Some(found) => found.clone(),
        None => {
            return Classified {
                strength: strength::UNKNOWN_ALGORITHM.into(),
                issues: vec![
                    "没有算法名，摘要文本也无法前缀推断 ⇒ 不知道多长才算完整，不升级为身份"
                        .into(),
                ],
                digest: Some(text),
                ..Default::default()
            };
        }
    };
    if !text.chars().all(|c| c.is_ascii_hexdigit()) {
        return Classified {
            strength: strength::UNPARSABLE.into(),
            issues: vec![format!("摘要 `{text}` 不是十六进制文本：不能按 {name} 的长度核对")],
            digest: Some(text),
            algorithm: Some(name),
            ..Default::default()
        };
    }
    let full = match hex_length(algorithms, &name) {
        Some(length) => length as usize,
        None => {
            return Classified {
                strength: strength::UNKNOWN_ALGORITHM.into(),
                issues: vec![format!(
                    "算法 `{name}` 不在请求声明的 `digest_algorithms` 表里 ⇒ 无法判断这条摘要是否完整"
                )],
                digest: Some(text),
                algorithm: Some(name),
                ..Default::default()
            };
        }
    };
    let mut issues = Vec::new();
    let mut computed = if text.len() == full {
        strength::FULL
    } else if text.len() < full {
        issues.push(format!(
            "短摘要（{}/{full}）：只到 `short_or_declared`，不升级为完整权重身份",
            text.len()
        ));
        strength::SHORT
    } else {
        issues.push(format!(
            "长度 {}/声明的 {full} 不符 ⇒ 算法或摘要文本被截断/拼接，不判为完整身份",
            text.len()
        ));
        strength::UNPARSABLE
    };
    if decl.complete == Some(false) && computed == strength::FULL {
        issues
            .push("调用方声明「这不是整份内容的摘要」⇒ 按声明降级为 short_or_declared".into());
        computed = strength::SHORT;
    }
    if let Some(claimed) = decl.declared_strength.as_deref() {
        if claimed == strength::FULL && computed != strength::FULL {
            issues.push(format!(
                "调用方自报 `{claimed}`，但分级依据给出的档位是 `{computed}` ⇒ 本组件按证据降级"
            ));
        }
    }
    Classified {
        digest: Some(text),
        algorithm: Some(name),
        strength: computed.into(),
        issues,
    }
}

fn digest_value(value: &Value) -> Option<DigestDecl> {
    match value {
        Value::String(text) => Some(DigestDecl {
            value: text.clone(),
            algorithm: None,
            complete: None,
            declared_strength: None,
        }),
        Value::Object(map) => {
            let text = map
                .get("digest")
                .or_else(|| map.get("value"))
                .or_else(|| map.get("sha256"))
                .and_then(|inner| inner.as_str())
                .unwrap_or_default()
                .to_string();
            if text.is_empty() {
                return None;
            }
            Some(DigestDecl {
                value: text,
                algorithm: map
                    .get("algorithm")
                    .or_else(|| map.get("algo"))
                    .and_then(|inner| inner.as_str())
                    .map(str::to_string),
                complete: map.get("complete").and_then(Value::as_bool),
                declared_strength: map
                    .get("strength")
                    .and_then(|inner| inner.as_str())
                    .map(str::to_string),
            })
        }
        _ => None,
    }
}

fn document<'a>(documents: &'a [ArtifactDocument], id: &str) -> Option<&'a ArtifactDocument> {
    documents.iter().find(|item| item.id == id)
}

/// 一条分片清单：来自显式 `parts`，或来自文档里的结构（`parts_from` 指到那张表）。
fn collect_parts(
    side: &IdentityRef,
    documents: &[ArtifactDocument],
    algorithms: &[DigestAlgorithm],
) -> (Vec<IdentityPart>, Vec<String>) {
    let mut parts: Vec<IdentityPart> = Vec::new();
    let mut issues = Vec::new();
    for part in &side.parts {
        let classified = classify(part.digest.as_ref(), algorithms);
        issues.extend(
            classified
                .issues
                .iter()
                .map(|item| format!("分片 {}: {}", part.name, item)),
        );
        parts.push(IdentityPart {
            name: part.name.clone(),
            digest: classified.digest,
            strength: classified.strength,
            algorithm: classified.algorithm,
            issues: classified.issues,
        });
    }
    if let (Some(path), Some(id)) = (side.parts_from.as_ref(), side.document.as_ref()) {
        match document(documents, id).and_then(|found| lookup(&found.content, path)) {
            Some(Value::Array(items)) => {
                for (index, item) in items.iter().enumerate() {
                    let name = item
                        .get("name")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                        .unwrap_or_else(|| format!("part[{}]", index));
                    let digest = item
                        .get(side.parts_path.as_deref().unwrap_or("digest"))
                        .and_then(digest_value);
                    let classified = classify(digest.as_ref(), algorithms);
                    parts.push(IdentityPart {
                        name,
                        digest: classified.digest,
                        strength: classified.strength,
                        algorithm: classified.algorithm,
                        issues: classified.issues.clone(),
                    });
                    issues.extend(classified.issues);
                }
            }
            Some(Value::Object(map)) => {
                for (name, inner) in map {
                    let classified = classify(digest_value(inner).as_ref(), algorithms);
                    parts.push(IdentityPart {
                        name: name.clone(),
                        digest: classified.digest,
                        strength: classified.strength,
                        algorithm: classified.algorithm,
                        issues: classified.issues.clone(),
                    });
                    issues.extend(classified.issues);
                }
            }
            Some(_) => issues.push(format!(
                "`{path}` 指向的不是数组或对象 ⇒ 分片表读不出形状，不当成「没有分片」"
            )),
            None => issues.push(format!(
                "文档里找不到 `{path}` ⇒ 分片身份缺测（缺的是那份表的形状，不是猜一个空清单）"
            )),
        }
    }
    (parts, issues)
}

/// 一侧引用 ⇒ 身份。摘要可以来自文档路径，也可以是调用方直接递进来的声明。
pub fn identity_of(
    subject: &str,
    side: &IdentityRef,
    documents: &[ArtifactDocument],
    algorithms: &[DigestAlgorithm],
) -> Identity {
    let mut issues = Vec::new();
    let mut declared = side.digest.clone();
    let mut basis = "declared";
    let mut source = None;
    if let (Some(id), Some(path)) = (side.document.as_ref(), side.path.as_ref()) {
        match document(documents, id).and_then(|found| lookup(&found.content, path)) {
            Some(value) => {
                if let Some(found) = digest_value(value) {
                    // 文档里的字段可能与显式声明同时存在：显式声明让位于**产物里读到的**那一份，
                    // 并把冲突点名，不静默合并（两条依据不是同一件事）。
                    if let Some(existing) = declared.as_ref() {
                        if existing.value != found.value {
                            issues.push(format!(
                                "显式声明的摘要 `{}` 与文档 `{id}` 路径 `{path}` 里的 `{}` 不一致 ⇒ \
                                 采用文档里那一份，冲突留在 issues",
                                existing.value, found.value
                            ));
                        }
                    }
                    declared = Some(found);
                    basis = "extracted";
                    source = Some(format!("documents[{id}].{path}"));
                } else {
                    issues.push(format!(
                        "文档 `{id}` 的 `{path}` 不是摘要形状（字符串或含 digest 字段的对象）⇒ 缺测"
                    ));
                }
            }
            None => issues.push(format!(
                "文档 `{id}` 里找不到路径 `{path}` ⇒ 该侧身份缺测；不退回同名的另一条产物"
            )),
        }
    } else if let Some(id) = side.document.as_ref() {
        issues.push(format!(
            "只给了文档 `{id}` 没给 `path` ⇒ 不知道该取哪个字段，不猜（可能是文档级摘要，需要显式路径）"
        ));
    }
    let classified = classify(declared.as_ref(), algorithms);
    issues.extend(classified.issues.clone());
    let (parts, part_issues) = collect_parts(side, documents, algorithms);
    issues.extend(part_issues);
    if classified.digest.is_none() {
        if let Some(name) = side.name.as_ref() {
            issues.push(format!(
                "只有名字证据 `{name}`：同名不证明同一，结论最多 `unknown`"
            ));
            basis = "name_only";
        } else if basis == "declared" {
            basis = "missing";
        }
    }
    Identity {
        schema: crate::SCHEMA_IDENTITY.into(),
        subject: subject.to_string(),
        kind: side.kind.clone(),
        digest: classified.digest,
        algorithm: classified.algorithm,
        basis: basis.into(),
        strength: classified.strength,
        parts,
        applicability: side.applicability.clone(),
        source,
        issues,
    }
}
