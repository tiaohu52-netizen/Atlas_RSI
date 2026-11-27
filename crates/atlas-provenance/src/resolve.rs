//! `provenance.resolve` / `provenance.compare` / `provenance.witness`。
//!
//! 解析身份引用时使用以下规则。
//! 1. **同名不证明同一**：只有名字时一律 `unknown`。
//! 2. **短摘要不得升级**：两侧都到 `full_content_digest` 才可能给 `same` / `different`。
//! 3. **冲突见证全部留下**：同一 subject 上互相矛盾的见证 ⇒ `incomparable`，不挑「更可信的」。

use serde_json::Value;

use crate::contract::{
    CompareRequest, DigestAlgorithm, DigestDecl, Identity, IdentityComparison, ProvenanceResolution,
    ResolveRequest, SubjectResolution, Verdict, Witness, WitnessRequest, strength,
};
use crate::identity::{identity_of, lookup};

/// 判定状态。
pub mod status {
    /// 完整内容摘要一致。
    pub const SAME: &str = "same";
    /// 完整内容摘要不一致。
    pub const DIFFERENT: &str = "different";
    /// 证据不足以上述两种方式判定。
    pub const UNKNOWN: &str = "unknown";
    /// 证据互相矛盾。
    pub const INCOMPARABLE: &str = "incomparable";
    /// 适用维度缺失 ⇒ 整体不判定（逐 subject 仍保留）。
    pub const UNDETERMINED: &str = "undetermined";
}

fn full(side: &Identity) -> bool {
    side.strength == strength::FULL
}

fn digest_of(side: &Identity) -> Option<&str> {
    side.digest.as_deref()
}

/// 把请求里的全局见证按 subject 归到两侧。
fn witnesses_for(subject: &str, pairs: &[Witness], global: &[Witness]) -> Vec<Witness> {
    let mut out: Vec<Witness> = Vec::new();
    for item in global.iter().chain(pairs.iter()) {
        if item.subject == subject && !out.iter().any(|kept| kept == item) {
            out.push(item.clone());
        }
    }
    out
}

/// 见证之间是否互相矛盾：同一 subject 上给出两个不同的**完整**摘要。
fn witness_conflicts(witnesses: &[Witness]) -> Option<String> {
    let mut seen: Vec<String> = Vec::new();
    for item in witnesses {
        if let Some(digest) = &item.digest {
            if digest.value.len() > 0 && !seen.contains(&digest.value) {
                seen.push(digest.value.clone());
            }
        }
    }
    if seen.len() > 1 {
        Some(format!(
            "同一 subject 上有 {} 条互不相同的摘要见证（{}）⇒ 全部保留并判 `incomparable`，\
             不挑「看起来更可信」的那一条",
            seen.len(),
            seen.iter()
                .map(|item| item.chars().take(12).collect::<String>())
                .collect::<Vec<_>>()
                .join(" / ")
        ))
    } else {
        None
    }
}

fn missing_note(left: &Identity, right: &Identity) -> Vec<String> {
    let mut out = Vec::new();
    for (label, side) in [("左", left), ("右", right)] {
        if side.strength != strength::FULL {
            out.push(format!(
                "{label}侧强度是 `{}`：需要一条完整内容摘要（或指向整份内容的见证）才能升级判定",
                side.strength
            ));
        }
        if side.basis == "name_only" {
            out.push(format!("{label}侧只有名字证据：需要内容摘要，名字本身不构成身份"));
        }
    }
    out
}

/// 两侧身份 ⇒ 一条判定。
pub fn verdict_of(left: &Identity, right: &Identity, witnesses: &[Witness]) -> Verdict {
    if let Some(conflict) = witness_conflicts(witnesses) {
        return Verdict {
            status: status::INCOMPARABLE.into(),
            reason: conflict,
            left_strength: left.strength.clone(),
            right_strength: right.strength.clone(),
            witnesses_used: witnesses.len(),
            missing: vec!["需要一条能排除冲突的见证（例如对整份内容重算的摘要）".into()],
        };
    }
    if full(left) && full(right) {
        return match (digest_of(left), digest_of(right)) {
            (Some(a), Some(b)) if a == b => Verdict {
                status: status::SAME.into(),
                reason: "两侧的完整内容摘要同算法同文本".into(),
                left_strength: left.strength.clone(),
                right_strength: right.strength.clone(),
                witnesses_used: witnesses.len(),
                missing: Vec::new(),
            },
            (Some(a), Some(b)) => Verdict {
                status: status::DIFFERENT.into(),
                reason: format!("两侧完整摘要不同（{}… / {}…）", &a[..8.min(a.len())], &b[..8.min(b.len())]),
                left_strength: left.strength.clone(),
                right_strength: right.strength.clone(),
                witnesses_used: witnesses.len(),
                missing: Vec::new(),
            },
            _ => Verdict {
                status: status::UNKNOWN.into(),
                reason: "分级说完整，但摘要文本没留下：不能凭空补一个".into(),
                left_strength: left.strength.clone(),
                right_strength: right.strength.clone(),
                witnesses_used: witnesses.len(),
                missing: missing_note(left, right),
            },
        };
    }
    Verdict {
        status: status::UNKNOWN.into(),
        reason: "至少一侧不是完整内容摘要 ⇒ 只能停在 unknown；短摘要相等不足以判同，名字相同也不足以判同"
            .into(),
        left_strength: left.strength.clone(),
        right_strength: right.strength.clone(),
        witnesses_used: witnesses.len(),
        missing: missing_note(left, right),
    }
}

/// 分片级逐条判定（tokenizer 文件表这类结构）。
pub fn part_verdicts(left: &Identity, right: &Identity) -> Vec<crate::contract::PartVerdict> {
    let mut out = Vec::new();
    let names: Vec<String> = left
        .parts
        .iter()
        .map(|item| item.name.clone())
        .chain(right.parts.iter().map(|item| item.name.clone()))
        .collect::<Vec<_>>()
        .into_iter()
        .collect::<std::collections::BTreeSet<String>>()
        .into_iter()
        .collect();
    for name in names {
        let a = left.parts.iter().find(|item| item.name == name);
        let b = right.parts.iter().find(|item| item.name == name);
        let (status, reason) = match (a, b) {
            (None, None) => (status::UNKNOWN.into(), "两侧都没有这个分片".into()),
            (Some(_), None) => (
                status::UNKNOWN.into(),
                "只有左侧声明了该分片 ⇒ 缺右侧那一份证据，不判缺失".into(),
            ),
            (None, Some(_)) => (
                status::UNKNOWN.into(),
                "只有右侧声明了该分片 ⇒ 缺左侧那一份证据，不判缺失".into(),
            ),
            (Some(x), Some(y)) => {
                let both_full = x.strength == strength::FULL && y.strength == strength::FULL;
                match (x.digest.as_deref(), y.digest.as_deref()) {
                    (Some(left_text), Some(right_text))
                        if both_full && left_text == right_text =>
                    {
                        (status::SAME.into(), "两侧该分片的完整摘要相同".into())
                    }
                    (Some(left_text), Some(right_text))
                        if both_full && left_text != right_text =>
                    {
                        (status::DIFFERENT.into(), "两侧该分片的完整摘要不同".into())
                    }
                    _ => (
                        status::UNKNOWN.into(),
                        format!(
                            "该分片两侧强度是 {} / {}：不到完整摘要就不知道是不是同一份内容",
                            x.strength, y.strength
                        ),
                    ),
                }
            }
        };
        out.push(crate::contract::PartVerdict {
            name,
            status,
            reason,
        });
    }
    out
}

/// 解析一份请求：逐 subject 出身份与判定，缺适用维度时整体 `undetermined`。
pub fn resolve(request: &ResolveRequest) -> ProvenanceResolution {
    let mut subjects: Vec<SubjectResolution> = Vec::new();
    let mut missing_dimensions: Vec<String> = Vec::new();
    for dimension in &request.dimensions {
        if dimension.left.is_none() || dimension.right.is_none() {
            missing_dimensions.push(format!(
                "{}（{}{}）",
                dimension.name,
                if dimension.left.is_none() { "缺左侧" } else { "" },
                if dimension.right.is_none() { "缺右侧" } else { "" }
            ));
        }
    }
    for pair in &request.subjects {
        let left = identity_of(&pair.subject, &pair.left, &request.documents, &request.digest_algorithms);
        let right =
            identity_of(&pair.subject, &pair.right, &request.documents, &request.digest_algorithms);
        let witnesses = witnesses_for(&pair.subject, &pair.witnesses, &request.witnesses);
        let verdict = verdict_of(&left, &right, &witnesses);
        subjects.push(SubjectResolution {
            subject: pair.subject.clone(),
            left,
            right,
            verdict,
            witnesses,
        });
    }
    let per_subject = aggregate_status(subjects.iter().map(|item| item.verdict.status.as_str()));
    let status = if missing_dimensions.is_empty() {
        per_subject
    } else {
        status::UNDETERMINED.into()
    };
    let claim_boundary = if missing_dimensions.is_empty() {
        "判定只到摘要与见证能支持的程度：`same` 不表示行为相同，`different` 不表示版本优劣"
    } else {
        "适用维度缺失 ⇒ 整体 `undetermined`；逐 subject 的判定仍保留，因为那是另一件事"
    };
    ProvenanceResolution {
        schema: crate::SCHEMA_RESOLUTION.into(),
        id: request.id.clone(),
        status,
        subjects,
        missing_dimensions,
        digest_algorithms: request
            .digest_algorithms
            .iter()
            .map(|item| format!("{}:{}", item.name, item.hex_length))
            .collect(),
        claim_boundary: claim_boundary.into(),
        meta: request.meta.clone(),
    }
}

fn aggregate_status<'a>(statuses: impl Iterator<Item = &'a str>) -> String {
    let mut saw_unknown = false;
    let mut any = false;
    for item in statuses {
        any = true;
        match item {
            status::INCOMPARABLE => return status::INCOMPARABLE.into(),
            status::DIFFERENT => return status::DIFFERENT.into(),
            status::UNKNOWN => saw_unknown = true,
            _ => {}
        }
    }
    if !any {
        return status::UNKNOWN.into();
    }
    if saw_unknown {
        status::UNKNOWN.into()
    } else {
        status::SAME.into()
    }
}

/// 两侧已解析身份的直接比较（不需要再走文档路径）。
pub fn compare(request: &CompareRequest) -> IdentityComparison {
    let witnesses = witnesses_for(&request.left.subject, &request.witnesses, &[])
        .into_iter()
        .chain(witnesses_for(&request.right.subject, &request.witnesses, &[]))
        .collect::<Vec<_>>();
    let verdict = verdict_of(&request.left, &request.right, &witnesses);
    IdentityComparison {
        schema: crate::SCHEMA_COMPARISON.into(),
        verdict,
        left: request.left.clone(),
        right: request.right.clone(),
        part_verdicts: part_verdicts(&request.left, &request.right),
        claim_boundary: "本产物只回答「身份证据支持到哪一步」：不判优劣、不判行为等价、\
                         也不替调用方决定该信哪一条"
            .into(),
    }
}

/// 已实现的摘要算法：按声明的十六进制长度认领，源码里没有算法名字表。
fn hex_for_length(algorithms: &[DigestAlgorithm], length: u32) -> Option<String> {
    algorithms
        .iter()
        .find(|item| item.hex_length == length)
        .map(|item| item.name.clone())
}

fn canonical(value: &Value) -> String {
    // `serde_json` 的 `Map` 默认按键有序 ⇒ 同一内容两次规范化得到同一文本。
    value.to_string()
}

/// 生成一条可复算见证：对内容取**已实现**的摘要算法，长度从请求的算法表里认领。
pub fn witness(request: &WitnessRequest) -> Result<Witness, String> {
    let mut digests: Vec<String> = Vec::new();
    // 这条摘要是不是本组件对内容算出来的？声明摘要（`source.digest`）不是：
    // 即使它的长度恰好等于声明的完整长度，也不许标成 `computed`——
    // schema 明确 `digest` → `basis = declared`，`computed` 只能是「本组件算出」。
    let mut computed = false;
    for source in &request.sources {
        if let Some(content) = &source.content {
            let text = canonical(content);
            // 64 个十六进制字符 = sha256；本组件目前只实现了这一种。
            let algorithm = hex_for_length(&request.digest_algorithms, 64).ok_or_else(|| {
                "请求的 `digest_algorithms` 里没有 64 位十六进制的算法 ⇒ 无法为内容出见证；\
                 补一种声明（并实现它），不要把别的长度当 sha256"
                    .to_string()
            })?;
            let digest = <sha2::Sha256 as sha2::Digest>::digest(text.as_bytes());
            digests.push(format!(
                "{}:{}",
                algorithm,
                hex::encode(digest)
            ));
            computed = true;
        } else if let Some(decl) = &source.digest {
            digests.push(match &decl.algorithm {
                Some(name) => format!("{name}:{}", decl.value),
                None => decl.value.clone(),
            });
        }
    }
    match digests.len() {
        0 => Err("没有任何见证来源：`sources` 为空时不出见证，不产出一条空身份".into()),
        1 => {
            let (algorithm, value) = match digests[0].split_once(':') {
                Some((name, rest)) => (Some(name.to_string()), rest.to_string()),
                None => (None, digests[0].clone()),
            };
            let algorithms = &request.digest_algorithms;
            let classified = crate::identity::classify(
                Some(&DigestDecl {
                    value,
                    algorithm,
                    complete: None,
                    declared_strength: None,
                }),
                algorithms,
            );
            let basis = if computed && classified.strength == strength::FULL {
                "computed"
            } else {
                "declared"
            };
            Ok(Witness {
                schema: Some(crate::SCHEMA_WITNESS.into()),
                subject: request.subject.clone(),
                basis: basis.into(),
                digest: Some(DigestDecl {
                    value: classified.digest.unwrap_or_default(),
                    algorithm: classified.algorithm,
                    complete: Some(classified.strength == strength::FULL),
                    declared_strength: None,
                }),
                locator: request.locator.clone(),
                strength: Some(classified.strength),
                evidence: request.evidence.clone(),
            })
        }
        many => Err(format!(
            "{many} 条来源给出的摘要互不相同 ⇒ 冲突要保留，请分多次请求出见证（本组件不挑一条）"
        )),
    }
}

/// 从一条产物里按路径取出摘要声明（给 assembly 侧用的便利函数）。
pub fn digest_at(document: &Value, path: &str) -> Option<DigestDecl> {
    lookup(document, path).and_then(|value| match value {
        Value::String(text) => Some(DigestDecl {
            value: text.clone(),
            algorithm: None,
            complete: None,
            declared_strength: None,
        }),
        other => crate::identity::lookup(other, "digest").map(|inner| DigestDecl {
            value: inner.as_str().unwrap_or_default().to_string(),
            algorithm: other
                .get("algorithm")
                .and_then(Value::as_str)
                .map(str::to_string),
            complete: None,
            declared_strength: None,
        }),
    })
}
