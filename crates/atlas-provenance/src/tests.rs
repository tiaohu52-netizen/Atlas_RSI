//! 身份与见证解析的判定测试：每条都钉住 §13.1 的一条硬规则。

use serde_json::json;

use crate::contract::{
    ArtifactDocument, CompareRequest, DimensionDecl, DigestAlgorithm, DigestDecl, IdentityRef,
    ResolveRequest, SubjectPair, Witness, WitnessRequest, WitnessSource, strength,
};
use crate::resolve::{compare, part_verdicts, resolve, status, witness};

const SHA256_A: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
const SHA256_B: &str = "ffeeddccbbaa99887766554433221100ffeeddccbbaa99887766554433221100";

fn algorithms() -> Vec<DigestAlgorithm> {
    vec![DigestAlgorithm {
        name: "sha256".into(),
        hex_length: 64,
    }]
}

fn declared(value: &str) -> Option<DigestDecl> {
    Some(DigestDecl {
        value: value.into(),
        algorithm: Some("sha256".into()),
        complete: None,
        declared_strength: None,
    })
}

fn side(name: &str, digest: Option<&str>) -> IdentityRef {
    IdentityRef {
        document: None,
        path: None,
        digest: digest.and_then(declared),
        parts: Vec::new(),
        name: Some(name.into()),
        kind: Some("weights".into()),
        applicability: Some("corpus=wiki".into()),
        parts_from: None,
        parts_path: None,
    }
}

fn request(subjects: Vec<SubjectPair>) -> ResolveRequest {
    ResolveRequest {
        schema: Some(crate::SCHEMA_REQUEST.into()),
        id: "prov-1".into(),
        digest_algorithms: algorithms(),
        documents: Vec::new(),
        subjects,
        witnesses: Vec::new(),
        dimensions: vec![
            DimensionDecl {
                name: "corpus".into(),
                left: Some("wiki".into()),
                right: Some("wiki".into()),
            },
            DimensionDecl {
                name: "condition".into(),
                left: Some("fp32".into()),
                right: Some("fp32".into()),
            },
        ],
        meta: Default::default(),
    }
}

#[test]
fn full_digests_decide_same_or_different() {
    let same = resolve(&request(vec![SubjectPair {
        subject: "model.weights".into(),
        left: side("A", Some(SHA256_A)),
        right: side("A", Some(SHA256_A)),
        witnesses: Vec::new(),
    }]));
    assert_eq!(same.status, status::SAME);
    assert_eq!(same.subjects[0].left.strength, strength::FULL);

    let different = resolve(&request(vec![SubjectPair {
        subject: "model.weights".into(),
        left: side("A", Some(SHA256_A)),
        right: side("A", Some(SHA256_B)),
        witnesses: Vec::new(),
    }]));
    assert_eq!(different.status, status::DIFFERENT);
}

#[test]
fn short_digest_is_never_upgraded_to_identity() {
    let short = &SHA256_A[..12];
    let out = resolve(&request(vec![SubjectPair {
        subject: "model.weights".into(),
        left: side("A", Some(short)),
        right: side("A", Some(short)),
        witnesses: Vec::new(),
    }]));
    assert_eq!(out.status, status::UNKNOWN);
    assert_eq!(out.subjects[0].left.strength, strength::SHORT);
    assert!(
        out.subjects[0]
            .left
            .issues
            .iter()
            .any(|item| item.contains("短摘要")),
        "{:?}",
        out.subjects[0].left.issues
    );
    assert!(out.subjects[0]
        .verdict
        .missing
        .iter()
        .any(|item| item.contains("完整内容摘要")));
}

#[test]
fn same_name_does_not_prove_same_object() {
    let mut left = side("same-name", None);
    let mut right = side("same-name", None);
    left.digest = None;
    right.digest = None;
    let out = resolve(&request(vec![SubjectPair {
        subject: "tokenizer".into(),
        left,
        right,
        witnesses: Vec::new(),
    }]));
    assert_eq!(out.status, status::UNKNOWN);
    assert_eq!(out.subjects[0].left.basis, "name_only");
    assert!(out.subjects[0].left.issues.iter().any(|item| {
        item.contains("同名不证明同一")
    }));
}

#[test]
fn conflicting_witnesses_are_all_kept_and_incomparable() {
    let out = resolve(&request(vec![SubjectPair {
        subject: "model.weights".into(),
        left: side("A", Some(SHA256_A)),
        right: side("A", Some(SHA256_A)),
        witnesses: vec![
            Witness {
                schema: None,
                subject: "model.weights".into(),
                basis: "computed".into(),
                digest: declared(SHA256_A),
                locator: Some("run-1".into()),
                strength: Some(strength::FULL.into()),
                evidence: Default::default(),
            },
            Witness {
                schema: None,
                subject: "model.weights".into(),
                basis: "computed".into(),
                digest: declared(SHA256_B),
                locator: Some("run-2".into()),
                strength: Some(strength::FULL.into()),
                evidence: Default::default(),
            },
        ],
    }]));
    assert_eq!(out.status, status::INCOMPARABLE);
    assert_eq!(out.subjects[0].witnesses.len(), 2);
    assert!(out.subjects[0].verdict.reason.contains("不挑"));
}

#[test]
fn missing_dimension_stops_overall_but_keeps_per_subject() {
    let mut req = request(vec![SubjectPair {
        subject: "model.weights".into(),
        left: side("A", Some(SHA256_A)),
        right: side("A", Some(SHA256_A)),
        witnesses: Vec::new(),
    }]);
    req.dimensions.push(DimensionDecl {
        name: "task".into(),
        left: Some("kv".into()),
        right: None,
    });
    let out = resolve(&req);
    assert_eq!(out.status, status::UNDETERMINED);
    assert_eq!(out.missing_dimensions.len(), 1);
    assert!(out.missing_dimensions[0].contains("task"));
    assert_eq!(out.subjects[0].verdict.status, status::SAME);
}

#[test]
fn document_digest_wins_over_conflicting_declaration() {
    let mut req = request(vec![SubjectPair {
        subject: "model.weights".into(),
        left: IdentityRef {
            document: Some("bundle-a".into()),
            path: Some("meta.model_hash".into()),
            digest: declared("deadbeef"),
            parts: Vec::new(),
            name: None,
            kind: None,
            applicability: None,
            parts_from: None,
            parts_path: None,
        },
        right: side("A", Some(SHA256_A)),
        witnesses: Vec::new(),
    }]);
    req.documents.push(ArtifactDocument {
        id: "bundle-a".into(),
        content: json!({"meta": {"model_hash": SHA256_A}}),
    });
    let out = resolve(&req);
    assert_eq!(out.subjects[0].left.basis, "extracted");
    assert_eq!(out.subjects[0].left.digest.as_deref(), Some(SHA256_A));
    assert!(out.subjects[0].left.issues.iter().any(|item| {
        item.contains("不一致") && item.contains("冲突留在 issues")
    }));
    assert_eq!(out.status, status::SAME);
}

#[test]
fn absent_path_is_missing_not_a_fallback() {
    let mut req = request(vec![SubjectPair {
        subject: "model.weights".into(),
        left: IdentityRef {
            document: Some("bundle-a".into()),
            path: Some("meta.absent_hash".into()),
            digest: None,
            parts: Vec::new(),
            name: Some("A".into()),
            kind: None,
            applicability: None,
            parts_from: None,
            parts_path: None,
        },
        right: side("A", Some(SHA256_A)),
        witnesses: Vec::new(),
    }]);
    req.documents.push(ArtifactDocument {
        id: "bundle-a".into(),
        content: json!({"meta": {"model_hash": SHA256_A}}),
    });
    let out = resolve(&req);
    assert_eq!(out.subjects[0].left.strength, strength::MISSING);
    assert!(out.subjects[0]
        .left
        .issues
        .iter()
        .any(|item| item.contains("找不到路径")));
    assert_eq!(out.status, status::UNKNOWN);
}

#[test]
fn algorithm_outside_table_cannot_claim_full() {
    let mut req = request(vec![SubjectPair {
        subject: "model.weights".into(),
        left: IdentityRef {
            document: None,
            path: None,
            digest: Some(DigestDecl {
                value: SHA256_A.into(),
                algorithm: Some("blake3".into()),
                complete: Some(true),
                declared_strength: Some(strength::FULL.into()),
            }),
            parts: Vec::new(),
            name: None,
            kind: None,
            applicability: None,
            parts_from: None,
            parts_path: None,
        },
        right: side("A", Some(SHA256_A)),
        witnesses: Vec::new(),
    }]);
    let out = resolve(&req);
    assert_eq!(out.subjects[0].left.strength, strength::UNKNOWN_ALGORITHM);
    assert!(out.subjects[0].left.issues.iter().any(|item| {
        item.contains("blake3") && item.contains("digest_algorithms")
    }));
    assert_eq!(out.status, status::UNKNOWN);
}

#[test]
fn per_part_verdicts_do_not_invent_a_side() {
    let left = crate::identity::identity_of(
        "tokenizer",
        &IdentityRef {
            document: None,
            path: None,
            digest: None,
            parts: vec![
                crate::contract::PartDecl {
                    name: "vocab.json".into(),
                    digest: declared(SHA256_A),
                },
                crate::contract::PartDecl {
                    name: "merges.txt".into(),
                    digest: declared(&SHA256_A[..8]),
                },
            ],
            name: None,
            kind: Some("tokenizer".into()),
            applicability: None,
            parts_from: None,
            parts_path: None,
        },
        &[],
        &algorithms(),
    );
    let right = crate::identity::identity_of(
        "tokenizer",
        &IdentityRef {
            document: None,
            path: None,
            digest: None,
            parts: vec![
                crate::contract::PartDecl {
                    name: "vocab.json".into(),
                    digest: declared(SHA256_A),
                },
                crate::contract::PartDecl {
                    name: "special_tokens_map.json".into(),
                    digest: declared(SHA256_B),
                },
            ],
            name: None,
            kind: Some("tokenizer".into()),
            applicability: None,
            parts_from: None,
            parts_path: None,
        },
        &[],
        &algorithms(),
    );
    let verdicts = part_verdicts(&left, &right);
    let find = |name: &str| {
        verdicts
            .iter()
            .find(|item| item.name == name)
            .map(|item| item.status.as_str())
    };
    assert_eq!(find("vocab.json"), Some(status::SAME));
    assert_eq!(find("merges.txt"), Some(status::UNKNOWN));
    assert_eq!(find("special_tokens_map.json"), Some(status::UNKNOWN));
}

#[test]
fn witness_digests_content_or_refuses() {
    let made = witness(&WitnessRequest {
        schema: None,
        subject: "model.weights".into(),
        digest_algorithms: algorithms(),
        sources: vec![WitnessSource {
            content: Some(json!({"b": 1, "a": [1, 2]})),
            digest: None,
        }],
        locator: Some("work/manifest.json".into()),
        evidence: Default::default(),
    })
    .expect("该出见证");
    let digest = made.digest.expect("见证要有摘要");
    assert_eq!(digest.algorithm.as_deref(), Some("sha256"));
    assert_eq!(digest.value.len(), 64, "内容摘要要是完整的 64 位十六进制");
    assert_eq!(made.basis, "computed");
    assert_eq!(made.strength.as_deref(), Some(strength::FULL));
    // 同一内容再算一次必须得到同一条摘要（可复算）。
    let again = witness(&WitnessRequest {
        schema: None,
        subject: "model.weights".into(),
        digest_algorithms: algorithms(),
        sources: vec![WitnessSource {
            content: Some(json!({"a": [1, 2], "b": 1})),
            digest: None,
        }],
        locator: None,
        evidence: Default::default(),
    })
    .expect("键序不同也应同摘要");
    assert_eq!(again.digest.unwrap().value, digest.value);

    let refused = witness(&WitnessRequest {
        schema: None,
        subject: "model.weights".into(),
        digest_algorithms: vec![DigestAlgorithm {
            name: "murmur128".into(),
            hex_length: 32,
        }],
        locator: None,
        evidence: Default::default(),
        sources: vec![WitnessSource {
            content: Some(json!({"a": 1})),
            digest: None,
        }],
    });
    let Err(reason) = refused else {
        panic!("没有 64 位算法时不该冒充 sha256");
    };
    assert!(reason.contains("64 位十六进制"));

    let empty = witness(&WitnessRequest {
        subject: "model.weights".into(),
        schema: None,
        digest_algorithms: algorithms(),
        sources: Vec::new(),
        locator: None,
        evidence: Default::default(),
    });
    assert!(empty.is_err(), "没有来源就不产出一条空身份");
}

#[test]
fn declared_digest_is_not_labeled_computed() {
    // 调用方声明的摘要（没有 content）即使长度是完整的 64 位，也只能是 `declared`：
    // `computed` 的意思是「本组件算出」，schema 明确 `digest` → `basis = declared`。
    let made = witness(&WitnessRequest {
        schema: None,
        subject: "model.weights".into(),
        digest_algorithms: algorithms(),
        sources: vec![WitnessSource {
            content: None,
            digest: Some(DigestDecl {
                value: SHA256_A.into(),
                algorithm: Some("sha256".into()),
                complete: None,
                declared_strength: None,
            }),
        }],
        locator: None,
        evidence: Default::default(),
    })
    .expect("声明摘要也该出见证");
    assert_eq!(made.basis, "declared", "声明摘要不许标成 computed");
    assert_eq!(made.strength.as_deref(), Some(strength::FULL));
    assert_eq!(made.digest.unwrap().value, SHA256_A);
}

#[test]
fn compare_consumes_resolved_identities() {
    let out = compare(&CompareRequest {
        schema: None,
        left: crate::identity::identity_of("model.weights", &side("A", Some(SHA256_A)), &[], &algorithms()),
        right: crate::identity::identity_of("model.weights", &side("A", Some(SHA256_B)), &[], &algorithms()),
        digest_algorithms: algorithms(),
        witnesses: Vec::new(),
    });
    assert_eq!(out.verdict.status, status::DIFFERENT);
    assert_eq!(out.left.digest.as_deref(), Some(SHA256_A));
    assert!(out.claim_boundary.contains("不判优劣"));
}
