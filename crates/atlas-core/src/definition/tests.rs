use super::*;
use crate::open::Scope;
use serde_json::json;

fn caliber(estimator: &str, aggregation: &str, extra: Value) -> Caliber {
    Caliber {
        estimator: estimator.to_string(),
        rowset: "pool_compliant".to_string(),
        n: 1,
        aggregation: aggregation.to_string(),
        scope: Scope::NotApplicable,
        extra: extra.as_object().cloned().unwrap_or_default(),
    }
}

#[test]
fn canonical_json_is_key_order_stable() {
    let left = json!({"b": 1, "a": {"d": [1.5, "x"], "c": true}});
    let right = json!({"a": {"c": true, "d": [1.5, "x"]}, "b": 1});
    assert_eq!(
        canonical_json(&left).unwrap(),
        canonical_json(&right).unwrap()
    );
}

#[test]
fn canonical_json_keeps_array_order_and_prints_shortest_floats() {
    // 数组顺序有意义：`[1,2]` 与 `[2,1]` 是不同定义。
    assert_ne!(
        canonical_json(&json!([1.0, 2.0])).unwrap(),
        canonical_json(&json!([2.0, 1.0])).unwrap()
    );
    assert_eq!(canonical_json(&json!(0.5)).unwrap(), "0.5");
    assert_eq!(canonical_json(&json!(1.0)).unwrap(), "1.0");
}

#[test]
fn canonical_json_preserves_large_integer_precision() {
    // 2^53 + 1 超出 f64 精度；整数路径必须逐位保留，不得经 f64 变成相邻偶数。
    assert_eq!(
        canonical_json(&json!(9007199254740993u64)).unwrap(),
        "9007199254740993"
    );
    assert_eq!(
        canonical_json(&json!(-9007199254740993i64)).unwrap(),
        "-9007199254740993"
    );
    // 落在 f64 精度内的整数仍走整数路径，输出不带小数尾巴。
    assert_eq!(canonical_json(&json!(5u64)).unwrap(), "5");
}

#[test]
fn name_only_never_comparable() {
    let a = DefinitionIdentity::name_only("mean");
    let b = DefinitionIdentity::name_only("mean");
    assert_eq!(
        compare_definition(&a, &b, &[]),
        Comparability::Undetermined {
            missing: vec!["mean".to_string()]
        }
    );
    assert_eq!(a.strength(), IdentityStrength::NameOnly);
}

#[test]
fn same_digest_is_same() {
    let a = DefinitionIdentity::new("mean", Some(Digest("sha256:aa".to_string())));
    let b = DefinitionIdentity::new("mean_over_rows", Some(Digest("sha256:aa".to_string())));
    assert_eq!(compare_definition(&a, &b, &[]), Comparability::Same);
}

#[test]
fn declared_equivalence_is_honored_both_directions() {
    let a = DefinitionIdentity::new("one", Some(Digest("sha256:aa".to_string())));
    let b = DefinitionIdentity::new("two", Some(Digest("sha256:bb".to_string())));
    let declared = vec![DeclaredEquivalence {
        from: Digest("sha256:bb".to_string()),
        to: Digest("sha256:aa".to_string()),
        via: "equivalence.mean_to_sum".to_string(),
        params: Map::new(),
    }];
    assert_eq!(compare_definition(&a, &b, &[]), Comparability::Incomparable);
    assert!(matches!(
        compare_definition(&a, &b, &declared),
        Comparability::Declared { via } if via == "equivalence.mean_to_sum"
    ));
    assert!(matches!(
        compare_definition(&b, &a, &declared),
        Comparability::Declared { .. }
    ));
}

#[test]
fn one_side_without_definition_is_undetermined() {
    let a = DefinitionIdentity::new("mean", Some(Digest("sha256:aa".to_string())));
    let b = DefinitionIdentity::name_only("mean");
    match compare_definition(&a, &b, &[]) {
        Comparability::Undetermined { missing } => {
            assert_eq!(missing, vec!["mean".to_string()]);
        }
        other => panic!("只有名字的一侧必须 undetermined，收到 {other:?}"),
    }
}

#[test]
fn digest_written_as_estimator_name_upgrades_identity() {
    let full = format!("sha256:{}", "a".repeat(64));
    let item = DefinitionIdentity::parse(&full);
    assert!(item.is_defined());
    assert_eq!(item.strength(), IdentityStrength::Defined);
    assert!(!DefinitionIdentity::parse("atlas_forward.run_row").is_defined());
}

#[test]
fn caliber_reads_declared_digest_and_equivalences() {
    let item = caliber(
        "mean",
        "mean_over_rows",
        json!({
            "estimator_digest": format!("sha256:{}", "a".repeat(64)),
            "aggregation_digest": format!("sha256:{}", "c".repeat(64)),
            "estimator_equivalences": [
                {"from": format!("sha256:{}", "a".repeat(64)),
                 "to": format!("sha256:{}", "d".repeat(64)), "via": "eq.mean"},
                {"from": format!("sha256:{}", "a".repeat(64)),
                 "to": format!("sha256:{}", "e".repeat(64))}
            ]
        }),
    );
    assert!(item.estimator_identity().is_defined());
    assert!(item.aggregation_identity().is_defined());
    // 没有声明 `via` 的关系不可检查，因此不算声明。
    assert_eq!(item.equivalences().len(), 1);
}

#[test]
fn admission_rules_follow_definition_strength() {
    let digest_a = Digest("sha256:aa".to_string());
    let digest_b = Digest("sha256:bb".to_string());
    let defined = |name: &str, digest: Digest| DefinitionIdentity::new(name, Some(digest));

    // 1. 摘要相同即同一定义 —— 即便展示名不同（以前会被名字相等性拒掉）。
    assert_eq!(
        estimator_admission(
            &defined("mean_over_rows", digest_a.clone()),
            &defined("row_mean", digest_a.clone()),
            &[]
        ),
        Admission::Comparable
    );
    // 2. 只有名字、名字又不同：estimator 不混，直接拒。
    assert!(matches!(
        estimator_admission(
            &DefinitionIdentity::name_only("impl_a"),
            &DefinitionIdentity::name_only("impl_b"),
            &[]
        ),
        Admission::Incomparable { .. }
    ));
    // 3. 只有名字、名字还相同：设计点名的旧病（同名不同义当成可比）⇒ undetermined。
    assert!(matches!(
        estimator_admission(
            &DefinitionIdentity::name_only("mean"),
            &DefinitionIdentity::name_only("mean"),
            &[]
        ),
        Admission::Undetermined { .. }
    ));
    // 4. 摘要不同且没声明关系：不可比。
    assert!(matches!(
        estimator_admission(
            &defined("one", digest_a.clone()),
            &defined("two", digest_b.clone()),
            &[]
        ),
        Admission::Incomparable { .. }
    ));
    // 5. 摘要不同但有声明过、可检查的等价关系：靠声明比上。
    let declared = vec![DeclaredEquivalence {
        from: digest_a,
        to: digest_b,
        via: "equivalence.row_mean_to_mean_over_rows".to_string(),
        params: Map::new(),
    }];
    assert_eq!(
        estimator_admission(
            &defined("one", declared[0].from.clone()),
            &defined("two", declared[0].to.clone()),
            &declared
        ),
        Admission::Declared {
            via: "equivalence.row_mean_to_mean_over_rows".to_string()
        }
    );
}

#[test]
fn caliber_without_definition_stays_name_only() {
    let item = caliber("atlas_forward.run_row", "mean_over_rows", json!({}));
    assert_eq!(item.estimator_identity().strength(), IdentityStrength::NameOnly);
    assert_eq!(
        item.aggregation_identity().strength(),
        IdentityStrength::NameOnly
    );
}

#[test]
fn definition_body_without_digest_is_not_an_identity() {
    // 给了定义体但没给摘要：不猜「就是同一份定义」，降级到名字身份。
    let item = caliber(
        "mean",
        "mean_over_rows",
        json!({"estimator_definition": "formula estimator_mean<u>(x: u[]) -> u = mean(x)"}),
    );
    assert_eq!(item.estimator_identity().strength(), IdentityStrength::NameOnly);
}
