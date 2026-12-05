use super::*;

use std::collections::{BTreeMap, BTreeSet};

    #[test]
    fn every_kind_is_unique_and_has_an_id() {
        let mut kinds = BTreeSet::new();
        let mut ids = BTreeSet::new();
        for entry in entries() {
            assert!(
                kinds.insert(entry.kind),
                "kind `{}` 在注册表里重复",
                entry.kind
            );
            assert!(
                !entry.schema_id.is_empty(),
                "kind `{}` 没有 schema id",
                entry.kind
            );
            assert!(
                ids.insert(entry.schema_id),
                "schema id `{}` 在注册表里重复",
                entry.schema_id
            );
        }
    }

    /// 家族自己声明的 kind 名单必须与对照表一一对应：只声明 kind 不给 id，或者
    /// 给了 id 没声明 kind，都算注册表与 owning crate 漂移。
    #[test]
    fn each_family_declares_exactly_the_kinds_it_maps() {
        for family in families() {
            let declared: BTreeSet<&str> = family.kinds.iter().copied().collect();
            let mapped: BTreeSet<&str> = family.ids.iter().map(|(kind, _)| *kind).collect();
            assert_eq!(
                declared, mapped,
                "家族 `{}` 的 SCHEMA_KINDS 与 SCHEMA_IDS 不一致（差集：{:?}）",
                family.name,
                declared.symmetric_difference(&mapped).collect::<Vec<_>>()
            );
        }
    }

    /// owning crate 的反查函数与合并表必须给出同一个 kind；否则 `atlas check` 走
    /// 注册表、crate 内部走自己的表，同一个产物会得到两种身份。
    #[test]
    fn family_lookup_agrees_with_merged_table() {
        for family in families() {
            for &(kind, schema_id) in family.ids {
                assert_eq!(
                    (family.kind_of_schema)(schema_id),
                    Some(kind),
                    "家族 `{}` 反查不到自己的 schema id {schema_id}",
                    family.name
                );
                assert_eq!(
                    kind_of_schema(schema_id),
                    Some(kind),
                    "合并表反查不到 {schema_id}"
                );
            }
        }
    }

    #[test]
    fn every_kind_generates_a_schema_and_round_trips() {
        for entry in entries() {
            assert!(
                schema_of(entry.kind).is_some(),
                "kind `{}` 无法生成 schema",
                entry.kind
            );
            assert_eq!(
                kind_of_schema(entry.schema_id),
                Some(entry.kind),
                "schema id `{}` 反查不回 kind `{}`",
                entry.schema_id,
                entry.kind
            );
        }
    }

    #[test]
    fn legacy_ids_are_recognized_but_not_field_validated() {
        for id in LEGACY_IDS {
            assert_eq!(kind_of_schema(id), Some("legacy"), "旧格式 {id} 未被识别");
            assert!(!entry_of_kind("legacy").is_some());
        }
        assert!(schema_of("legacy").is_some());
        assert!(!is_legacy("atlas.not_a_format/1"));
        assert_eq!(kind_of_schema("atlas.not_a_format/1"), None);
    }

    #[test]
    fn registered_ids_are_not_declared_legacy() {
        for entry in entries() {
            assert!(
                !is_legacy(entry.schema_id),
                "schema id `{}` 同时被注册为 kind `{}` 和 legacy：契约归属有歧义",
                entry.schema_id,
                entry.kind
            );
        }
    }

    #[test]
    fn versioned_ids_cover_every_declared_id_without_ambiguity() {
        let table = versioned_ids();
        // 没有任何 id 因为形状不合而在导出表里静默消失。
        assert_eq!(
            table.len(),
            entries().len() + alias_ids().len() + LEGACY_IDS.len(),
            "导出表条数与三个来源之和不一致（有 id 的形状不是 atlas.<name>/<version>）"
        );
        let mut by_id: BTreeMap<&str, Vec<&'static str>> = BTreeMap::new();
        let mut unique = BTreeSet::new();
        for record in &table {
            assert!(
                unique.insert(record.schema_id.as_str()),
                "id `{}` 在版本表里出现多次",
                record.schema_id
            );
            // (名称, 版本) 必须能原样拼回 id：消费侧按版本寻址依赖这一点。
            assert_eq!(
                record.schema_id,
                format!("atlas.{}/{}", record.name, record.version),
                "导出记录的名称/版本与 id 不一致"
            );
            by_id
                .entry(record.schema_id.as_str())
                .or_default()
                .push(record.state.as_str());
        }
        for (schema, states) in &by_id {
            let distinct: BTreeSet<&str> = states.iter().copied().collect();
            assert!(
                distinct.len() == 1,
                "id `{schema}` 同时被登记为 {distinct:?}：同一 id 有两个来源档位"
            );
        }
        // 别名与 legacy 必须仍然可反查，否则导出的是死名单。
        for (kind, schema) in alias_ids() {
            assert_eq!(
                kind_of_schema(schema),
                Some(kind),
                "别名 `{schema}` 反查不回 kind `{kind}`"
            );
            assert!(
                entry_of_kind(kind).is_some(),
                "别名 `{schema}` 的 kind `{kind}` 不在注册表里"
            );
        }
        for record in table.iter().filter(|record| record.state == IdState::Legacy) {
            assert_eq!(kind_of_schema(&record.schema_id), Some("legacy"));
            assert!(record.family.is_none(), "legacy 不该有 owning 家族");
        }
    }

    #[test]
    fn legacy_core_versions_use_their_own_schema() {
        let bundle = serde_json::json!({"schema": "atlas.bundle/1"});
        assert_eq!(kind_of_schema("atlas.bundle/1"), Some("bundle"));
        let schema = schema_for_artifact("bundle", &bundle).unwrap();
        let text = schema.to_string();
        assert!(text.contains("BundleMetaV1"), "应分派到 /1 契约而不是 /2");
        let snapshot = serde_json::json!({"schema": "atlas.snapshot/1"});
        assert_eq!(kind_of_schema("atlas.snapshot/1"), Some("snapshot"));
        assert!(schema_for_artifact("snapshot", &snapshot)
            .unwrap()
            .to_string()
            .contains("SnapshotManifestV1"));
    }

    #[test]
    fn unknown_kinds_are_not_silently_accepted() {
        assert!(schema_of("no_such_kind").is_none());
        assert_eq!(kind_of_schema("atlas.no_such_kind/1"), None);
    }

    /// 家族名单来自 [`families()`] 本身，不再手抄：手抄的名单会漏掉新加的家族，
    /// 而漏掉正好是这条测试要防的事。
    #[test]
    fn all_families_are_represented() {
        for family in families() {
            assert!(
                !family.kinds.is_empty() && !family.ids.is_empty(),
                "家族 `{}` 声明了但一个 kind 都没有",
                family.name
            );
            assert!(
                entries().iter().any(|entry| entry.family == family.name),
                "家族 `{}` 在 families() 里声明了却没有任何注册项",
                family.name
            );
        }
    }


    /// atlas-recursion 声明的仪器证书 id 必须**已登记**成 instrument_certificate kind。
    ///
    /// 那个 crate 拥有证书类型；它声明的 id 不该是一张空头支票——注册表里查得到，
    /// 才有人能按版本寻址它（artifact_id("instrument_certificate", 1)）。
    #[test]
    fn the_declared_instrument_certificate_id_is_registered() {
        let declared =
            atlas_recursion::rsi::specimen_round::instrument::SCHEMA_INSTRUMENT_CERTIFICATE;
        assert_eq!(
            kind_of_schema(declared),
            Some("instrument_certificate"),
            "atlas-recursion 声明的证书 id {declared} 没被注册成 instrument_certificate kind"
        );
        assert_eq!(
            entry_of_kind("instrument_certificate").map(|entry| entry.schema_id),
            Some(declared),
            "注册表里的 instrument_certificate 与拥有该类型的 crate 声明的 id 不一致"
        );
    }


    /// Web 表面的五个契约 id 必须已登记成 `web` 家族的 kind。
    ///
    /// 这五个 id 之前只在组件里声明：声明了但没登记 ⇒ 无法按版本寻址、
    /// 没有生成 schema、Python 侧 `schema_id(kind)` 查不到。
    #[test]
    fn the_web_family_is_registered_with_its_five_ids() {
        let family = families()
            .find(|family| family.name == "web")
            .expect("注册表里必须有 web 家族");
        let registered: BTreeMap<&str, &str> = family.ids.iter().copied().collect();
        let expected = [
            ("web_panels", "atlas.web_panels/1"),
            ("web_gap", "atlas.web_gap/1"),
            ("web_gap_report", "atlas.web_gap_report/1"),
            ("web_snapshot", "atlas.web_snapshot/1"),
            ("web_snapshot_report", "atlas.web_snapshot_report/1"),
        ];
        for (kind, schema_id) in expected {
            assert_eq!(
                registered.get(kind),
                Some(&schema_id),
                "web 家族里的 {kind} 的 id 与声明不一致"
            );
            assert_eq!(
                kind_of_schema(schema_id),
                Some(kind),
                "{schema_id} 反查不回 {kind}"
            );
            assert!(schema_of(kind).is_some(), "{kind} 生成不出 schema");
        }
        assert_eq!(
            family.kinds.len(),
            expected.len(),
            "web 家族多出了或少了 kind"
        );
    }
