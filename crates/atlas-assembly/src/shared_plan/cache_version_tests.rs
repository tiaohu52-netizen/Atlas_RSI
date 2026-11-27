use super::cache::{apply_code_version, empty_cache, CacheManifest};
use super::*;
use serde_json::json;

fn typed() -> TypedValue {
    TypedValue {
        schema: "atlas.value.number/1".into(),
        value: json!(1),
    }
}

fn cache(version: &str) -> CacheManifest {
    CacheManifest {
        schema: SCHEMA_SHARED_CACHE.into(),
        code_version: version.into(),
        access_counter: 0,
        entries: BTreeMap::from([(
            "k".to_string(),
            CacheEntry {
                value: typed(),
                provenance: None,
                semantic: None,
                last_used: 0,
            },
        )]),
    }
}

#[test]
fn code_version_mismatch_clears_cache_entries() {
    let mut stale = cache("old");
    apply_code_version(&mut stale, "new");
    assert!(stale.entries.is_empty());
    assert_eq!(stale.code_version, "new");

    let mut current = cache("new");
    apply_code_version(&mut current, "new");
    assert_eq!(current.entries.len(), 1);
    apply_code_version(&mut current, "");
    assert_eq!(current.entries.len(), 1);
    assert_eq!(current.code_version, "new");
}

#[test]
fn empty_cache_uses_build_code_version() {
    let cache = empty_cache();
    assert_eq!(
        cache.code_version,
        option_env!("ATLAS_CODE_VERSION").unwrap_or("")
    );
    assert!(cache.entries.is_empty());
}
