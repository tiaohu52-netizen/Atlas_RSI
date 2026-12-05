//! The hand-calc loop panel.
//!
//! The panel only reads: the loop list, the budget and the next missing edge.
//! A closure is a local closure, not a judgement that the claim is true.

use atlas_handcalc::{HandcalcEdge, HandcalcStore};
use serde_json::{json, Value};

use super::gaps::Gap;

/// The hand-calc store of this host, when the work root is configured.
pub(crate) fn store() -> Option<HandcalcStore> {
    HandcalcStore::from_env().ok()
}

/// The loop list read from the work root.
///
/// 读不出来不是「没有 loop」：store 不可解析或清单读取失败时，面板收到的是
/// 一条带原因的 `status: error` 条目，而不是一个与「确实没有 loop」不可区分
/// 的空集合。
pub(crate) fn loops(store: Option<&HandcalcStore>) -> Vec<Value> {
    let Some(store) = store else {
        return vec![unreadable_row(
            "ATLAS_WORK 未配置，手算 loop 清单不可读".to_string(),
        )];
    };
    let manifests = match atlas_handcalc::list(store) {
        Ok(manifests) => manifests,
        Err(error) => {
            return vec![unreadable_row(format!(
                "手算 loop 清单不可读（{}）：{error}",
                store.work_root().display()
            ))];
        }
    };
    manifests
        .iter()
        .map(|manifest| {
            let next = atlas_handcalc::next(store, &manifest.id)
                .ok()
                .and_then(|result| result.edge);
            json!({
                "id": manifest.id,
                "title": manifest.title,
                "claim": manifest.claim.statement,
                "status": manifest.status,
                "budget": manifest.budget,
                "next_edge": next.map(|edge| edge_value(&edge)),
            })
        })
        .collect()
}

/// One row that says the list could not be read, with the reason attached.
fn unreadable_row(reason: String) -> Value {
    json!({
        "id": Value::Null,
        "title": "手算 loop 清单",
        "claim": reason,
        "status": "error",
        "budget": Value::Null,
        "next_edge": Value::Null,
    })
}

/// The next-edge summary of one loop.
fn edge_value(edge: &HandcalcEdge) -> Value {
    json!({
        "kind": edge.kind,
        "key": edge.key,
        "instruction": edge.instruction,
        "unlock_condition": edge.unlock_condition,
        "blocked_by": edge.blocked_by,
        "atlas_route": edge.atlas_route,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn temp_root(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "atlas-handcalc-{tag}-{}-{nanos}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create temp root");
        path
    }

    /// 5. 清单读失败必须是一条错误条目，不能是与「没有 loop」同形的空数组。
    #[test]
    fn an_unreadable_loop_list_is_a_row_not_an_empty_list() {
        let root = temp_root("unreadable");
        let store = HandcalcStore::at(root.clone());
        let loop_dir = store.loops_root().join("broken");
        std::fs::create_dir_all(&loop_dir).expect("create loop dir");
        std::fs::write(loop_dir.join("loop.json"), "{ this is not json").expect("write manifest");
        let rows = loops(Some(&store));
        assert_eq!(rows.len(), 1, "读失败必须产生一条错误条目：{rows:?}");
        assert_eq!(rows[0]["status"], "error", "{rows:?}");
        assert!(
            rows[0]["claim"].as_str().unwrap_or("").contains("不可读"),
            "错误条目必须带原因：{rows:?}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// 5. store 不可解析（ATLAS_WORK 未配置）同样不是「没有 loop」。
    #[test]
    fn a_store_that_cannot_be_resolved_is_a_row_not_an_empty_list() {
        let rows = loops(None);
        assert_eq!(rows.len(), 1, "store 不可解析必须产生一条错误条目：{rows:?}");
        assert_eq!(rows[0]["status"], "error", "{rows:?}");
    }
}

/// The gaps the hand-calc loops declare.
pub(crate) fn gaps(store: Option<&HandcalcStore>) -> Vec<Gap> {
    let Some(store) = store else {
        return Vec::new();
    };
    let manifests = match atlas_handcalc::list(store) {
        Ok(manifests) => manifests,
        Err(error) => {
            return vec![Gap::host(format!("手算 loop 清单不可读：{error}"))];
        }
    };
    let mut gaps = Vec::new();
    for manifest in &manifests {
        let result = match atlas_handcalc::next(store, &manifest.id) {
            Ok(result) => result,
            Err(error) => {
                gaps.push(Gap::host(format!("手算 loop {} 不可读：{error}", manifest.id)));
                continue;
            }
        };
        let Some(edge) = result.edge else {
            continue;
        };
        let status = match edge.blocked_by.as_deref() {
            Some("budget") => "budget_exhausted",
            Some("unavailable_authority") => "needs_backend",
            _ => "missing",
        };
        let next_edge = edge
            .unlock_condition
            .clone()
            .filter(|value| !value.trim().is_empty())
            .or_else(|| {
                Some(edge.instruction.clone()).filter(|value| !value.trim().is_empty())
            })
            .unwrap_or_else(|| format!("补齐手算证据以关闭这条边（{}）", edge.key));
        gaps.push(Gap::new(
            "handcalc",
            manifest.id.clone(),
            status,
            format!("手算 loop 还有一条待补的边：{}", edge.instruction),
            Some(next_edge),
            edge.atlas_route.clone(),
        ));
    }
    gaps
}
