//! bundle 轴形状规则（`bundle.axis_labels_match_shape`）在秩 ≥ 2 上的配对判据。
//!
//! 为什么要单独一张：worker 现在会发秩 2 的 L1 读数（例如 `[1, 64]` 的 next-token
//! logits，position 一条标签、feature 六十四条）。`axes` 在契约里是按轴名排序的映射，
//! 没有「第 i 条轴 = 第 i 维」这一信息，所以能判的形式只有「轴数等于秩 + 两侧长度
//! 一一配对」；旧实现只比 `shape[0]`，那份合法读数会被判成违例并拦死整条测量链
//! （实测：`atlas compute run` 因 bundle 未过闸而失败）。

use super::*;

/// 秩 ≥ 2 的 bundle 怎么配轴：`axes` 是 BTreeMap（按名字排序，契约里没有
/// 「第 i 条轴 = 第 i 维」），所以能判的形式是「轴数等于秩 **且** 两侧长度一一配对」。
/// 旧实现只比 `shape[0]`：worker 现在发的 `[1, 64]` L1 logits（position 一个标签、
/// feature 六十四个标签）是**合法**读数，却被旧规则判成违例而拦死整条测量链。
#[test]
fn axis_labels_pair_by_length_for_rank_two_bundles() {
    // 这一张测的是**没声明维序**时的多重集合判据；声明过的走逐维核对，见下一个用例。
    fn undeclared(artifact: &mut Value) {
        artifact.as_object_mut().unwrap().remove("axis_of_dim");
    }
    let features: Vec<Value> = (0..64i64).map(|index| json!(index)).collect();
    let mut good = bundle_json();
    good["value"]["shape"] = json!([1, 64]);
    good["axes"] = json!({
        "feature": {"name": "feature", "labels": features},
        "position": {"name": "position", "labels": [0]},
    });
    undeclared(&mut good);
    let report = check_artifact(KIND_BUNDLE, &good);
    let entry = entry_of(&report, ID_AXIS_LABELS);
    assert!(entry.ok, "合法的秩 2 形状不该被轴规则拦下：{:?}", entry.details);

    // 反例：64 个标签配 shape [1, 2] —— 旧规则比的是 shape[0]=1，看不见这一处。
    let mut broken = bundle_json();
    undeclared(&mut broken);
    broken["value"]["shape"] = json!([1, 2]);
    broken["axes"] = json!({
        "feature": {"name": "feature", "labels": (0..64i64).map(|index| json!(index)).collect::<Vec<_>>()},
        "position": {"name": "position", "labels": [0]},
    });
    assert_rule_fired(&check_artifact(KIND_BUNDLE, &broken), ID_AXIS_LABELS);

    // 轴数不等于秩：缺一条轴就是缺，不默认「剩下的那条只管第一维」。
    let mut short = bundle_json();
    undeclared(&mut short);
    short["value"]["shape"] = json!([1, 64]);
    short["axes"] = json!({"position": {"name": "position", "labels": [0]}});
    let report = check_artifact(KIND_BUNDLE, &short);
    assert_rule_fired(&report, ID_AXIS_LABELS);
    assert!(
        entry_of(&report, ID_AXIS_LABELS).details
            .iter()
            .any(|detail| detail.contains("轴 1 条与值秩 2")),
        "{:?}",
        entry_of(&report, ID_AXIS_LABELS).details
    );
}

/// 声明了 `axis_of_dim`（每一维是哪条轴）就逐维精确核对。
///
/// **为什么值得多这一层**：按轴选元素（`atlas compute compare --left-select`）读的
/// 就是这个映射。多重集合判据只看「标签数能不能凑上维长」，`[2,4]` 写成
/// `axis_of_dim = ["feature","position"]`（feature 四条标签配第一维 2）它照样放过 ——
/// 于是选出来的是**另一个元素**，一个「看着像数」的假读数。
#[test]
fn declared_axis_order_is_checked_dimension_by_dimension() {
    let axes = json!({
        "position": {"name": "position", "labels": [0, 1]},
        "feature": {"name": "feature", "labels": [0, 1, 2, 3]},
    });

    let mut good = bundle_json();
    good["value"]["shape"] = json!([2, 4]);
    good["axes"] = axes.clone();
    good["axis_of_dim"] = json!(["position", "feature"]);
    let report = check_artifact(KIND_BUNDLE, &good);
    assert!(entry_of(&report, ID_AXIS_LABELS).ok,
        "逐维对得上的声明不该被拦下：{:?}", entry_of(&report, ID_AXIS_LABELS).details);

    // 同一条读数，把维序说反：多重集合看不出问题，逐维核对看得出。
    let mut swapped = bundle_json();
    swapped["value"]["shape"] = json!([2, 4]);
    swapped["axes"] = axes.clone();
    swapped["axis_of_dim"] = json!(["feature", "position"]);
    let report = check_artifact(KIND_BUNDLE, &swapped);
    assert_rule_fired(&report, ID_AXIS_LABELS);
    assert!(
        entry_of(&report, ID_AXIS_LABELS).details
            .iter()
            .any(|detail| detail.contains("第 0 维长度 2")),
        "{:?}", entry_of(&report, ID_AXIS_LABELS).details
    );

    // 指向不存在的轴 / 维数与秩不符 / 重复声明：都是「选不出元素」的写法，直接拒。
    for (bad_order, needle) in [
        (json!(["position", "vocab"]), "没有这条轴"),
        (json!(["position"]), "声明 1 维"),
        (json!(["position", "position"]), "重复声明"),
    ] {
        let mut artifact = bundle_json();
        artifact["value"]["shape"] = json!([2, 4]);
        artifact["axes"] = axes.clone();
        artifact["axis_of_dim"] = bad_order;
        let report = check_artifact(KIND_BUNDLE, &artifact);
        assert_rule_fired(&report, ID_AXIS_LABELS);
        assert!(
            entry_of(&report, ID_AXIS_LABELS).details.iter().any(|d| d.contains(needle)),
            "{needle} 应当出现在 {:?}", entry_of(&report, ID_AXIS_LABELS).details
        );
    }
}
