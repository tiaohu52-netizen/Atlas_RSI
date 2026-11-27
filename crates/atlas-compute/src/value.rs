//! 通用值信封：点、集合、区间、锥、区域。
//!
//! 计算结果的 `value` 只承载**点值**；其余解形态用 `kind` + `values` /
//! `min,max` / `reason` 表达。这样：
//!
//! - 点值仍是原来的 JSON，不破坏既有消费方；
//! - 集合值是「同一测量身份下的多个候选」，不是数组型点值；
//! - 区间是实数轴上的有界闭区间，端点必须是有限数；
//! - 锥是生成元张成的非负组合，生成元逐个同单位；
//! - 区域是「知道解在这一块、但不可枚举」，必须说明原因，不冒充点集。
//!
//! 信封只描述**形状**，不替值下结论；可比性仍需值身份与参照。

use atlas_core::open_enum;
use serde_json::Value;

open_enum! {
    /// 一条结果的解形态。
    pub enum ValueKind {
        /// 唯一值。
        Point => "point",
        /// 有限候选集合（至少两个不同元素）。
        Set => "set",
        /// 实数轴上的有界区间。
        Interval => "interval",
        /// 生成元张成的锥（非负组合）。
        Cone => "cone",
        /// 不可枚举的区域。
        Region => "region",
    }
}

/// serde 默认：点值。
pub fn default_kind() -> ValueKind {
    ValueKind::Point
}

/// 稳定 JSON 身份：递归排序对象键。
///
/// 唯一实现在 `atlas_core::canonical_json`；集合去重与缓存键都依赖它，
/// 直接比较 `Value` 需要 O(n²)，大的 token 集合不可接受。
/// 整数按原精度保留；非有限数拒绝（`Err`），不折叠成默认串。
pub fn canonical_json(value: &Value) -> Result<String, String> {
    atlas_core::canonical_json(value)
}

/// 是否数字或同构数字数组。
pub fn numeric(value: &Value) -> bool {
    match value {
        Value::Number(_) => true,
        Value::Array(items) => !items.is_empty() && items.iter().all(numeric),
        _ => false,
    }
}
