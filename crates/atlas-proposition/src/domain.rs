//! 计算两个适用范围的覆盖关系与交集。
//!
//! [`Domain`] 是一个家族 + 若干声明轴（轴名 → 取值集合）；某轴缺省或空集 = 不限定该轴
//! （全集）。参照接纳（T20）的核心判据是**覆盖**：规律域 `outer` 覆盖命题域 `inner`
//! 当且仅当家族相同，且每个轴上 `outer` 的允许集 ⊇ `inner` 的允许集。规律只在自己
//! 覆盖的域内可作参照——**域外不外推**（与替代性证书同一宪法）。
//!
//! [`domain_intersect`] 给出两域的交（家族不同或某轴取值不相交 ⇒ 空域 `None`），
//! 供反例收窄规律域（revision）使用。两个运算都是纯集合运算，不读模型、不猜架构。

use std::collections::{BTreeMap, BTreeSet};

use crate::contract::Domain;

/// 一个域的轴允许集：缺省 / 空集都视为全集（不限定该轴）。
fn allowed<'a>(domain: &'a Domain, axis: &str) -> Option<&'a Vec<String>> {
    domain.axes.get(axis).filter(|values| !values.is_empty())
}

/// 两域涉及的全部轴名（并集，排序）。
fn axis_union<'a>(a: &'a Domain, b: &'a Domain) -> BTreeSet<&'a str> {
    let mut axes: BTreeSet<&str> = a.axes.keys().map(String::as_str).collect();
    axes.extend(b.axes.keys().map(String::as_str));
    axes
}

/// 覆盖判据：`outer` 是否覆盖 `inner`（`outer ⊇ inner`）。
///
/// 家族必须相同；逐轴：`outer` 全集 ⇒ 覆盖；`outer` 受限而 `inner` 全集 ⇒ 不覆盖；
/// 两者都受限 ⇒ `inner` 的每个取值都须在 `outer` 中。这是参照接纳的域匹配核。
pub fn domain_covers(outer: &Domain, inner: &Domain) -> bool {
    if outer.family != inner.family {
        return false;
    }
    for axis in axis_union(outer, inner) {
        match (allowed(outer, axis), allowed(inner, axis)) {
            (None, _) => {}
            (Some(_), None) => return false,
            (Some(o), Some(i)) => {
                if !i.iter().all(|value| o.contains(value)) {
                    return false;
                }
            }
        }
    }
    true
}

/// 域交：家族不同 ⇒ `None`；逐轴取允许集交（全集 ∩ X = X）；某轴交为空 ⇒ 空域 `None`。
///
/// 结果域只保留受限轴（全集轴省略），取值排序去重保持规范形。供反例收窄规律域使用。
pub fn domain_intersect(a: &Domain, b: &Domain) -> Option<Domain> {
    if a.family != b.family {
        return None;
    }
    let mut axes = BTreeMap::new();
    for axis in axis_union(a, b) {
        let values = match (allowed(a, axis), allowed(b, axis)) {
            (None, None) => None,
            (Some(x), None) | (None, Some(x)) => Some(x.clone()),
            (Some(x), Some(y)) => {
                let mut inter: Vec<String> =
                    x.iter().filter(|value| y.contains(value)).cloned().collect();
                if inter.is_empty() {
                    return None;
                }
                inter.sort();
                inter.dedup();
                Some(inter)
            }
        };
        if let Some(values) = values {
            axes.insert(axis.to_string(), values);
        }
    }
    Some(Domain { family: a.family.clone(), axes })
}

/// 从域中剔除一个点（按轴剔值），返回**保守子域**；无法安全表达时 `None`。
///
/// 只处理已在域中受限的轴：`point` 里的每个轴都必须有有限允许集，且取值在集合内；
/// 若某轴未声明（全集），有限取值集无法表达「全集减一点」⇒ `None`（调用方须保持待定）。
/// 某轴剔空 ⇒ `None`（没有剩余域）。
///
/// 多轴同时剔值是真实差集的**保守子集**：它还会剔除其它轴上同值的组合，只会更窄，
/// 绝不会把已证伪的点重新放回域内。这是本模块对「域只能表达乘积」的显式让步。
pub fn domain_without_point(domain: &Domain, point: &BTreeMap<String, String>) -> Option<Domain> {
    if point.is_empty() {
        return None;
    }
    let mut result = domain.clone();
    for (axis, value) in point {
        let allowed = result.axes.get(axis)?;
        if !allowed.iter().any(|candidate| candidate == value) {
            return None;
        }
        let mut rest: Vec<String> =
            allowed.iter().filter(|candidate| *candidate != value).cloned().collect();
        if rest.is_empty() {
            return None;
        }
        rest.sort();
        rest.dedup();
        let mut axes = BTreeMap::new();
        axes.insert(axis.clone(), rest);
        // 差集 = 与「该轴剔除该取值、其它轴不限定」的域取交（`domain_intersect` 首个消费方）。
        let minus = Domain { family: domain.family.clone(), axes };
        result = domain_intersect(&result, &minus)?;
    }
    Some(result)
}

#[cfg(test)]
mod tests;
