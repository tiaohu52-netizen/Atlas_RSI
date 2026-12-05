//! 定义身份（设计 §2.3）：估计器与聚合口径的身份是**其定义的内容摘要**，名字只作展示。
//!
//! 之前 `Caliber.estimator` / `Caliber.aggregation` 是自由字符串，「estimator 不混」只能
//! 靠字符串相等：同名不同义会被当成可比，同义不同名会被拒绝，两者都违反 ATLAS.md §4 的
//! 可比性条件。这里把判据换成三条：
//!
//! 1. 两个读数可比，当且仅当**定义摘要相同**，或存在一条**声明过的、可检查的**等价/换算关系；
//! 2. 名字只用于展示与诊断，永远不参与判定；
//! 3. 没有定义（外部后端只给名字）时身份强度是 [`IdentityStrength::NameOnly`]，
//!    比较结论最多 [`Comparability::Undetermined`]——**名字相等不构成可比**。
//!
//! 摘要由规范化后的 IR 定义算出；规范化与哈希都在能看见公式库的上层做
//! （`atlas-core` 只允许 serde / serde_json / schemars / thiserror，不含哈希实现），
//! 本模块只提供稳定字节串 [`canonical_json`] 与判定规则本身。

use std::fmt;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::bundle::Caliber;
use crate::snapshot::Digest;

/// 摘要在 wire 上的载体：`caliber.extra` 里放定义摘要的键。
///
/// 键名是契约词汇，不是模型专属记号；定义本体放在 `…_definition` 里，
/// 摘要放在 `…_digest` 里，两者都给时以摘要为准（摘要必须由定义规范化算出）。
pub const ESTIMATOR_DIGEST_KEY: &str = "estimator_digest";
/// 聚合口径的定义摘要键。
pub const AGGREGATION_DIGEST_KEY: &str = "aggregation_digest";
/// 估计器的 IR 定义（规范化前的原文或 JSON 片段）。
pub const ESTIMATOR_DEFINITION_KEY: &str = "estimator_definition";
/// 聚合口径的 IR 定义。
pub const AGGREGATION_DEFINITION_KEY: &str = "aggregation_definition";
/// 声明过的等价/换算关系列表键，值是按摘要配对的数组。
pub const EQUIVALENCES_KEY: &str = "estimator_equivalences";

/// 一条定义摘要的可接受前缀：`sha256:<hex>`（与 `Digest` 的写法一致）。
const DIGEST_PREFIXES: [&str; 3] = ["sha256:", "sha512:", "blake3:"];

/// 身份强度：定义摘要还是只有名字。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdentityStrength {
    /// 有可复算的定义，身份是它的内容摘要。
    Defined,
    /// 只有名字：外部后端只报告了一个称呼。
    NameOnly,
}

impl fmt::Display for IdentityStrength {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Defined => formatter.write_str("defined"),
            Self::NameOnly => formatter.write_str("name_only"),
        }
    }
}

/// 一个估计器 / 聚合口径的身份。
#[derive(Debug, Clone, PartialEq)]
pub struct DefinitionIdentity {
    /// 展示名（`atlas_forward.run_row`、`mean_over_rows(...)`……）。
    pub display: String,
    /// 定义的内容摘要；`None` 表示没有定义，只有名字。
    pub digest: Option<Digest>,
}

impl DefinitionIdentity {
    /// 由展示名与可选摘要构造：有摘要即 `defined`。
    pub fn new(display: impl Into<String>, digest: Option<Digest>) -> Self {
        Self {
            display: display.into(),
            digest,
        }
    }
    /// 只有名字的身份（外部后端只给称呼）。
    pub fn name_only(display: impl Into<String>) -> Self {
        Self {
            display: display.into(),
            digest: None,
        }
    }
    /// 这个称呼本身是否已经是摘要（`sha256:…`）：是就升级为 defined。
    ///
    /// 迁移期的现实是：有些生产者直接把定义摘要写进 `estimator` 字段。
    /// 与其把它当普通名字，不如认出来并按摘要判定。
    pub fn parse(display: &str) -> Self {
        match digest_from_str(display) {
            Some(digest) => Self {
                display: display.to_string(),
                digest: Some(digest),
            },
            None => Self::name_only(display),
        }
    }
    /// 身份强度。
    pub fn strength(&self) -> IdentityStrength {
        if self.digest.is_some() {
            IdentityStrength::Defined
        } else {
            IdentityStrength::NameOnly
        }
    }
    /// 是否有可复算的定义。
    pub fn is_defined(&self) -> bool {
        self.digest.is_some()
    }
}

/// 一条**声明过的**等价 / 换算关系：按摘要配对，不按名字配对。
///
/// `via` 是承载换算的 operation / 公式名，用来让结论可追溯（「靠哪条声明比上的」）；
/// 关系本身必须由 IR 声明并能被检查，不是实现里的一次口头约定。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DeclaredEquivalence {
    /// 一侧定义摘要。
    pub from: Digest,
    /// 另一侧定义摘要。
    pub to: Digest,
    /// 声明这条关系的 operation / 公式名。
    pub via: String,
    /// 换算参数（口径参数，来自 IR，不是代码里的常量）。
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub params: Map<String, Value>,
}

impl DeclaredEquivalence {
    /// 是否覆盖这一对摘要（两个方向都算覆盖）。
    pub fn covers(&self, left: &Digest, right: &Digest) -> bool {
        (self.from == *left && self.to == *right) || (self.from == *right && self.to == *left)
    }
}

/// 两个定义身份的比对结论。
#[derive(Debug, Clone, PartialEq)]
pub enum Comparability {
    /// 同一个定义。
    Same,
    /// 定义不同，但有一条声明过的等价 / 换算关系覆盖。
    Declared {
        /// 关系来自哪个 operation / 公式。
        via: String,
    },
    /// 两个都有定义，且没有声明过的关系：不可比。
    Incomparable,
    /// 至少一侧没有定义：身份强度不足，最多 undetermined。
    Undetermined {
        /// 缺的是哪一侧的定义（展示名）。
        missing: Vec<String>,
    },
}

/// 判定两个定义身份是否可比。
///
/// 规则全部来自定义摘要与声明的关系；`display` 只出现在结论里用于说明，不参与判定。
/// 名字相等**不**构成可比：两侧都只有名字时结论是 [`Comparability::Undetermined`]，
/// 因为「同名的两个实现是否同义」本身没有证据（设计 §2.3）。
pub fn compare_definition(
    left: &DefinitionIdentity,
    right: &DefinitionIdentity,
    declared: &[DeclaredEquivalence],
) -> Comparability {
    let (Some(left), Some(right)) = (left.digest.as_ref(), right.digest.as_ref()) else {
        let mut missing = Vec::new();
        if left.digest.is_none() {
            missing.push(left.display.clone());
        }
        if right.digest.is_none() && right.digest_ne(&left) {
            missing.push(right.display.clone());
        }
        return Comparability::Undetermined { missing };
    };
    if left == right {
        return Comparability::Same;
    }
    if let Some(item) = declared.iter().find(|item| item.covers(left, right)) {
        return Comparability::Declared {
            via: item.via.clone(),
        };
    }
    Comparability::Incomparable
}

/// 比较**入场**结论：在 `comparable_with` 的分维面之外，估计器这一维单独给一票。
#[derive(Debug, Clone, PartialEq)]
pub enum Admission {
    /// 同一份定义（摘要相同），或名字不同但摘要相同 —— 后者是扩充：以前会被拒。
    Comparable,
    /// 定义不同，但有一条声明过、可检查的等价 / 换算关系。
    Declared {
        /// 承载换算的 operation / 公式名。
        via: String,
    },
    /// 定义摘要不同，且没有声明过关系；或名字不同又都没有定义（estimator 不混）。
    Incomparable {
        /// 说明（含两侧的展示名与摘要，便于人复核）。
        why: String,
    },
    /// 只有名字、没有可复算的定义摘要（name_only）⇒ 最多 undetermined。
    Undetermined {
        /// 缺的是哪一侧的定义。
        why: String,
    },
}

/// 估计器这一维的入场判定（设计 §2.3 的三条规则）。
///
/// 顺序是有意的：
///
/// 1. 两侧都有摘要 → 只看摘要（同 → 可比，即便名字不同；异 → 找声明过的等价关系，找不到就不可比）；
/// 2. 名字已经不同，又拿不出定义 → 按 ATLAS.md §4「estimator 不混」拒绝；
/// 3. 名字相同但没有定义摘要 → **不**当成可比，降为 undetermined。
///    这条正是设计点名的旧病：「同名不同义会被当成可比」。
pub fn estimator_admission(
    left: &DefinitionIdentity,
    right: &DefinitionIdentity,
    declared: &[DeclaredEquivalence],
) -> Admission {
    match compare_definition(left, right, declared) {
        Comparability::Same => return Admission::Comparable,
        Comparability::Declared { via } => return Admission::Declared { via },
        Comparability::Incomparable => {}
        Comparability::Undetermined { missing } => {
            if left.display != right.display {
                return Admission::Incomparable {
                    why: format!(
                        "估计器名字不同（`{}` / `{}`）且没有可复算的定义摘要；estimator 不混，拒绝比较",
                        left.display, right.display
                    ),
                };
            }
            return Admission::Undetermined {
                why: format!(
                    "两侧都只声明了名字 `{}`，身份强度 name_only：缺定义摘要（{}）⇒ 最多 undetermined",
                    left.display,
                    if missing.is_empty() {
                        "both".to_string()
                    } else {
                        missing.join(" / ")
                    }
                ),
            };
        }
    }
    Admission::Incomparable {
        why: format!(
            "定义摘要不同（`{}` = {}，`{}` = {}），且没有声明过的等价 / 换算关系",
            left.display,
            left.digest.as_ref().map(|item| item.0.as_str()).unwrap_or("?"),
            right.display,
            right.digest.as_ref().map(|item| item.0.as_str()).unwrap_or("?")
        ),
    }
}

impl DefinitionIdentity {
    fn digest_ne(&self, other: &Self) -> bool {
        self.display != other.display || self.digest != other.digest
    }
}

/// 把字符串认成摘要：算法前缀与该算法的十六进制宽度同时成立；普通名字保持 name_only。
pub fn digest_from_str(value: &str) -> Option<Digest> {
    let trimmed = value.trim();
    DIGEST_PREFIXES.iter().find_map(|prefix| {
        let hex = trimmed.strip_prefix(*prefix)?;
        let width = match *prefix {
            "sha512:" => 128usize,
            _ => 64usize,
        };
        let lowercase_hex = hex
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
        (hex.len() == width && lowercase_hex).then(|| Digest(trimmed.to_string()))
    })
}

/// 从 JSON 值里取定义摘要：接受 `estimator_digest` 这类键的字符串或 `{ "digest": … }` 形态。
pub fn digest_of(value: &Value) -> Option<Digest> {
    match value {
        Value::String(text) => digest_from_str(text),
        Value::Object(map) => map
            .get("digest")
            .and_then(Value::as_str)
            .and_then(digest_from_str),
        _ => None,
    }
}

/// 读出 `caliber.extra` 里声明过的等价关系数组。
pub fn declared_equivalences(extra: &Map<String, Value>) -> Vec<DeclaredEquivalence> {
    let Some(Value::Array(items)) = extra.get(EQUIVALENCES_KEY) else {
        return Vec::new();
    };
    items
        .iter()
        .filter_map(|item| {
            let object = item.as_object()?;
            let from = digest_of(object.get("from")?)?;
            let to = digest_of(object.get("to")?)?;
            let via = object.get("via").and_then(Value::as_str).unwrap_or("");
            if via.trim().is_empty() {
                // 没有声明承载换算的 operation，这条关系不可检查，因此不算声明。
                return None;
            }
            Some(DeclaredEquivalence {
                from,
                to,
                via: via.to_string(),
                params: object
                    .get("params")
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default(),
            })
        })
        .collect()
}

impl Caliber {
    /// 估计器身份：`extra.estimator_digest`（或定义体）优先，否则只有名字。
    ///
    /// 「只有名字」不是宽容的默认，而是设计要求的降级：外部后端只给称呼时，
    /// 比较结论最多 `undetermined`，不允许静默相减或聚合。
    pub fn estimator_identity(&self) -> DefinitionIdentity {
        identity_of(
            &self.estimator,
            self.extra.get(ESTIMATOR_DIGEST_KEY),
            self.extra.get(ESTIMATOR_DEFINITION_KEY),
        )
    }
    /// 聚合口径身份：同上，读 `aggregation_*` 键。
    pub fn aggregation_identity(&self) -> DefinitionIdentity {
        identity_of(
            &self.aggregation,
            self.extra.get(AGGREGATION_DIGEST_KEY),
            self.extra.get(AGGREGATION_DEFINITION_KEY),
        )
    }
    /// 本口径声明过的等价关系。
    pub fn equivalences(&self) -> Vec<DeclaredEquivalence> {
        declared_equivalences(&self.extra)
    }
}

fn identity_of(
    display: &str,
    digest: Option<&Value>,
    definition: Option<&Value>,
) -> DefinitionIdentity {
    if let Some(found) = digest.and_then(digest_of) {
        return DefinitionIdentity::new(display, Some(found));
    }
    // 定义体在场但没有摘要：仍然算 `name_only`——摘要必须由规范化算出，
    // 这里不猜「这份定义和那份是不是同一个」。
    let _ = definition;
    DefinitionIdentity::parse(display)
}

/// 稳定字节串：递归排序对象键，用于「同一定义在任何进程里得到同一串」。
///
/// 这是等价判定的**输入**而不是结论；哈希由上层（能依赖 `sha2` 的 crate）完成。
/// 整数按原精度输出（`u64` 超出 `f64` 精度时不得悄悄变成相邻偶数）；
/// 浮点按 `f64` 的最短往返写法输出，`NaN` / `Infinity` 拒绝——它们不是读数。
pub fn canonical_json(value: &Value) -> Result<String, String> {
    let mut out = String::new();
    write_value(value, &mut out)?;
    Ok(out)
}

fn write_value(value: &Value, out: &mut String) -> Result<(), String> {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(flag) => out.push_str(if *flag { "true" } else { "false" }),
        Value::Number(number) => {
            if let Some(int) = number.as_i64() {
                out.push_str(&int.to_string());
            } else if let Some(uint) = number.as_u64() {
                out.push_str(&uint.to_string());
            } else {
                let Some(inner) = number.as_f64() else {
                    return Err("定义里的数字不是有限数".to_string());
                };
                if !inner.is_finite() {
                    return Err("定义含 NaN / Inf；不能作为口径的一部分".to_string());
                }
                out.push_str(&format!("{inner:?}"));
            }
        }
        Value::String(text) => out.push_str(&format!("{text:?}")),
        Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                write_value(item, out)?;
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            out.push('{');
            for (index, key) in keys.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                out.push_str(&format!("{key:?}"));
                out.push(':');
                write_value(&map[*key], out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;


#[cfg(test)]
mod digest_width {
    use super::digest_from_str;

    #[test]
    fn truncated_digests_are_not_definition_identities() {
        for value in ["sha256:0000", "sha256:a", "sha256:deadbeef", "sha256:ABCDEF"] {
            assert!(digest_from_str(value).is_none(), "{}", value);
        }
    }

    #[test]
    fn full_width_digests_are_definition_identities() {
        for value in [
            format!("sha256:{}", "a".repeat(64)),
            format!("sha512:{}", "b".repeat(128)),
            format!("blake3:{}", "c".repeat(64)),
        ] {
            assert!(digest_from_str(&value).is_some(), "{}", value);
        }
    }
}
