//! 命题组件的四份契约与判定核。
//!
//! 改进的单位是**命题**：一条公式 + 适用域 + falsifier（可证伪判据）。命题被
//! 检验后可根据支持记录提出规律，用户批准并提供跨模型测量后
//! 成为下游参照。四份契约把这条链上的每一步都写成可复算的账本：
//!
//! - [`Proposition`] `atlas.proposition/1`：公式 + 域 + falsifier + 状态；
//! - [`Counterexample`] `atlas.counterexample/1`：一次攻击的测量、期望、falsifier 与判定；
//! - [`Law`] `atlas.law/1`：支持证据 + 反例 + 可选迁移，`authority` 永远是 `proposal`；
//! - [`LawReference`] `atlas.law_reference/1`：被批准且带不确定度界的规律参照。
//!
//! 判定核 [`recompute_verdict`] 用区间传播：测量值带不确定度 ⇒ 偏差是一个区间，
//! 只有区间整体落在 falsifier 谓词的同一侧才给 `refuted` / `survived`，跨界一律
//! `undetermined`。缺不确定度界 ⇒ `undetermined`，不补 0、不猜。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// `atlas.proposition/1`。
pub const SCHEMA_PROPOSITION: &str = "atlas.proposition/1";
/// `atlas.counterexample/1`。
pub const SCHEMA_COUNTEREXAMPLE: &str = "atlas.counterexample/1";
/// `atlas.law/1`。
pub const SCHEMA_LAW: &str = "atlas.law/1";
/// `atlas.law_reference/1`。
pub const SCHEMA_LAW_REFERENCE: &str = "atlas.law_reference/1";
/// `atlas.transfer/1`：锚点迁移测量（规律的偏差 + 不确定度界）。
pub const SCHEMA_TRANSFER: &str = "atlas.transfer/1";

/// 判定：falsifier 谓词在不确定度区间上稳健为真 ⇒ 命题被证伪。
pub const VERDICT_REFUTED: &str = "refuted";
/// 判定：falsifier 谓词在不确定度区间上稳健为假 ⇒ 命题得到支持。
pub const VERDICT_SURVIVED: &str = "survived";
/// 判定：区间跨界或欠缺不确定度 ⇒ 未判定（不补 0、不猜）。
pub const VERDICT_UNDETERMINED: &str = "undetermined";

/// 全部判定。
pub const VERDICTS: [&str; 3] = [VERDICT_REFUTED, VERDICT_SURVIVED, VERDICT_UNDETERMINED];

/// falsifier 方向：`|value − expected| > threshold` 为真即证伪（命题主张接近）。
pub const DIRECTION_ABS_GT: &str = "abs_gt";
/// falsifier 方向：`|value − expected| < threshold` 为真即证伪（命题主张分离）。
pub const DIRECTION_ABS_LT: &str = "abs_lt";
/// falsifier 方向：`value − expected > threshold` 为真即证伪（命题主张上界）。
pub const DIRECTION_GT: &str = "gt";
/// falsifier 方向：`value − expected < threshold` 为真即证伪（命题主张下界）。
pub const DIRECTION_LT: &str = "lt";

/// 全部 falsifier 方向。四个方向都作用在偏差 `d = value − expected` 上。
pub const DIRECTIONS: [&str; 4] = [
    DIRECTION_ABS_GT,
    DIRECTION_ABS_LT,
    DIRECTION_GT,
    DIRECTION_LT,
];

/// 命题状态：刚定义，尚未被攻击。
pub const STATUS_PROPOSED: &str = "proposed";
/// 命题状态：在已测范围内得到支持。
pub const STATUS_SURVIVED: &str = "survived";
/// 命题状态：只在子域内得到支持（域被反例收窄）。
pub const STATUS_DOMAIN_RESTRICTED: &str = "domain_restricted";
/// 命题状态：被反例证伪。
pub const STATUS_REFUTED: &str = "refuted";
/// 规律状态：在已测域内被支撑且无反例。
pub const STATUS_SUPPORTED: &str = "supported";

/// 命题允许的状态。
pub const PROPOSITION_STATUSES: [&str; 4] = [
    STATUS_PROPOSED,
    STATUS_SURVIVED,
    STATUS_DOMAIN_RESTRICTED,
    STATUS_REFUTED,
];

/// 规律允许的状态。
pub const LAW_STATUSES: [&str; 2] = [STATUS_SUPPORTED, STATUS_DOMAIN_RESTRICTED];

/// 权威：组件产出永远是提案，不替用户批准。
pub const AUTHORITY_PROPOSAL: &str = "proposal";
/// 权威：用户已批准（外部执行的批准端）。
pub const AUTHORITY_USER_RATIFIED: &str = "user_ratified";

/// 全部权威。
pub const AUTHORITIES: [&str; 2] = [AUTHORITY_PROPOSAL, AUTHORITY_USER_RATIFIED];

/// 适用域：一个家族 + 若干声明轴（轴名 → 取值集合）。空轴 = 不限定该轴。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Domain {
    /// 对象家族（自由串，由命题声明，不按模型家族写分支）。
    pub family: String,
    /// 声明轴 → 取值集合（规范形：键由 BTreeMap 排序，值在 `define` 时排序去重）。
    #[serde(default)]
    pub axes: BTreeMap<String, Vec<String>>,
}

/// 可证伪判据：测量哪个量、阈值多少、哪个方向为真即证伪。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Falsifier {
    /// 被测量的量名（攻击时 `measurement.quantity` 必须与之相同）。
    pub measurement: String,
    /// 阈值（非负有限数；偏差与它比较）。
    pub threshold: f64,
    /// 方向（[`DIRECTIONS`] 之一）。
    pub direction: String,
}

/// 一次测量：量名、值、可选不确定度界。缺界 ⇒ 判定只能 `undetermined`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Measurement {
    /// 量名。
    pub quantity: String,
    /// 测得值（有限数）。
    pub value: f64,
    /// 不确定度半宽（非负有限数）；缺省 = 没有可声明的界。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty: Option<f64>,
}

/// 出处：哪个 session、哪个操作产出了这条记录。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Provenance {
    /// session id。
    pub session: String,
    /// 操作 id（如 `proposition.attack`）。
    pub operation: String,
}

/// `atlas.proposition/1` 根对象。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Proposition {
    /// 格式版本。
    pub schema: String,
    /// 命题 id（稳定、可被反例与规律引用）。
    pub id: String,
    /// 人话陈述。
    pub statement: String,
    /// 公式（自由串，解释权在命题；Atlas 不解析它，只按 falsifier 测量判定）。
    pub formula: String,
    /// 适用域。
    pub domain: Domain,
    /// 可证伪判据。
    pub falsifier: Falsifier,
    /// 状态（[`PROPOSITION_STATUSES`] 之一）。
    pub status: String,
    /// 证据指针（反例 id / session 产物路径）。
    #[serde(default)]
    pub evidence: Vec<String>,
}

/// `atlas.counterexample/1` 根对象：一次攻击的完整可复算记录。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Counterexample {
    /// 格式版本。
    pub schema: String,
    /// 被攻击的命题 id。
    pub proposition: String,
    /// 被攻击命题的公式原文（同 ID 不同公式不得计为同一支撑；旧 `/1` 可缺）。
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub proposition_formula: String,
    /// 被攻击的对象（artifact 路径 / id）。
    pub artifact: String,
    /// 对象摘要（sha256；同名不证明同一）。
    pub artifact_digest: String,
    /// 被攻击对象在各声明轴上的取值（轴名 → 取值）。
    ///
    /// 缺省 = 未声明：判定仍可复算，但 `restrict_domain` 无法定位被证伪的点，
    /// 只能保持 `undetermined`，不猜。attack 时要求轴在命题域中已声明且取值在允许集内。
    #[serde(default)]
    pub object_axes: BTreeMap<String, String>,
    /// 攻击所用的 falsifier（从命题复制，使判定可独立复算）。
    pub falsifier: Falsifier,
    /// 测得的量。
    pub measurement: Measurement,
    /// 命题公式在该对象上预测的期望值。
    pub expected: f64,
    /// 判定（[`VERDICTS`] 之一；必须等于 [`recompute_verdict`] 的复算结果）。
    pub verdict: String,
    /// 出处。
    pub provenance: Provenance,
}

/// 锚点迁移测量：规律在另一个锚点对象上的偏差与不确定度。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Transfer {
    /// 格式版本。
    pub schema: String,
    /// 迁移锚点对象（artifact 路径 / id）。
    pub anchor: String,
    /// 锚点上测得的偏差（非负有限数）。
    pub deviation: f64,
    /// 偏差的不确定度半宽；缺省 = 没有界，规律不能成为参照。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty: Option<f64>,
}

/// `atlas.law/1` 记录由支持证据提出的规律。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Law {
    /// 格式版本。
    pub schema: String,
    /// 规律 id。
    pub id: String,
    /// 公式（继承自命题）。
    pub formula: String,
    /// 适用域（被反例收窄后的域）。
    pub domain: Domain,
    /// 支撑证据：支持记录 id（非空）。
    pub support: Vec<String>,
    /// 支撑证据的可复算记录（`proposition@artifact` 必须与 [`Law::support`] 同集合）。
    ///
    /// 每条记录携带 falsifier / measurement / expected / verdict，[`crate::law_sound_violations`]
    /// 能脱离外部状态逐条复算；旧 `/1` 规律没有这一字段，反序列化为空。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub support_records: Vec<Counterexample>,
    /// 反例：证伪反例 id（`supported` 时为空，`domain_restricted` 时非空）。
    #[serde(default)]
    pub counterexamples: Vec<String>,
    /// 锚点迁移测量（可选；成为参照的必要条件）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transfer: Option<Transfer>,
    /// 状态（[`LAW_STATUSES`] 之一）。
    pub status: String,
    /// 规律提案标为 `proposal`，只有用户批准才升 `user_ratified`。
    pub authority: String,
}

/// `atlas.law_reference/1` 根对象：被批准、带不确定度界的规律参照。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LawReference {
    /// 格式版本。
    pub schema: String,
    /// 来源规律 id。
    pub law: String,
    /// 公式。
    pub formula: String,
    /// 适用域。
    pub domain: Domain,
    /// 锚点迁移偏差。
    pub deviation: f64,
    /// 偏差不确定度半宽（参照必须带界）。
    pub uncertainty: f64,
    /// 权威：参照只在 `user_ratified` 时成立。
    pub authority: String,
    /// 出处。
    pub provenance: Provenance,
}

/// 区间传播判定核：falsifier 谓词在偏差区间上稳健为真 ⇒ `refuted`，
/// 稳健为假 ⇒ `survived`，跨界或欠缺界 ⇒ `undetermined`。
///
/// 偏差 `d = value − expected`，区间 `[lo, hi] = [value − u − expected, value + u − expected]`。
/// 四个方向的「稳健真 / 稳健假」判据（真 ⇒ 证伪）：
/// - `abs_gt`：`min|d| > threshold` / `max|d| ≤ threshold`
/// - `abs_lt`：`max|d| < threshold` / `min|d| ≥ threshold`
/// - `gt`：`lo > threshold` / `hi ≤ threshold`
/// - `lt`：`hi < threshold` / `lo ≥ threshold`
pub fn recompute_verdict(falsifier: &Falsifier, measurement: &Measurement, expected: f64) -> &'static str {
    let value = measurement.value;
    let threshold = falsifier.threshold;
    if !value.is_finite() || !expected.is_finite() || !threshold.is_finite() || threshold < 0.0 {
        return VERDICT_UNDETERMINED;
    }
    let u = match measurement.uncertainty {
        Some(u) if u.is_finite() && u >= 0.0 => u,
        _ => return VERDICT_UNDETERMINED,
    };
    let lo = value - u - expected;
    let hi = value + u - expected;
    let max_abs = lo.abs().max(hi.abs());
    let min_abs = if lo <= 0.0 && hi >= 0.0 { 0.0 } else { lo.abs().min(hi.abs()) };
    let (robust_true, robust_false) = match falsifier.direction.as_str() {
        DIRECTION_ABS_GT => (min_abs > threshold, max_abs <= threshold),
        DIRECTION_ABS_LT => (max_abs < threshold, min_abs >= threshold),
        DIRECTION_GT => (lo > threshold, hi <= threshold),
        DIRECTION_LT => (hi < threshold, lo >= threshold),
        _ => return VERDICT_UNDETERMINED,
    };
    if robust_true {
        VERDICT_REFUTED
    } else if robust_false {
        VERDICT_SURVIVED
    } else {
        VERDICT_UNDETERMINED
    }
}

/// 命题违例核：schema / 非空 / 域 / falsifier / 状态自洽。
pub fn proposition_violations(p: &Proposition) -> Vec<String> {
    let mut out = Vec::new();
    if p.schema != SCHEMA_PROPOSITION {
        out.push(format!("schema 必须是 `{SCHEMA_PROPOSITION}`，得到 `{}`", p.schema));
    }
    if p.id.trim().is_empty() {
        out.push("id 不能为空".into());
    }
    if p.statement.trim().is_empty() {
        out.push("statement 不能为空".into());
    }
    if p.formula.trim().is_empty() {
        out.push("formula 不能为空".into());
    }
    out.extend(domain_violations("domain", &p.domain));
    out.extend(falsifier_violations("falsifier", &p.falsifier));
    if !PROPOSITION_STATUSES.contains(&p.status.as_str()) {
        out.push(format!("未知命题 status `{}`", p.status));
    }
    for (i, e) in p.evidence.iter().enumerate() {
        if e.trim().is_empty() {
            out.push(format!("evidence[{i}] 不能为空"));
        }
    }
    out
}

/// 反例违例核：除结构自洽外，判定必须等于独立复算（可复算不变量）。
pub fn counterexample_violations(c: &Counterexample) -> Vec<String> {
    let mut out = Vec::new();
    if c.schema != SCHEMA_COUNTEREXAMPLE {
        out.push(format!("schema 必须是 `{SCHEMA_COUNTEREXAMPLE}`，得到 `{}`", c.schema));
    }
    if c.proposition.trim().is_empty() {
        out.push("proposition 不能为空".into());
    }
    if c.artifact.trim().is_empty() {
        out.push("artifact 不能为空".into());
    }
    if c.artifact_digest.trim().is_empty() {
        out.push("artifact_digest 不能为空（同名不证明同一）".into());
    }
    for (axis, value) in &c.object_axes {
        if axis.trim().is_empty() {
            out.push("object_axes 含空轴名".into());
        }
        if value.trim().is_empty() {
            out.push(format!("object_axes[{axis}] 不能为空"));
        }
    }
    out.extend(falsifier_violations("falsifier", &c.falsifier));
    out.extend(measurement_violations("measurement", &c.measurement));
    if c.measurement.quantity != c.falsifier.measurement {
        out.push(format!(
            "measurement.quantity `{}` 必须等于 falsifier.measurement `{}`",
            c.measurement.quantity, c.falsifier.measurement
        ));
    }
    if !c.expected.is_finite() {
        out.push("expected 必须是有限数".into());
    }
    if !VERDICTS.contains(&c.verdict.as_str()) {
        out.push(format!("未知 verdict `{}`", c.verdict));
    } else {
        let recomputed = recompute_verdict(&c.falsifier, &c.measurement, c.expected);
        if recomputed != c.verdict {
            out.push(format!(
                "verdict `{}` 与复算 `{recomputed}` 不一致（判定必须可复算）",
                c.verdict
            ));
        }
        if c.verdict != VERDICT_UNDETERMINED && c.measurement.uncertainty.is_none() {
            out.push(format!("verdict={} 必须带不确定度界", c.verdict));
        }
    }
    out.extend(provenance_violations("provenance", &c.provenance));
    out
}

/// 规律违例核：支撑非空、状态与反例自洽、迁移测量自洽。
/// 批准（`user_ratified`）本身不要求带迁移——迁移与不确定度界是 `reference` 的放行条件。
pub fn law_violations(l: &Law) -> Vec<String> {
    let mut out = Vec::new();
    if l.schema != SCHEMA_LAW {
        out.push(format!("schema 必须是 `{SCHEMA_LAW}`，得到 `{}`", l.schema));
    }
    if l.id.trim().is_empty() {
        out.push("id 不能为空".into());
    }
    if l.formula.trim().is_empty() {
        out.push("formula 不能为空".into());
    }
    out.extend(domain_violations("domain", &l.domain));
    if l.support.is_empty() {
        out.push("support 不能为空（规律必须有幸存支撑）".into());
    }
    for (i, s) in l.support.iter().enumerate() {
        if s.trim().is_empty() {
            out.push(format!("support[{i}] 不能为空"));
        }
    }
    for (i, c) in l.counterexamples.iter().enumerate() {
        if c.trim().is_empty() {
            out.push(format!("counterexamples[{i}] 不能为空"));
        }
    }
    if !LAW_STATUSES.contains(&l.status.as_str()) {
        out.push(format!("未知规律 status `{}`", l.status));
    } else {
        match l.status.as_str() {
            STATUS_SUPPORTED if !l.counterexamples.is_empty() => {
                out.push("status=supported 但 counterexamples 非空".into());
            }
            STATUS_DOMAIN_RESTRICTED if l.counterexamples.is_empty() => {
                out.push("status=domain_restricted 但 counterexamples 为空".into());
            }
            _ => {}
        }
    }
    if !AUTHORITIES.contains(&l.authority.as_str()) {
        out.push(format!("未知 authority `{}`", l.authority));
    }
    if let Some(t) = &l.transfer {
        out.extend(transfer_fields_violations("transfer", t));
    }
    // 带可复算记录的规律，记录本身必须自洽（反查支撑）；旧 `/1` 记录为空时跳过，
    // 由 `law_sound_violations` 单独判定「能否声明 sound」。
    if !l.support_records.is_empty() {
        out.extend(law_sound_violations(l));
    }
    out
}

/// 规律支撑反查核：`support_records` 必须逐条可复算，且与 `support` 同集合。
///
/// 这是 `law.sound` 的单一实现：不信任记录里的 `verdict`，按 falsifier / measurement /
/// expected 现场复算；同名不同摘要、重复 key、记录未列入 support、support 缺记录都拒绝。
/// 旧 `/1` 规律（`support_records` 为空）会得到 `support_records 缺失`，不能声明 sound。
pub fn law_sound_violations(l: &Law) -> Vec<String> {
    let mut out = Vec::new();
    if l.support_records.is_empty() {
        if !l.support.is_empty() {
            out.push(
                "support_records 缺失：规律只有字符串 id，无法反查支撑，不能声明 sound".into(),
            );
        }
        return out;
    }
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for (index, record) in l.support_records.iter().enumerate() {
        out.extend(counterexample_violations(record));
        if record.verdict != VERDICT_SURVIVED {
            out.push(format!(
                "support_records[{index}] verdict `{}` 不是 survived；支撑记录必须是幸存反例",
                record.verdict
            ));
        }
        if record.proposition_formula.trim().is_empty() {
            out.push(format!(
                "support_records[{index}] 缺 proposition_formula；同 ID 不同公式无法排除"
            ));
        } else if record.proposition_formula != l.formula {
            out.push(format!(
                "support_records[{index}] 公式 `{}` 与 law.formula `{}` 不一致；同 ID 不同公式不得计为同一支撑",
                record.proposition_formula, l.formula
            ));
        }
        let key = format!("{}@{}", record.proposition, record.artifact);
        if !seen.insert(key.clone()) {
            out.push(format!(
                "support_records[{index}] `{key}` 重复；同一对象只能计一次支撑"
            ));
        }
        if !l.support.contains(&key) {
            out.push(format!(
                "support_records[{index}] `{key}` 未列入 support；记录与 id 集合必须一致"
            ));
        }
    }
    for key in &l.support {
        if !seen.contains(key) {
            out.push(format!(
                "support `{key}` 缺可复算记录；不能只凭字符串 id 声明支撑"
            ));
        }
    }
    out
}

/// 规律完整核：形状 + 支撑证据反查。`law.sound` 规则与规律参照放行都用它。
///
/// 与 [`law_violations`] 的区别：即使 `support_records` 为空也要求反查记录，
/// 因此旧 `/1` 规律只能被读取，不能被声明 sound 或成为参照。
pub fn law_complete_violations(l: &Law) -> Vec<String> {
    let mut out = law_violations(l);
    // 无论记录是否为空都要反查：非空记录同样可能被篡改，不能只看形状。
    out.extend(law_sound_violations(l));
    out
}

/// 规律参照违例核：必须被批准、必须带不确定度界。
pub fn law_reference_violations(r: &LawReference) -> Vec<String> {
    let mut out = Vec::new();
    if r.schema != SCHEMA_LAW_REFERENCE {
        out.push(format!("schema 必须是 `{SCHEMA_LAW_REFERENCE}`，得到 `{}`", r.schema));
    }
    if r.law.trim().is_empty() {
        out.push("law 不能为空".into());
    }
    if r.formula.trim().is_empty() {
        out.push("formula 不能为空".into());
    }
    out.extend(domain_violations("domain", &r.domain));
    if !r.deviation.is_finite() || r.deviation < 0.0 {
        out.push("deviation 必须是非负有限数".into());
    }
    if !r.uncertainty.is_finite() || r.uncertainty < 0.0 {
        out.push("uncertainty 必须是非负有限数（参照必须带界）".into());
    }
    if r.authority != AUTHORITY_USER_RATIFIED {
        out.push(format!("参照 authority 必须是 `{AUTHORITY_USER_RATIFIED}`，得到 `{}`", r.authority));
    }
    out.extend(provenance_violations("provenance", &r.provenance));
    out
}

/// 迁移测量违例核：schema 与锚点 / 偏差 / 不确定度自洽。
pub fn transfer_violations(t: &Transfer) -> Vec<String> {
    let mut out = Vec::new();
    if t.schema != SCHEMA_TRANSFER {
        out.push(format!("schema 必须是 `{SCHEMA_TRANSFER}`，得到 `{}`", t.schema));
    }
    out.extend(transfer_fields_violations("transfer", t));
    out
}

pub(crate) fn domain_violations(path: &str, d: &Domain) -> Vec<String> {
    let mut out = Vec::new();
    if d.family.trim().is_empty() {
        out.push(format!("{path}.family 不能为空"));
    }
    for (axis, values) in &d.axes {
        if axis.trim().is_empty() {
            out.push(format!("{path}.axes 含空轴名"));
        }
        if values.is_empty() {
            out.push(format!("{path}.axes[{axis}] 取值集合不能为空"));
        }
        for (i, v) in values.iter().enumerate() {
            if v.trim().is_empty() {
                out.push(format!("{path}.axes[{axis}][{i}] 不能为空"));
            }
        }
    }
    out
}

pub(crate) fn falsifier_violations(path: &str, f: &Falsifier) -> Vec<String> {
    let mut out = Vec::new();
    if f.measurement.trim().is_empty() {
        out.push(format!("{path}.measurement 不能为空"));
    }
    if !f.threshold.is_finite() || f.threshold < 0.0 {
        out.push(format!("{path}.threshold 必须是非负有限数"));
    }
    if !DIRECTIONS.contains(&f.direction.as_str()) {
        out.push(format!("{path}.direction 未知 `{}`（只允许 abs_gt / abs_lt / gt / lt）", f.direction));
    }
    out
}

pub(crate) fn measurement_violations(path: &str, m: &Measurement) -> Vec<String> {
    let mut out = Vec::new();
    if m.quantity.trim().is_empty() {
        out.push(format!("{path}.quantity 不能为空"));
    }
    if !m.value.is_finite() {
        out.push(format!("{path}.value 必须是有限数"));
    }
    if let Some(u) = m.uncertainty {
        if !u.is_finite() || u < 0.0 {
            out.push(format!("{path}.uncertainty 必须是非负有限数"));
        }
    }
    out
}

pub(crate) fn transfer_fields_violations(path: &str, t: &Transfer) -> Vec<String> {
    let mut out = Vec::new();
    if t.anchor.trim().is_empty() {
        out.push(format!("{path}.anchor 不能为空"));
    }
    if !t.deviation.is_finite() || t.deviation < 0.0 {
        out.push(format!("{path}.deviation 必须是非负有限数"));
    }
    if let Some(u) = t.uncertainty {
        if !u.is_finite() || u < 0.0 {
            out.push(format!("{path}.uncertainty 必须是非负有限数"));
        }
    }
    out
}

pub(crate) fn provenance_violations(path: &str, p: &Provenance) -> Vec<String> {
    let mut out = Vec::new();
    if p.session.trim().is_empty() {
        out.push(format!("{path}.session 不能为空"));
    }
    if p.operation.trim().is_empty() {
        out.push(format!("{path}.operation 不能为空"));
    }
    out
}
pub(crate) fn is_sha256_digest(text: &str) -> bool {
    text.len() == 71
        && text.starts_with("sha256:")
        && text[7..].chars().all(|ch| ch.is_ascii_hexdigit())
}

/// 规范序列化：结构体字段顺序固定，`BTreeMap` 键有序，递归稳定。
pub(crate) fn canonical<T: serde::Serialize>(value: &T) -> String {
    serde_json::to_string(value).unwrap_or_default()
}

/// 文本摘要。
pub(crate) fn sha256_text(text: &str) -> String {
    use sha2::{Digest, Sha256};
    format!("sha256:{}", hex::encode(Sha256::digest(text.as_bytes())))
}
