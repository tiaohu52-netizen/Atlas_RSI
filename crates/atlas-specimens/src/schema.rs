//! 虚构模型（标本）侧六份产物的 JSON Schema 生成（`schema` feature 打开时编译）。
//!
//! 这六份产物全部由 Python 侧产出（`atlas_runtime/specimens/registry.py` 与
//! `atlas_runtime/specimens/instrument_check.py`），但**契约只在这里声明一次**：
//! Rust 类型 → `atlas schema --all --out schemas` → Python 生成表。Python 侧只查
//! `schema_id(kind)`，不写 `atlas.x/N` 字面量（PY-7）。
//!
//! 写法纪律（照既有已登记 kind 的风格）：
//!
//! * 键集合已知的对象一律 `deny_unknown_fields` ⇒ JSON Schema 里
//!   `additionalProperties: false`；比真实产物更松的写法一律不许。
//! * 键集合开放的（读数按问题号、分类按轴号）用 `BTreeMap`。
//! * 「键恒在、值可为 null」的字段用 [`Nullable`]：它是 required 且 nullable；
//!   裸 `Option` 在 serde 里有隐式默认值，schema 会允许键**缺失**，那比真实
//!   产物更松。
//! * 词表封闭的表（role F1–F3 / precision P0–P4 / stratum V1–V3）写成固定结构，
//!   `deny_unknown_fields` 挡住表外的代码。
//!
//! 字段与类型全部来自真实产物样本（样本清单与 sha256 见本批报告），不是从数据表推的。

use std::collections::BTreeMap;

use schemars::{schema_for, JsonSchema};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// 虚构模型注册表载荷的 schema 标识（`atlas.fictional_model_registry/1`）。
pub const SCHEMA_FICTIONAL_MODEL_REGISTRY: &str = "atlas.fictional_model_registry/1";
/// 虚构模型注册表自检报告的 schema 标识（`atlas.fictional_model_registry_check/1`）。
pub const SCHEMA_FICTIONAL_MODEL_REGISTRY_CHECK: &str = "atlas.fictional_model_registry_check/1";
/// 虚构模型注册表目录的 schema 标识（`atlas.fictional_model_catalogue/1`）。
pub const SCHEMA_FICTIONAL_MODEL_CATALOGUE: &str = "atlas.fictional_model_catalogue/1";
/// F3 校准标准器的 schema 标识（`atlas.fictional_model_calibration_standard/1`）。
pub const SCHEMA_FICTIONAL_MODEL_CALIBRATION_STANDARD: &str =
    "atlas.fictional_model_calibration_standard/1";
/// 常设仪器闸报告的 schema 标识（`atlas.fictional_model_gate/1`）。
pub const SCHEMA_FICTIONAL_MODEL_GATE: &str = "atlas.fictional_model_gate/1";
/// 仪器证书的 schema 标识（`atlas.instrument_certificate/1`）。
///
/// 这一份声明住在 `atlas-recursion`（拥有仪器证书类型的地方）：
/// 同一个 schema id 只允许在一个 crate 里声明，否则就是两套协议
/// （纪律规则 `schema_ids_have_one_definition_crate`）。这里只复用，不重写。
pub use atlas_recursion::rsi::specimen_round::instrument::SCHEMA_INSTRUMENT_CERTIFICATE;

/// 「键恒在、值可为 null」的字段类型。
///
/// 为什么不用裸 `Option<T>`：`Option` 在 serde 里有隐式默认值，schemars 因此
/// 不把它列进 `required`，JSON Schema 就会允许键**缺失**——那比真实产物更松。
/// 这里用 `#[serde(untagged)]` 枚举表达「null 或 T」：枚举既不是 `Option`、也没有
/// serde 默认值，所以字段是 **required**，而值仍然是 `null` 或 `T`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum Nullable<T> {
    /// 没有值（键仍在）。
    Null,
    /// 有值。
    Value(T),
}

/// 角色说明表：role 是封闭词表 F1/F2/F3，三项恒在。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RoleDescriptions {
    /// F1：等价代表元。
    #[serde(rename = "F1")]
    pub f1: String,
    /// F2：透明标本。
    #[serde(rename = "F2")]
    pub f2: String,
    /// F3：校准标准器。
    #[serde(rename = "F3")]
    pub f3: String,
}

/// 精度说明表：precision 是封闭词表 P0..P4，五项恒在。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PrecisionDescriptions {
    /// P0：最低精度。
    #[serde(rename = "P0")]
    pub p0: String,
    /// P1：精度一。
    #[serde(rename = "P1")]
    pub p1: String,
    /// P2：精度二。
    #[serde(rename = "P2")]
    pub p2: String,
    /// P3：精度三。
    #[serde(rename = "P3")]
    pub p3: String,
    /// P4：最高精度。
    #[serde(rename = "P4")]
    pub p4: String,
}

/// 虚拟层说明表：dummy stratum 是封闭词表 V1/V2/V3，三项恒在。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StratumDescriptions {
    /// V1：结构缺失。
    #[serde(rename = "V1")]
    pub v1: String,
    /// V2：权重级零。
    #[serde(rename = "V2")]
    pub v2: String,
    /// V3：分辨率有界（不是虚拟变量）。
    #[serde(rename = "V3")]
    pub v3: String,
}

/// 自检报告里的角色计数：只统计**出现过**的角色，故每项可缺省。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RoleCounts {
    /// F1（等价代表元）的条目数。
    #[serde(rename = "F1")]
    pub f1: Option<u64>,
    /// F2（透明标本）的条目数。
    #[serde(rename = "F2")]
    pub f2: Option<u64>,
    /// F3（校准标准器）的条目数。
    #[serde(rename = "F3")]
    pub f3: Option<u64>,
}

/// 自检报告里的精度计数：只统计**出现过**的精度，故每项可缺省。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PrecisionCounts {
    /// P0 的条目数。
    #[serde(rename = "P0")]
    pub p0: Option<u64>,
    /// P1 的条目数。
    #[serde(rename = "P1")]
    pub p1: Option<u64>,
    /// P2 的条目数。
    #[serde(rename = "P2")]
    pub p2: Option<u64>,
    /// P3 的条目数。
    #[serde(rename = "P3")]
    pub p3: Option<u64>,
    /// P4 的条目数。
    #[serde(rename = "P4")]
    pub p4: Option<u64>,
}

/// 条目在实现里的位置。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EntryPointer {
    /// 承载该对象的模块（点分全名）。
    pub module: String,
    /// 模块内的符号名。
    pub symbol: String,
}

/// 条目的自检声明。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SelfCheck {
    /// 自检方法。
    pub method: String,
    /// 跑自检的测试。
    pub test: String,
}

/// 真值来源（F3 校准标准器必须有；F1/F2 为 null，键恒在）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TruthSource {
    /// 真值怎么随标本分发。
    pub distribution: String,
    /// 真值什么时候被锁死。
    pub locked_at: String,
}

/// 一条安慰剂维度声明。
///
/// 维度 vocabulary 与生产端一致（`name` / `kind` / 可选 `tolerance`）：
/// V1/V2 不得声明容差，V3 必须声明有限正容差。当前数据表里的维度都还没有
/// `tolerance` 键，但它是这个契约的一部分，缺了它 V3 轴无处安放。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PlaceboAxis {
    /// 人读名称。
    pub name: String,
    /// V1 结构零 / V2 零权重通路 / V3 分辨率有界。
    pub kind: String,
    /// V3 允许的绝对效应容差；V1/V2 不使用。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance: Option<f64>,
}

/// 一条虚构模型登记条目。
///
/// 载荷与目录两份产物的条目**同形**：13 个键恒在，键集合完全已知。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FictionalModelEntry {
    /// 条目 id。
    pub id: String,
    /// 人读标题。
    pub title: String,
    /// 一句话说明。
    pub summary: String,
    /// 角色 F1/F2/F3。
    pub role: String,
    /// 精度 P0..P4。
    pub precision: String,
    /// 覆盖的虚拟层 V1/V2/V3。
    pub dummy_strata: Vec<String>,
    /// 声明的安慰剂维度。
    pub placebo_axes: Vec<PlaceboAxis>,
    /// 真值来源；F1/F2 为 null，键恒在。
    pub truth_source: Nullable<TruthSource>,
    /// 可作证据的范围。
    pub admissible_evidence: Vec<String>,
    /// 禁止用途。
    pub forbidden_uses: Vec<String>,
    /// 条目在实现里的位置。
    pub entry: EntryPointer,
    /// 自检方法与测试。
    pub self_check: SelfCheck,
    /// 本条目声明的模块。
    pub modules: Vec<String>,
}

/// 注册表载荷里的覆盖普查计数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RegistryCoverageCounts {
    /// 登记条目数。
    pub entries: u64,
    /// 磁盘上的实现模块数。
    pub implementation_modules: u64,
    /// 至少被一个条目声明的模块数。
    pub claimed_modules: u64,
    /// 没有条目声明的实现模块数（孤儿）。
    pub orphan_modules: u64,
    /// 声明了却不存在的模块数。
    pub unknown_claimed_modules: u64,
}

/// 虚构模型注册表载荷（`atlas.fictional_model_registry/1`）。
///
/// 整个注册表加一份覆盖普查：一份对象，一份事实。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FictionalModelRegistry {
    /// 契约 id。
    pub schema: String,
    /// 数据表版本。
    pub version: String,
    /// 口径文档路径。
    pub contract: String,
    /// 角色说明表。
    pub roles: RoleDescriptions,
    /// 精度说明表。
    pub precisions: PrecisionDescriptions,
    /// 虚拟层说明表。
    pub dummy_strata: StratumDescriptions,
    /// 覆盖规则（孤儿模块即失败）。
    pub coverage_rule: String,
    /// 覆盖普查计数。
    pub counts: RegistryCoverageCounts,
    /// 全部登记条目。
    pub entries: Vec<FictionalModelEntry>,
}

/// 自检报告里的普查计数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RegistryCheckCounts {
    /// 登记条目数。
    pub entries: u64,
    /// 磁盘上的实现模块数。
    pub implementation_modules: u64,
    /// 至少被一个条目声明的模块数。
    pub claimed_modules: u64,
    /// 没有条目声明的实现模块数（孤儿）。
    pub orphan_modules: u64,
    /// 各角色的条目数。
    pub roles: RoleCounts,
    /// 各精度的条目数。
    pub precisions: PrecisionCounts,
}

/// 虚构模型注册表自检报告（`atlas.fictional_model_registry_check/1`）。
///
/// 自检的答案与它的证据：status 是结论，violations 是理由，counts 是数字。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FictionalModelRegistryCheck {
    /// 契约 id。
    pub schema: String,
    /// `ok` 表示普查没找到问题，`failed` 表示有问题。
    pub status: String,
    /// 注册表能错的方式；空 = 一致。
    pub violations: Vec<String>,
    /// 普查数字。
    pub counts: RegistryCheckCounts,
}

/// 目录的筛选条件：未筛选时每项为 null，四个键恒在。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CatalogueFilters {
    /// 角色筛选。
    pub role: Nullable<String>,
    /// 精度筛选。
    pub precision: Nullable<String>,
    /// 虚拟层筛选。
    pub stratum: Nullable<String>,
    /// 模块筛选。
    pub module: Nullable<String>,
}

/// 虚构模型注册表目录（`atlas.fictional_model_catalogue/1`）。
///
/// 目录是注册表的一个视图：同一批条目，加上这次筛选用了什么条件。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FictionalModelCatalogue {
    /// 契约 id。
    pub schema: String,
    /// 口径文档路径。
    pub contract: String,
    /// 命中条目数。
    pub count: u64,
    /// 本次筛选条件。
    pub filters: CatalogueFilters,
    /// 命中的条目。
    pub entries: Vec<FictionalModelEntry>,
}

/// 连续 DAG 底物上的一条轴。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DagAxis {
    /// 系数；null 表示该轴结构上不进入图（V1）。
    pub coefficient: Nullable<String>,
    /// 轴名。
    pub name: String,
    /// 该轴回答的问题；null 表示没有对应问题（V1）。
    pub question: Nullable<String>,
    /// `active` 或 `placebo`。
    pub role: String,
    /// 安慰剂轴的类别（`structural_zero` / `weight_zero`）；主动轴没有这一项。
    pub kind: Option<String>,
}

/// 连续 DAG 底物的构造规格。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ContinuousDagConstruction {
    /// 底物的轴。
    pub axes: Vec<DagAxis>,
    /// 常数项。
    pub constant: String,
    /// 底物名。
    pub substrate: String,
    /// 判定权重级零用的探针权重。
    pub weight_probe: String,
}

/// 多线性底物的读出。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MultilinearReadout {
    /// 读出的叶子。
    pub leaves: Vec<Value>,
}

/// 多线性底物的参照。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MultilinearReference {
    /// 参照里被激活的轴。
    pub active: Vec<Value>,
}

/// 多线性底物上的一项。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MultilinearTerm {
    /// 这一项涉及的轴。
    pub axes: Vec<String>,
    /// 这一项的系数。
    pub coefficient: Vec<String>,
}

/// 多线性底物的构造规格。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MultilinearConstruction {
    /// 底物的轴。
    pub axes: Vec<String>,
    /// 底物格式标识。
    pub format: String,
    /// 读出。
    pub readout: MultilinearReadout,
    /// 参照。
    pub reference: MultilinearReference,
    /// 底物的项。
    pub terms: Vec<MultilinearTerm>,
}

/// 校准标准器的构造规格：两个底物。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StandardConstruction {
    /// 连续 DAG 底物。
    pub continuous_dag: ContinuousDagConstruction,
    /// 多线性底物。
    pub multilinear: MultilinearConstruction,
}

/// 锁死真值里的一条读数要求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TruthReading {
    /// 这个期望值凭什么成立。
    pub basis: String,
    /// 期望值。
    pub expected: String,
    /// 比对模式（`exact_rational` / `fact`）。
    pub mode: String,
}

/// 锁死真值里的一行。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TruthRow {
    /// 这个值怎么推出来的。
    pub derivation: String,
    /// 期望值。
    pub expected_value: String,
    /// 期望值的位置。
    pub location: String,
    /// 被测的量。
    pub quantity: String,
    /// 容差来源（精确真值声明的是精确，不是区间）。
    pub tolerance_source: String,
}

/// 锁死的真值。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StandardTruth {
    /// 各轴的类别要求（按轴号）。
    pub classifications: BTreeMap<String, String>,
    /// 安慰剂问题清单。
    pub placebo_questions: Vec<String>,
    /// 各问题的读数要求（按问题号）。
    pub readings: BTreeMap<String, TruthReading>,
    /// 真值行。
    pub rows: Vec<TruthRow>,
}

/// F3 校准标准器（`atlas.fictional_model_calibration_standard/1`）。
///
/// 真值在构造时锁死并随标本分发：闸门只比对，从不重算。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FictionalModelCalibrationStandard {
    /// 契约 id。
    pub schema: String,
    /// 标准器 id。
    pub standard_id: String,
    /// 口径文档路径。
    pub contract: String,
    /// 构造规格（照它能重建标本）。
    pub construction: StandardConstruction,
    /// 锁死的真值。
    pub truth: StandardTruth,
    /// 真值摘要（`sha256:` 前缀）。
    pub truth_digest: String,
    /// 这份产物的语义说明。
    pub semantics: String,
}

/// 一个仪器的读数报告。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InstrumentReport {
    /// 仪器回答了哪些问题。
    pub answers: Vec<String>,
    /// 仪器对各轴的分类（按轴号；不分类的仪器为空）。
    pub classifications: BTreeMap<String, String>,
    /// 仪器 id。
    pub instrument_id: String,
    /// 仪器的读数（按问题号）。
    pub readings: BTreeMap<String, String>,
    /// 这个仪器的违规。
    pub violations: Vec<String>,
}

/// 一条安慰剂读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PlaceboRow {
    /// 读数是否**恰好**为零。
    pub exactly_zero: bool,
    /// 期望值。
    pub expected: String,
    /// 仪器 id。
    pub instrument_id: String,
    /// 观测值。
    pub observed: String,
    /// 问题号。
    pub question: String,
}

/// 常设仪器闸报告（`atlas.fictional_model_gate/1`）。
///
/// 闸门失败即关闭：它报告每个仪器读了什么、锁死的真值说了什么、为什么这次读数有罪。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FictionalModelGate {
    /// 契约 id。
    pub schema: String,
    /// `pass` 或 `fail`。
    pub status: String,
    /// 被检标准器 id。
    pub standard_id: String,
    /// 被锁真值的摘要。
    pub truth_digest: String,
    /// 真值何时锁死。
    pub truth_locked_at: String,
    /// 各仪器的读数报告。
    pub instruments: Vec<InstrumentReport>,
    /// 各条安慰剂读数。
    pub placebo: Vec<PlaceboRow>,
    /// 闸门的违规。
    pub violations: Vec<String>,
    /// 这份产物的语义说明。
    pub semantics: String,
}

/// 仪器证书（`atlas.instrument_certificate/1`）。
///
/// 证书是闸门跑完的收据：它点名标准器、被锁真值的摘要、仪器与安慰剂读数。
/// 失败的闸门只能给出失败的证书，消费方据此拒收。
///
/// 与 `atlas_recursion::rsi::specimen_round::instrument::InstrumentCertificate` 的
/// 区别：那是**嵌在 round 报告里**的收据（没有 `schema` 信封），这里是**落盘
/// 产物**（带 `schema` 信封）。字段其余部分相同，schema id 也必须相同
/// （由 `atlas-registry` 的测试守住）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InstrumentCertificateArtifact {
    /// 契约 id。
    pub schema: String,
    /// 被检标准器 id。
    pub standard_id: String,
    /// 被锁真值的摘要。
    pub truth_digest: String,
    /// 仪器 id。
    pub instrument_id: String,
    /// 安慰剂读数（按仪器/问题），每条必须恰好为零。
    pub placebo_readings: BTreeMap<String, String>,
    /// 闸门的结论；只有 `pass` 可用。
    pub verdict: String,
}

/// 可导出的虚构模型标本契约 kind。
pub const SCHEMA_KINDS: [&str; 6] = [
    "fictional_model_registry",
    "fictional_model_registry_check",
    "fictional_model_catalogue",
    "fictional_model_calibration_standard",
    "fictional_model_gate",
    "instrument_certificate",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 6] = [
    (
        "fictional_model_registry",
        SCHEMA_FICTIONAL_MODEL_REGISTRY,
    ),
    (
        "fictional_model_registry_check",
        SCHEMA_FICTIONAL_MODEL_REGISTRY_CHECK,
    ),
    (
        "fictional_model_catalogue",
        SCHEMA_FICTIONAL_MODEL_CATALOGUE,
    ),
    (
        "fictional_model_calibration_standard",
        SCHEMA_FICTIONAL_MODEL_CALIBRATION_STANDARD,
    ),
    ("fictional_model_gate", SCHEMA_FICTIONAL_MODEL_GATE),
    ("instrument_certificate", SCHEMA_INSTRUMENT_CERTIFICATE),
];

/// 由 schema id 反查 kind。
pub fn kind_of_schema(schema: &str) -> Option<&'static str> {
    SCHEMA_IDS
        .iter()
        .find(|(_, id)| *id == schema)
        .map(|(kind, _)| *kind)
}

/// 生成 schema；未知 kind 返回 `None`。
pub fn schema_of(kind: &str) -> Option<Value> {
    let schema = match kind {
        "fictional_model_registry" => schema_for!(FictionalModelRegistry),
        "fictional_model_registry_check" => schema_for!(FictionalModelRegistryCheck),
        "fictional_model_catalogue" => schema_for!(FictionalModelCatalogue),
        "fictional_model_calibration_standard" => {
            schema_for!(FictionalModelCalibrationStandard)
        }
        "fictional_model_gate" => schema_for!(FictionalModelGate),
        "instrument_certificate" => schema_for!(InstrumentCertificateArtifact),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("specimens schema is JSON serializable"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_kind_generates_a_schema() {
        for kind in SCHEMA_KINDS {
            assert!(schema_of(kind).is_some(), "kind {kind} 生成不出 schema");
        }
        assert!(schema_of("not_a_kind").is_none());
    }

    #[test]
    fn schema_id_round_trips_to_kind() {
        for (kind, id) in SCHEMA_IDS {
            assert_eq!(kind_of_schema(id), Some(kind));
        }
    }

    /// 纪律的机器检查：这六份产物的键集合完全已知，schema 必须
    /// `additionalProperties: false`，且必填字段非空。
    ///
    /// 比真实产物更松的 schema（顶层允许任意附加属性）会在这里被挡住。
    #[test]
    fn every_schema_is_closed_and_has_required_fields() {
        for kind in SCHEMA_KINDS {
            let schema = schema_of(kind).expect("schema");
            assert_eq!(
                schema.get("additionalProperties"),
                Some(&Value::Bool(false)),
                "kind {kind} 的 schema 允许任意附加属性：比真实产物更松"
            );
            let required = schema
                .get("required")
                .and_then(|value| value.as_array())
                .expect("schema 缺 required 列表：缺失必须具名报错，不折成 0")
                .len();
            assert!(required > 0, "kind {kind} 的 schema 没有必填字段");
        }
    }

    /// 「键恒在、值可为 null」的字段必须 required（裸 Option 会漏掉这点）。
    #[test]
    fn nullable_but_present_fields_are_required() {
        let root = schema_of("fictional_model_registry").expect("schema");
        let entry = root
            .get("definitions")
            .and_then(|defs| defs.get("FictionalModelEntry"))
            .expect("FictionalModelEntry 定义");
        let property = entry
            .get("properties")
            .and_then(|props| props.get("truth_source"))
            .expect("truth_source 属性");
        assert!(
            allows_null(property, &root),
            "truth_source 必须允许 null：{:?}",
            property
        );
        let required = entry
            .get("required")
            .and_then(|value| value.as_array())
            .cloned()
            .unwrap_or_default();
        assert!(
            required.iter().any(|item| item == "truth_source"),
            "truth_source 键恒在，必须出现在 required 里：{:?}",
            required
        );
    }

    /// 沿 allOf / $ref 展开一个 schema 允许的形状集合。
    fn resolve<'a>(schema: &'a Value, root: &'a Value) -> Vec<&'a Value> {
        let mut out = Vec::new();
        if let Some(items) = schema.get("allOf").and_then(|value| value.as_array()) {
            for item in items {
                out.extend(resolve(item, root));
            }
            return out;
        }
        if let Some(reference) = schema.get("$ref").and_then(|value| value.as_str()) {
            if let Some(name) = reference.rsplit('/').next() {
                if let Some(target) = root.get("definitions").and_then(|defs| defs.get(name)) {
                    return resolve(target, root);
                }
            }
        }
        out.push(schema);
        out
    }

    /// 一个 schema 是否允许 null（直接写在 type 里，或经 anyOf 之一）。
    fn allows_null(schema: &Value, root: &Value) -> bool {
        resolve(schema, root).iter().any(|item| {
            item.get("type").and_then(|value| value.as_str()) == Some("null")
                || item
                    .get("type")
                    .and_then(|value| value.as_array())
                    .is_some_and(|types| types.iter().any(|kind| kind == "null"))
                || item
                    .get("anyOf")
                    .and_then(|value| value.as_array())
                    .is_some_and(|items| items.iter().any(|sub| allows_null(sub, root)))
        })
    }
}
