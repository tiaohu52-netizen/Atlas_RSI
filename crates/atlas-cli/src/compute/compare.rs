//! `atlas compute compare` —— 将两个已算出的读数比较成一条可审计证据。
//!
//! 比较不是减法：这条入口取两份已登记产物里的标量读数、调用方给出的关系与容差，
//! 产出 `atlas.comparison/1`。身份不允许比就写 `incomparable` 并且**不带差值**；
//! 关系不认识就写 `undetermined`，不猜语义。
//!
//! 读数来源按产物的 schema 分派，比较规则本身不分派：
//! `atlas.computation_result/*` 的输出，以及 `atlas.response_contrast/1` 用
//! `--readout-quantity` 发布的派生读数（`readouts[]`）。两种都是「已登记的标量 +
//! 完整身份」，都不允许调用方手填值。
//!
//! 观测口径分**见证级**与**声明级**（[`ContextOrigin`]）：bundle 产物的口径是
//! worker 取量当时的记录（见证）；计算结果的口径只有在 lineage 指回真实 bundle
//! 观测时才算见证，手填的 `meta.measurement_context` 只是声明——两侧写得一样也
//! 只能停在 `undetermined`，不能凭声明相减。

pub(super) mod bundle;

use std::collections::BTreeMap;
use std::time::{SystemTime, UNIX_EPOCH};

use atlas_compute::{
    identity_of, Comparison, ComparisonOperand, ComparisonOutcome, ComparisonProvenance,
    ContextOrigin, Reference, RelationRef, TransportCandidateStatus, TransportValidationStatus,
    Uncertainty, SCHEMA_COMPARISON,
};
use atlas_space::response::{ResponseContrastReport, SCHEMA_RESPONSE_CONTRAST};
use hex::encode as hex_encode;
use serde_json::Value;
use sha2::{Digest as Sha2Digest, Sha256};

use crate::jsonio::emit;
use crate::{Args, Fault};

const USAGE: &str = "用法：
  atlas compute compare <左结果.json> --left-output <id> \\
      <右结果.json> --right-output <id> \\
      --relation equal_within_tolerance --tolerance X --domain <文本> \\
      [--proof <证据定位符>] [--outcome <结论名>] \\
      [--reference '<atlas 参照 json>'] [--uncertainty '<atlas 不确定度 json>'] \\
      [--proof-input '{\"argv\":[…],\"dataset\":\"…\"}'] \\
      [--transport-candidate <名>] [--transport-validation <名>] \\
      [--left-witness '{\"model\":\"sha256:…\"}'] [--right-witness '{…}'] \\
      [--left-select '{\"position\":0,\"feature\":3}'] [--right-select '{…}'] \\
      [--vary-context '[\"eval_pos\"]'] [--unexplained '[\"缺的是哪个事实\", …]'] [--out <comparison.json>]
        两侧可以是 atlas.bundle/2（output 为 module 轴标签）、atlas.computation_result/2 的 ok 标量输出，或 atlas.response_contrast/1
        用 --readout-quantity 发布的读数 id；bundle 若声明了 axis_of_dim（每一维是哪条轴），
        用 --left-select / --right-select 按 {轴名: 标签} 把每条轴钉住，取出那一个元素——
        钉住的轴进观测口径（axis_selection），钉到不同元素的两侧不可比；
        跨产物比较时，两侧同名的包内引用
        （model / corpus / condition / variable / task / frame）必须由
        --left-witness / --right-witness 逐个解析成同一个全局身份；
        身份不一致 → incomparable（不带差值），关系不可复算 → undetermined；
        观测口径只在两侧都是上游见证（worker bundle、或由 bundle 输入派生且
        lineage 指回 bundle 来源的计算结果）时才能支撑可比结论，手填的
        measurement_context 是声明级：两侧写得一样也只到 undetermined；
        对照读数（readouts[]）的口径来自批次声明：context_origin 是 declared
        或 unknown，缺失的键补 null，因此经这条路径的读数比较一律停在
        undetermined；已知字段不同则 incomparable 并点名该字段；
        --outcome 只接受 Atlas 认识的结论名；统计结论必须同时给 --reference、
        --uncertainty 与 --proof，否则自检拒绝；
        --unexplained 追加调用方自己声明的缺口（例如拒绝升级候选映射的理由），
        它排在 verdict 写出的缺口之后，不替换它们";

/// `atlas compute compare` 的入口。
pub(crate) fn run(argv: &[String]) -> Result<(), Fault> {
    if crate::args::print_help(USAGE, argv) {
        return Ok(());
    }
    // 用法文本在 `atlas compute` 的 USAGE 里（一个命令组一份），
    // `atlas compute compare --help` 由这里直接打印本子命令的用法。
    let args = Args::parse(argv, &[])?;
    let left_path = args.at(0, "左侧结果")?;
    let right_path = args.at(1, "右侧结果")?;
    let left_output = required(&args, "left-output")?;
    let right_output = required(&args, "right-output")?;
    let relation_name = required(&args, "relation")?;
    let domain = required(&args, "domain")?;
    // 容差是可复算关系需要的输入，不是所有关系的必填字段；缺失时由 verdict
    // 如实判 undetermined，而不是在 CLI 层拒绝一个外部统计关系。
    let tolerance: Option<f64> = match args.flag("tolerance") {
        Some(raw) => Some(
            raw.parse::<f64>()
                .map_err(|_| Fault::Usage(format!("--tolerance 要一个数字，收到 {raw:?}")))?,
        ),
        None => None,
    };
    let proof = args.flag("proof");
    let varying: Vec<String> = json_flag(&args, "vary-context", Vec::new)?;
    if varying.iter().any(|item| item.trim().is_empty()) {
        return Err(Fault::Usage("--vary-context 不允许空名称".into()));
    }
    let mut relation_meta = serde_json::Map::new();
    if !varying.is_empty() { relation_meta.insert("vary_context".into(), serde_json::json!(varying)); }
    if let Some(proof_input) = json_flag::<Option<Value>>(&args, "proof-input", || None)? {
        relation_meta.insert("proof_input".into(), proof_input);
    }
    let relation = RelationRef {
        relation: relation_name.to_string(),
        domain: domain.to_string(),
        tolerance,
        proof: proof.map(str::to_string),
        meta: relation_meta,
    };

    // 跨产物比较时，包内 id（model=M 之类）不是全局身份：见证必须由调用方逐个给出。
    let left = operand_at(left_path, left_output, witnesses(&args, "left-witness")?,
                          json_flag(&args, "left-select", || None::<Value>)?)?;
    let right = operand_at(right_path, right_output, witnesses(&args, "right-witness")?,
                           json_flag(&args, "right-select", || None::<Value>)?)?;
    let provenance = ComparisonProvenance {
        produced_by: "atlas compute compare".to_string(),
        argv: argv.to_vec(),
        generated_at_unix: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|elapsed| elapsed.as_secs())
            .ok(),
        meta: serde_json::Map::new(),
    };
    // 调用方声明的缺口追加在 verdict 的缺口之后；空字符串由契约自检拒绝。
    let declared_gaps: Vec<String> = json_flag(&args, "unexplained", Vec::new)?;
    let declared_outcome = match args.flag("outcome") {
        Some(raw) => {
            let outcome = ComparisonOutcome::from_name(raw);
            if !outcome.is_known() {
                return Err(Fault::Usage(format!(
                    "--outcome `{raw}` 不是 Atlas 认识的结论名；Atlas 只接受自己声明过的关系结论"
                )));
            }
            Some(outcome)
        }
        None => None,
    };
    let reference: Option<Reference> = json_flag(&args, "reference", || None)?;
    let uncertainty: Option<Uncertainty> = json_flag(&args, "uncertainty", || None)?;
    let mut comparison = Comparison::new(
        comparison_id(
            &left,
            &right,
            &relation,
            args.flag("transport-candidate").unwrap_or("-"),
            args.flag("transport-validation").unwrap_or("-"),
            &declared_gaps,
        ),
        format!("atlas.compare.{}", relation.relation),
        left,
        right,
        relation,
        args.flag("transport-candidate")
            .map(TransportCandidateStatus::from_name)
            .unwrap_or(TransportCandidateStatus::NotRequired),
        args.flag("transport-validation")
            .map(TransportValidationStatus::from_name)
            .unwrap_or(TransportValidationStatus::NotApplicable),
        provenance,
    );
    comparison = comparison.with_evidence(reference, uncertainty);
    if let Some(outcome) = declared_outcome {
        comparison = comparison.with_outcome(outcome);
    }
    comparison.unexplained.extend(declared_gaps);
    let violations = comparison.violations();
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "比较产物未通过自检：{}",
            violations.join("；")
        )));
    }
    emit(&args, &comparison)
}

fn required<'a>(args: &'a Args, name: &str) -> Result<&'a str, Fault> {
    args.flag(name).ok_or_else(|| {
        Fault::Usage(format!(
            "缺 --{name}：比较的两端、关系与领域都必须由调用方显式给出"
        ))
    })
}

/// 从一个 flag 里读一段 JSON；没给就用调用方提供的默认值。
///
/// 结构是否合法（键存在吗、字符串为空吗）由契约自检判定，这里只管语法：
/// 两处都判会漂移成两套规则。
fn json_flag<T>(args: &Args, name: &str, fallback: impl FnOnce() -> T) -> Result<T, Fault>
where
    T: serde::de::DeserializeOwned,
{
    let Some(text) = args.flag(name) else {
        return Ok(fallback());
    };
    serde_json::from_str(text).map_err(|err| Fault::Usage(format!("--{name} 不是合法 JSON：{err}")))
}

/// 解析 `--left-witness` / `--right-witness`：`{"model": "sha256:…"}`。
/// 没给就是没有见证——Atlas 不替调用方猜全局身份。
fn witnesses(args: &Args, name: &str) -> Result<BTreeMap<String, String>, Fault> {
    json_flag(args, name, BTreeMap::new)
}

/// 取出一条已登记的读数，落成比较的一侧。
fn operand_at(
    path: &str,
    output: &str,
    witnesses: BTreeMap<String, String>,
    select: Option<Value>,
) -> Result<ComparisonOperand, Fault> {
    let value: serde_json::Value = crate::jsonio::read_json(path)?;
    let candidate = value.get("bundle").unwrap_or(&value);
    if candidate.get("schema").and_then(Value::as_str) == Some("atlas.bundle/2") {
        return bundle::operand(path, output, select.as_ref(), witnesses, candidate);
    }
    if select.is_some() {
        return Err(Fault::Usage(format!(
            "{path} 不是 atlas.bundle/2；--left-select / --right-select 只用于按轴钉位取读数"
        )));
    }
    if value.get("schema").and_then(Value::as_str) == Some(SCHEMA_RESPONSE_CONTRAST) {
        return readout_operand(path, output, witnesses, &value);
    }
    result_operand(path, output, witnesses, &value)
}

/// 对照报告发布的派生读数：身份由报告自己声明，不接受手填。
fn readout_operand(
    path: &str,
    output: &str,
    witnesses: BTreeMap<String, String>,
    value: &Value,
) -> Result<ComparisonOperand, Fault> {
    let report = ResponseContrastReport::from_json_value(value)
        .map_err(|err| Fault::Runtime(format!("{path} 不是可用的对照报告：{err}")))?;
    let invalid = report.violations();
    if !invalid.is_empty() {
        return Err(Fault::Runtime(format!(
            "{path} 未通过对照契约自检：{}",
            invalid.join("；")
        )));
    }
    let found = report.readouts.iter().find(|item| item.id == output).ok_or_else(|| {
        Fault::Usage(format!(
            "{path} 里没有读数 `{output}`；已发布的读数：{}",
            if report.readouts.is_empty() {
                "（无；对照时需要 --readout-quantity）".to_string()
            } else {
                report
                    .readouts
                    .iter()
                    .map(|item| item.id.as_str())
                    .collect::<Vec<_>>()
                    .join(" / ")
            }
        ))
    })?;
    Ok(ComparisonOperand {
        artifact: path.to_string(),
        output: output.to_string(),
        witnesses,
        identity: found.identity.clone(),
        // 对照读数带自己的观测口径与出处：批次经 `atlas response declare-source`
        // 声明观测源并在 contrast 时核对通过 ⇒ `witness`；只声明（`declared`）或
        // 没声明（`unknown`）都不能证明两侧观测条件相同，比较最多到 `undetermined`。
        context_origin: found.context_origin,
        // 口径键必须齐全：缺失的键保留 null，让 verdict 点名缺哪个事实。
        // 旧产物没有这份字段时补成同一组 null，仍然不能当「相同」。
        measurement_context: Some(readout_context(&found.measurement_context)),
        value: found.value.is_finite().then_some(found.value),
    })
}

/// 读数口径的键集补齐：缺失的键写 `null`，不省略。
///
/// 省略一个键等于「没声明」，`null` 等于「这一侧不知道」——两者都不能支撑
/// 「两侧相同」，但 `null` 会在 reason 里被点名，便于追问缺的是哪个事实。
fn readout_context(recorded: &serde_json::Map<String, Value>) -> serde_json::Map<String, Value> {
    let mut context = recorded.clone();
    for key in CONTEXT_KEYS {
        context.entry(key.to_string()).or_insert(Value::Null);
    }
    context
}

/// 对照读数必须携带的观测口径键；与 worker / bundle 口径同名。
const CONTEXT_KEYS: [&str; 7] = [
    "samples",
    "eval_pos",
    "invocation",
    "phase",
    "cache_position",
    "source_dtype",
    "device",
];

/// 从一份计算结果里取出一条输出，落成比较的一侧。
fn result_operand(
    path: &str,
    output: &str,
    witnesses: BTreeMap<String, String>,
    value: &serde_json::Value,
) -> Result<ComparisonOperand, Fault> {
    let result = atlas_compute::load_result(&value)
        .map_err(|err| Fault::Runtime(format!("{path} 不是可用的计算结果：{err}")))?;
    let found = result
        .outputs
        .iter()
        .find(|item| item.id == output)
        .ok_or_else(|| {
            Fault::Usage(format!(
                "{path} 里没有输出 `{output}`；现有输出：{}",
                result
                    .outputs
                    .iter()
                    .map(|item| item.id.as_str())
                    .collect::<Vec<_>>()
                    .join(" / ")
            ))
        })?;
    let scalar = match &found.value {
        Some(serde_json::Value::Number(number)) => number.as_f64(),
        Some(_) => None,
        None => None,
    };
    let unit = found.unit.clone().ok_or_else(|| {
        Fault::Usage(format!(
            "{path}:{output} 没有单位；没有单位的读数不能进比较"
        ))
    })?;
    if scalar.is_none() && found.status == atlas_backend::BackendStatus::Ok {
        return Err(Fault::Usage(format!(
            "{path}:{output} 的值不是标量读数；数组/集合要先由算术图归约成标量再比较"
        )));
    }
    let measurement_context = match found.meta.get("measurement_context") {
        Some(Value::Object(value)) => {
            let mut context = value.clone();
            if let Some(status) = found.meta.get("external_execution") {
                context.insert("execution_verification".into(), status.clone());
            }
            if let Some(source) = found.meta.get("source") {
                context.insert("result_source".into(), source.clone());
            }
            Some(context)
        }
        Some(_) => return Err(Fault::Usage(format!("{path}:{output} 的 measurement_context 必须是对象"))),
        None => {
            let mut context = serde_json::Map::new();
            if let Some(status) = found.meta.get("external_execution") {
                context.insert("execution_verification".into(), status.clone());
            }
            if let Some(source) = found.meta.get("source") {
                context.insert("result_source".into(), source.clone());
            }
            (!context.is_empty()).then_some(context)
        }
    };
    Ok(ComparisonOperand {
        artifact: path.to_string(),
        output: output.to_string(),
        witnesses,
        identity: identity_of(
            found.quantity.clone(),
            found.pathway.clone(),
            found.scope.clone(),
            unit,
            found.estimator.clone(),
            found.model.clone(),
            found.corpus.clone(),
            found.condition.clone(),
            found.variable.clone(),
            found.task.clone(),
            found.frame.clone(),
        ),
        context_origin: result_context_origin(&found.meta),
        measurement_context,
        value: scalar.filter(|_| found.status == atlas_backend::BackendStatus::Ok),
    })
}

/// 结果侧观测口径的出处：由 bundle 观测输入派生出来的口径才算见证。
///
/// 计算图自己会把 `measurement_context_lineage`（basis=`input_declarations`）
/// 与每个输入的 `bundle_source` 一起写进产物。lineage 里至少有一个真实
/// bundle 来源 ⇒ 这个口径能指回一份上游测量记录（见证）。
///
/// 没有 lineage（手写结果 JSON）、输入只是调用方声明（没有 bundle 来源）、
/// 或外部执行未经独立复算（`external_execution` / 外部口径声明）⇒ 声明级：
/// 它能暴露冲突，不能证明两侧观测条件相同。
fn result_context_origin(meta: &serde_json::Map<String, Value>) -> ContextOrigin {
    let from_bundle = meta
        .get("measurement_context_lineage")
        .and_then(Value::as_object)
        .and_then(|lineage| lineage.get("source_provenance"))
        .and_then(Value::as_object)
        .is_some_and(|sources| sources.values().any(|source| !source.is_null()));
    let unverified_external = meta.get("external_execution").is_some()
        || meta.get("external_measurement_context_claim").is_some();
    if from_bundle && !unverified_external {
        ContextOrigin::Witness
    } else {
        ContextOrigin::Declared
    }
}

/// 同一对输入 + 同一口径 + 同一见证 + 同一声明 → 同一个 id（与生成时间无关）。
fn comparison_id(
    left: &ComparisonOperand,
    right: &ComparisonOperand,
    relation: &RelationRef,
    transport_candidate: &str,
    transport_validation: &str,
    declared_gaps: &[String],
) -> String {
    let mut hasher = Sha256::new();
    for part in [
        format!("{SCHEMA_COMPARISON}"),
        left.artifact.clone(),
        left.output.clone(),
        right.artifact.clone(),
        right.output.clone(),
        relation.relation.clone(),
        relation.domain.clone(),
        relation
            .tolerance
            .map(|value| hex_encode(value.to_bits().to_le_bytes()))
            .unwrap_or_else(|| "-".to_string()),
        relation.proof.clone().unwrap_or_else(|| "-".to_string()),
    ] {
        hasher.update(part.as_bytes());
        hasher.update([0u8]);
    }
    hasher.update(serde_json::to_vec(&relation.meta).expect("serializable relation metadata"));
    hasher.update([0u8]);
    for part in [transport_candidate, transport_validation] {
        hasher.update(part.as_bytes());
        hasher.update([0u8]);
    }
    for gap in declared_gaps {
        hasher.update(gap.as_bytes());
        hasher.update([0u8]);
    }
    // Content identity includes values, references and any measurement context.
    for operand in [left, right] {
        hasher.update(serde_json::to_vec(operand).expect("serializable comparison operand"));
        hasher.update([0u8]);
    }
    for operand in [&left.witnesses, &right.witnesses] {
        for (key, value) in operand {
            hasher.update(key.as_bytes());
            hasher.update([0u8]);
            hasher.update(value.as_bytes());
            hasher.update([0u8]);
        }
    }
    format!("comparison.{}", hex_encode(hasher.finalize()))
}
