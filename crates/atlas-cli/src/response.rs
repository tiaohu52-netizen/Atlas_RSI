//! `atlas response …` —— 已有响应证据上的跨空间对照。
//!
//! 只做算术：读 `atlas.response/1`，在**同一 model / task / condition / split /
//! alpha / sign** 下比较两个空间的响应序列，输出 `atlas.response_contrast/1`。
//! 不跑前向、不读权重、不下机制结论；缺的证据写进 `missing`，配不上对的范围写进
//! `incomparable`。

use std::time::{SystemTime, UNIX_EPOCH};

use std::fs;
use std::path::Path;

use atlas_space::response::{
    check_witness, contrast_responses_with, pointer_from_batch, ContrastError, ContrastInput,
    ContrastProvenance, ContrastSpec, PointerRead, ResponseBatch, UpstreamArtifact, WitnessCheck,
};
use hex::encode as hex_encode;
use sha2::{Digest as Sha2Digest, Sha256};

use crate::jsonio::emit;
use crate::{Args, Fault};

const USAGE: &str = "用法：
  atlas response declare-source <response.json> --upstream <测量产物.json>
        给响应批次声明观测源：对上游产物字节重算 SHA-256，把
        meta.observation_source = {artifact, digest, schema} 写进批次（就地回写）。
        上游必须是 atlas.bundle/*（witness 判定层只解析 bundle 的 caliber.extra 口径）。
        digest 是本命令对文件字节重算的，不是抄来的声明；contrast 时会再次重算核对。
  atlas response contrast <response.json> --space-a <id> --space-b <id> \\
      --tolerance <相对残差容差> [--reference-kind <方向种类>] \\
      [--readout-quantity <量名>] [--out <report.json>]
        对照两个空间的响应序列（尺度 / 形状 / 秩 / 逐文本稳定性 / 跨 split 迁移）；
        不执行前向，不读张量载荷，只消费已登记的 atlas.response/1 证据；
        --readout-quantity 把已判定的尺度拟合成可寻址读数（readouts[]）发布，
        身份取自批次自己声明的全局定位符（模型摘要 / 语料 token 摘要 / 任务目标），
        供 atlas compute compare 直接引用；不给就不发布任何读数；
        readouts[] 同时携带观测口径（measurement_context：samples / eval_pos /
        invocation / phase / cache_position / source_dtype / device）与出处
        （context_origin）。口径只从批次的 observation 块读出：写了就是 declared，
        没写就是 unknown；两者都不能证明两侧观测条件相同，所以经比较最多到
        undetermined。
        --upstream <产物路径>：给口径核对型生产者一个入口 —— 打开该上游观测产物、
        重算其字节摘要、与批次 meta.observation_source 声明的 artifact/digest/schema
        逐项核对；只有全部相符才写出 witness 档口径，否则口径保持声明档、
        把不符点如实写进 missing（不升级、不静默通过）。
        不给 --upstream 时按 meta.observation_source.artifact 自动定位；
        都没有 ⇒ 口径停在声明档，这是正确形态，不是失败";

/// `atlas response` 的入口。
pub(crate) fn run(argv: &[String]) -> Result<(), Fault> {
    if crate::args::print_help(USAGE, argv) {
        return Ok(());
    }
    let Some(command) = argv.first() else {
        return Err(Fault::Usage(USAGE.to_string()));
    };
    match command.as_str() {
        "-h" | "--help" | "help" => {
            println!("{USAGE}");
            Ok(())
        }
        "contrast" => contrast(&argv[1..]),
        "declare-source" => declare_source(&argv[1..]),
        other => Err(Fault::Usage(format!(
            "未知 response 子命令 `{other}`\n{USAGE}"
        ))),
    }
}

/// 观测源声明生产者：把上游测量产物（atlas.bundle/2）的**重算摘要**写进批次的
/// `meta.observation_source`。
///
/// 这是见证链条的声明半环：`atlas response contrast --upstream`（判定半环）会重开
/// 该产物、再次重算摘要并与本声明逐字节比对 —— 两端摘要都出自对同一文件的独立
/// 重算，声明抄不来。本命令只做三件 CLI 才有能力的事：解析批次契约、对上游字节
/// 算 SHA-256、把声明写回批次；不做任何「核对通过与否」的判断（那是 contrast 的
/// `check_witness` 的事）。
fn declare_source(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let path = args.at(0, "response 批次产物")?;
    let upstream = args.flag("upstream").ok_or_else(|| {
        Fault::Usage(
            "缺 --upstream：观测源声明必须点名上游测量产物（atlas.bundle/2）".to_string(),
        )
    })?;
    if path == upstream {
        return Err(Fault::Usage(
            "批次与上游产物不能是同一份文件：声明的出处不能是它自己".to_string(),
        ));
    }

    // 批次：解析并过契约自检（声明必须落在合格批次上）。
    let bytes =
        fs::read(path).map_err(|err| Fault::Runtime(format!("读 {path} 失败：{err}")))?;
    let mut value: serde_json::Value = serde_json::from_slice(&bytes)
        .map_err(|err| Fault::Runtime(format!("解析 {path} 失败：{err}")))?;
    ResponseBatch::from_json_value(&value)
        .map_err(|err| Fault::Runtime(format!("{path} 不是可用的 atlas.response/1：{err}")))?;

    // 上游：读字节、重算摘要、剥 {"bundle": …} 传输壳、读 schema。
    let raw =
        fs::read(upstream).map_err(|err| Fault::Runtime(format!("读 {upstream} 失败：{err}")))?;
    let digest = format!("sha256:{}", hex_encode(Sha256::digest(&raw)));
    let upstream_value: serde_json::Value = serde_json::from_slice(&raw)
        .map_err(|err| Fault::Runtime(format!("解析 {upstream} 失败：{err}")))?;
    let peeled = upstream_value.get("bundle").unwrap_or(&upstream_value);
    let schema = peeled
        .get("schema")
        .and_then(serde_json::Value::as_str)
        .filter(|text| !text.trim().is_empty())
        .ok_or_else(|| {
            Fault::Usage(format!(
                "上游产物 {upstream} 没有 `schema` 字段：观测源声明必须点名产物类型"
            ))
        })?;
    if !schema.starts_with("atlas.bundle/") {
        return Err(Fault::Usage(format!(
            "上游产物 schema 是 `{schema}`；观测源声明当前只接受 atlas.bundle/*\
             （witness 判定层只解析 bundle 的 caliber.extra 口径，缺的是生产者不是闸）"
        )));
    }

    // 声明写进开放 meta 映射，就地回写（不经类型重新序列化，批次里的未知键原样保留）。
    let meta = value
        .as_object_mut()
        .ok_or_else(|| Fault::Runtime(format!("{path} 顶层不是对象")))?;
    let batch_meta = meta
        .entry("meta")
        .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()));
    let batch_meta = batch_meta
        .as_object_mut()
        .ok_or_else(|| Fault::Runtime(format!("{path} 的 meta 不是对象")))?;
    batch_meta.insert(
        pointer_key().to_string(),
        serde_json::json!({
            "artifact": upstream,
            "digest": digest,
            "schema": schema,
        }),
    );
    let stamped = serde_json::to_string_pretty(&value)
        .map_err(|err| Fault::Runtime(format!("序列化 {path} 失败：{err}")))?;
    fs::write(path, stamped)
        .map_err(|err| Fault::Runtime(format!("写 {path} 失败：{err}")))?;
    println!(
        "observation_source 已声明：artifact={upstream} digest={digest} schema={schema}"
    );
    Ok(())
}

/// 批次里声明上游观测产物的键；与 `atlas-space` 判定层的 `POINTER_KEY` 同名。
fn pointer_key() -> &'static str {
    "observation_source"
}

fn contrast(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    if argv
        .iter()
        .any(|item| matches!(item.as_str(), "-h" | "--help" | "help"))
    {
        println!("{USAGE}");
        return Ok(());
    }
    let path = args.at(0, "response 产物")?;
    let space_a = required(&args, "space-a")?;
    let space_b = required(&args, "space-b")?;
    let tolerance: f64 = args.number("tolerance", "相对残差容差")?;
    let reference_kind = args.flag("reference-kind").map(str::to_string);
    let readout_quantity = args.flag("readout-quantity").map(str::to_string);
    let spec = ContrastSpec {
        space_a: space_a.to_string(),
        space_b: space_b.to_string(),
        tolerance,
        reference_kind: reference_kind.clone(),
        readout_quantity,
    };

    let bytes = std::fs::read(path).map_err(|err| Fault::Runtime(format!("读 {path} 失败：{err}")))?;
    let value: serde_json::Value = serde_json::from_slice(&bytes)
        .map_err(|err| Fault::Runtime(format!("解析 {path} 失败：{err}")))?;
    let batch = ResponseBatch::from_json_value(&value)
        .map_err(|err| Fault::Runtime(format!("{path} 不是可用的 atlas.response/1：{err}")))?;
    let invalid = batch.violations();
    if !invalid.is_empty() {
        return Err(Fault::Runtime(format!(
            "{path} 未通过响应契约自检：{}",
            invalid.join("；")
        )));
    }

    let digest = format!("sha256:{}", hex_encode(Sha256::digest(&bytes)));
    let input = contrast_input(path, &digest, &batch, space_a, space_b)?;
    let provenance = ContrastProvenance {
        generator: "atlas response contrast".to_string(),
        argv: argv.to_vec(),
        generated_at_unix: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|elapsed| elapsed.as_secs())
            .unwrap_or_default(),
        recipe_digest: recipe_digest(&digest, &spec),
    };
    let witness = check_upstream_witness(&args, path, &batch)?;
    let report = contrast_responses_with(&batch, &spec, input, provenance, witness.as_ref())
        .map_err(|err| match err {
            ContrastError::Invalid(message) => Fault::Usage(message),
        })?;
    let invalid = report.violations();
    if !invalid.is_empty() {
        return Err(Fault::Runtime(format!(
            "对照报告未通过自检：{}",
            invalid.join("；")
        )));
    }
    emit(&args, &report)
}

fn required<'a>(args: &'a Args, name: &str) -> Result<&'a str, Fault> {
    args.flag(name).ok_or_else(|| {
        Fault::Usage(format!(
            "缺 --{name}：对照的两端与容差必须由调用方显式给出，Atlas 不预置口径"
        ))
    })
}


/// 口径核对型生产者：把上游观测产物读进来，与批次声明逐项核对，产出 `WitnessCheck`。
///
/// 分工严格按 `witness.rs` 的模块文档：**判定语义全在 `check_witness` 里**，本函数只做
/// 三件 CLI 才有能力做的事 —— 解析路径、读字节、对字节重算 SHA-256。
/// 也就是说：这里既不判断"摘要对不对"，也不判断"口径字段符不符"，只是把输入备齐。
///
/// 返回 `Ok(None)` 的两种情形都是**正确形态**，不是失败：
/// - 批次没声明 `meta.observation_source` ⇒ 调用方没给核对依据，口径停在声明档；
/// - 没给 `--upstream` 且声明里也没有可用 artifact 路径 ⇒ 同上。
///
/// 声明了却核对不上（摘要不符 / schema 不符 / 缺字段）⇒ 返回 `Ok(Some(Conflict|Insufficient))`，
/// 由判定层原样写进 `missing` 并保持口径不升级 —— 绝不在这里"想办法让它通过"。
fn check_upstream_witness(
    args: &Args,
    response_path: &str,
    batch: &ResponseBatch,
) -> Result<Option<WitnessCheck>, Fault> {
    // 指针优先取批次自己的声明；没有声明就不核对。
    let pointer = match pointer_from_batch(batch) {
        PointerRead::Absent => return Ok(None),
        PointerRead::Incomplete { gaps } => {
            // 声明了但定位符不齐：如实报"缺什么才能核对"，不猜路径。
            return Ok(Some(WitnessCheck::Insufficient { gaps }));
        }
        PointerRead::Declared(pointer) => pointer,
    };

    // 路径来源：--upstream 显式给出 > 声明里的 artifact（相对响应文件所在目录）。
    let candidate = args
        .flag("upstream")
        .map(str::to_string)
        .unwrap_or_else(|| pointer.artifact.clone());
    if candidate.trim().is_empty() {
        return Ok(Some(WitnessCheck::Insufficient {
            gaps: vec!["声明了 observation_source 但 artifact 路径为空：见证必须点名它出自哪份产物".to_string()],
        }));
    }
    let upstream_path = resolve_upstream_path(response_path, &candidate);

    let bytes = match fs::read(&upstream_path) {
        Ok(bytes) => bytes,
        Err(err) => {
            // 打不开 ≠ 核对失败：缺的是"那份产物"，如实说清楚，不编造摘要。
            return Ok(Some(WitnessCheck::Insufficient {
                gaps: vec![format!(
                    "上游观测产物 `{}` 读不出来（{err}）；没有字节就无法核对口径，见证不成立",
                    upstream_path.display()
                )],
            }));
        }
    };
    let digest = format!("sha256:{}", hex_encode(Sha256::digest(&bytes)));
    let value: serde_json::Value = match serde_json::from_slice(&bytes) {
        Ok(value) => value,
        Err(err) => {
            return Ok(Some(WitnessCheck::Insufficient {
                gaps: vec![format!(
                    "上游观测产物 `{}` 不是可解析的 JSON（{err}）；口径无法逐键核对",
                    upstream_path.display()
                )],
            }));
        }
    };
    // worker 会把 bundle 包在 {"bundle": …} 里；剥壳后才是 atlas.bundle/2 裸对象。
    let value = value.get("bundle").cloned().unwrap_or(value);

    let path_text = upstream_path.display().to_string();
    let artifact = UpstreamArtifact {
        path: &path_text,
        digest: &digest,
        value: &value,
    };
    Ok(Some(check_witness(
        &pointer,
        &artifact,
        batch.observation.as_ref(),
        None,
    )))
}

/// 解析上游产物路径：绝对路径原样用；相对路径按**响应文件所在目录**解析
/// （约定：上游产物与响应文件写在一起，调用方不必写绝对路径）。
fn resolve_upstream_path(response_path: &str, candidate: &str) -> std::path::PathBuf {
    let raw = Path::new(candidate);
    if raw.is_absolute() {
        return raw.to_path_buf();
    }
    match Path::new(response_path).parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir.join(raw),
        _ => raw.to_path_buf(),
    }
}
/// 报告绑定的是哪一份证据、哪两个空间。
fn contrast_input(
    path: &str,
    digest: &str,
    batch: &ResponseBatch,
    space_a: &str,
    space_b: &str,
) -> Result<ContrastInput, Fault> {
    let space = |id: &str| {
        batch
            .spaces
            .iter()
            .find(|space| space.id == id)
            .ok_or_else(|| {
                Fault::Usage(format!(
                    "空间 `{id}` 不在 {path} 的 spaces 里；已声明：{}",
                    batch
                        .spaces
                        .iter()
                        .map(|space| space.id.as_str())
                        .collect::<Vec<_>>()
                        .join(" / ")
                ))
            })
    };
    let a = space(space_a)?;
    let b = space(space_b)?;
    Ok(ContrastInput {
        path: path.to_string(),
        digest: digest.to_string(),
        response_id: batch.id.clone(),
        model_architecture: batch.model.architecture.clone(),
        model_revision: batch.model.revision.clone(),
        model_digest: batch.model.digest.clone(),
        task_objective: batch.task.objective.clone(),
        task_anchor: batch.task.anchor.clone(),
        task_reduction: batch.task.reduction.clone(),
        task_output_probe: batch.task.output_probe.clone(),
        unit: batch.task.unit.clone(),
        dtype: batch.condition.dtype.clone(),
        device: batch.condition.device.clone(),
        seed: batch.condition.seed,
        log_prob_dtype: batch.condition.log_prob_dtype.clone(),
        repeat_noise_scope: batch.condition.repeat_noise_scope.clone(),
        negative_kl_policy: batch.condition.negative_kl_policy.clone(),
        space_a: a.id.clone(),
        kind_a: a.kind.clone(),
        target_a: a.target.clone(),
        frame_a: a.frame.clone(),
        space_b: b.id.clone(),
        kind_b: b.kind.clone(),
        target_b: b.target.clone(),
        frame_b: b.frame.clone(),
    })
}

/// 同一输入 + 同一口径 → 同一报告 id（与生成时间无关）。
fn recipe_digest(input_digest: &str, spec: &ContrastSpec) -> String {
    let mut hasher = Sha256::new();
    hasher.update(input_digest.as_bytes());
    hasher.update([0u8]);
    hasher.update(spec.space_a.as_bytes());
    hasher.update([0u8]);
    hasher.update(spec.space_b.as_bytes());
    hasher.update([0u8]);
    hasher.update(spec.tolerance.to_bits().to_le_bytes());
    hasher.update([0u8]);
    hasher.update(spec.reference_kind.as_deref().unwrap_or("-").as_bytes());
    hasher.update([0u8]);
    hasher.update(spec.readout_quantity.as_deref().unwrap_or("-").as_bytes());
    format!("sha256:{}", hex_encode(hasher.finalize()))
}
