//! `atlas prescribe verdict`：投影场 → `atlas.verdict/1`。
//!
//! 单 run（`--field`）可带语料画像，用来判 n-gram 支撑可达；
//! 批量（`--field-dir`）为每个 run 的全部注册算子各落一份判定。
//! **判定只读**：不训练、不写模型，也不回退到“默认方法”。

use std::fs;
use std::path::{Path, PathBuf};

use atlas_prescribe::profile::CorpusProfile;
use atlas_prescribe::verdict::{
    judge, FieldArtifact, OperatorRegistry, OperatorSpec, Thresholds, SCHEMA_VERDICT,
};

use crate::{Args, Fault};

use super::{field_run_id, file_receipt, now_iso, read_json, write_json};

/// 解析一个 [0,1] 阈值。
fn ratio(args: &Args, name: &str) -> Result<f64, Fault> {
    let raw = args.flag(name).ok_or_else(|| {
        Fault::Usage(format!(
            "缺 --{name}：判定阈值必须由调用方给出（真实参照不能硬编码默认值）"
        ))
    })?;
    let value: f64 = raw
        .parse()
        .map_err(|_| Fault::Usage(format!("--{name} 必须是数字")))?;
    if !(0.0..=1.0).contains(&value) {
        return Err(Fault::Usage(format!("--{name} 必须在 [0,1]")));
    }
    Ok(value)
}

fn signed_ratio(args: &Args, name: &str) -> Result<f64, Fault> {
    let raw = args.flag(name).ok_or_else(|| {
        Fault::Usage(format!(
            "缺 --{name}：判定阈值必须由调用方给出（真实参照不能硬编码默认值）"
        ))
    })?;
    let value: f64 = raw
        .parse()
        .map_err(|_| Fault::Usage(format!("--{name} 必须是数字")))?;
    if !(-1.0..=1.0).contains(&value) {
        return Err(Fault::Usage(format!("--{name} 必须在 [-1,1]")));
    }
    Ok(value)
}

fn thresholds(args: &Args) -> Result<Thresholds, Fault> {
    let t = Thresholds {
        struct_floor: ratio(args, "struct-floor")?,
        role_floor: ratio(args, "role-floor")?,
        capacity_floor: ratio(args, "capacity-floor")?,
        capacity_null_gap: ratio(args, "capacity-null-gap")?,
        // 路径冲突阈值是 cosine，天然可以为负；不能用 [0,1] 解析。
        path_conflict_floor: signed_ratio(args, "path-conflict-floor")?,
        support_floor: ratio(args, "support-floor")?,
    };
    t.validate().map_err(Fault::Usage)?;
    Ok(t)
}

fn selected_operators<'a>(
    args: &Args,
    registry: &'a OperatorRegistry,
) -> Result<Vec<&'a OperatorSpec>, Fault> {
    match args.flag("operator") {
        None => Ok(registry.all().iter().collect()),
        Some(raw) => raw
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|id| {
                registry.get(id).ok_or_else(|| {
                    Fault::Usage(format!(
                        "未知算子 {id:?}；可用：{}",
                        registry.ids().join(", ")
                    ))
                })
            })
            .collect(),
    }
}

fn judge_field(
    field_path: &Path,
    profile: Option<&CorpusProfile>,
    ops: &[&OperatorSpec],
    thresholds: &Thresholds,
    explicit_run: Option<&str>,
    created_at: &str,
    context_evidence: &[String],
) -> Result<Vec<atlas_prescribe::verdict::Verdict>, Fault> {
    let field: FieldArtifact = read_json(field_path)?;
    let run = field_run_id(field_path, explicit_run);
    ops.iter()
        .map(|spec| {
            judge(
                &field,
                spec,
                profile,
                thresholds,
                &run,
                created_at,
                context_evidence,
            )
            .map_err(|e| Fault::Runtime(format!("{}：{e}", field_path.display())))
        })
        .collect()
}

fn print_summary(verdicts: &[atlas_prescribe::verdict::Verdict]) {
    for v in verdicts {
        eprintln!(
            "{} {} -> {:?} coverage={:.4} ({})",
            v.run, v.operator, v.verdict, v.coverage.value, v.coverage.basis
        );
    }
}

/// 判定入口。
pub(super) fn cmd_verdict(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let thresholds = thresholds(&args)?;
    let (registry, registry_receipt) = super::load_registry(&args)?;
    let registry_evidence: Vec<String> = registry_receipt.iter().cloned().collect();
    let ops = selected_operators(&args, &registry)?;
    let created_at = now_iso();
    match (args.flag("field"), args.flag("field-dir")) {
        (Some(field), None) => {
            let field_path = PathBuf::from(field);
            let profile: Option<CorpusProfile> = match args.flag("profile") {
                Some(p) => Some(read_json(Path::new(p))?),
                None => None,
            };
            let out = args
                .flag("out")
                .ok_or_else(|| Fault::Usage("verdict 缺 --out".to_string()))?;
            let mut receipts = vec![file_receipt("field", &field_path)?];
            if let Some(p) = args.flag("profile") {
                receipts.push(file_receipt("profile", Path::new(p))?);
            }
            if let Some(receipt) = &registry_receipt {
                receipts.push(receipt.clone());
            }
            let verdicts = judge_field(
                &field_path,
                profile.as_ref(),
                &ops,
                &thresholds,
                args.flag("run"),
                &created_at,
                &registry_evidence,
            )?;
            write_json(Path::new(out), &verdicts)?;
            print_summary(&verdicts);
            eprintln!("verdict 写入 {out}；证据 {}", receipts.join("；"));
            Ok(())
        }
        (None, Some(dir)) => {
            if args.flag("profile").is_some() {
                return Err(Fault::Usage(
                    "--profile 只能与 --field 单 run 模式一起用".to_string(),
                ));
            }
            let out_dir = PathBuf::from(
                args.flag("out-dir")
                    .ok_or_else(|| Fault::Usage("批量模式缺 --out-dir".to_string()))?,
            );
            fs::create_dir_all(&out_dir)
                .map_err(|e| Fault::Runtime(format!("建目录 {} 失败：{e}", out_dir.display())))?;
            let mut fields = Vec::new();
            let root = PathBuf::from(dir);
            let direct = root.join("field.json");
            if direct.is_file() {
                fields.push(direct);
            }
            let entries = fs::read_dir(&root)
                .map_err(|e| Fault::Runtime(format!("读目录 {} 失败：{e}", root.display())))?;
            for entry in entries {
                let path = entry
                    .map_err(|e| Fault::Runtime(format!("读目录项失败：{e}")))?
                    .path();
                let candidate = path.join("field.json");
                if path.is_dir() && candidate.is_file() {
                    fields.push(candidate);
                }
            }
            fields.sort();
            if fields.is_empty() {
                return Err(Fault::Runtime(format!(
                    "{} 下没有 field.json（也没有 */field.json）",
                    root.display()
                )));
            }
            let mut total = 0usize;
            for path in &fields {
                let run = field_run_id(path, None);
                let verdicts = judge_field(
                    path,
                    None,
                    &ops,
                    &thresholds,
                    Some(&run),
                    &created_at,
                    &registry_evidence,
                )?;
                let out = out_dir.join(format!("{run}.verdicts.json"));
                write_json(&out, &verdicts)?;
                print_summary(&verdicts);
                total += verdicts.len();
            }
            eprintln!(
                "verdict 写入 {} 个文件，共 {total} 条（schema {SCHEMA_VERDICT}）",
                fields.len()
            );
            Ok(())
        }
        _ => Err(Fault::Usage(
            "verdict 需要二选一：--field <field.json> 或 --field-dir <目录>".to_string(),
        )),
    }
}
