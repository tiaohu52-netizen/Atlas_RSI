//! `atlas prescribe fitness`：训练后测量 → `atlas.fitness/1`。
//!
//! 单测量（`--measurement`）可指定臂；批量（`--dir`）为每个
//! `fitness_test.json` 落一份逐臂判定。**判定只读**：不训练、不改测量。
//! 硬门顺序固定为 reachability → support_preservation → generalization →
//! identifiability → 测度内排名。

use std::fs;
use std::path::{Path, PathBuf};

use atlas_prescribe::fitness::{
    evaluate, pareto, rank, resolvable_arms, resolve_arm, Fitness, FitnessMeasurement,
    FitnessThresholds, NullBandArtifact, SCHEMA_FITNESS, SCHEMA_NULL_BAND,
};
use atlas_prescribe::verdict::OperatorRegistry;

use crate::{Args, Fault};

use super::{file_receipt, load_registry, now_iso, read_json, run_id, write_json};

/// 阈值必须显式给出：它们是真实参照的一部分，不能有硬编码默认值。
fn number(args: &Args, name: &str) -> Result<f64, Fault> {
    let raw = args.flag(name).ok_or_else(|| {
        Fault::Usage(format!(
            "缺 --{name}：判定阈值必须由调用方给出（真实参照不能硬编码默认值）"
        ))
    })?;
    let value: f64 = raw
        .parse()
        .map_err(|_| Fault::Usage(format!("--{name} 必须是数字")))?;
    if !value.is_finite() {
        return Err(Fault::Usage(format!("--{name} 必须是有限数")));
    }
    Ok(value)
}

fn ratio(args: &Args, name: &str) -> Result<f64, Fault> {
    let value = number(args, name)?;
    if !(0.0..=1.0).contains(&value) {
        return Err(Fault::Usage(format!("--{name} 必须在 [0,1]")));
    }
    Ok(value)
}

fn non_negative(args: &Args, name: &str) -> Result<f64, Fault> {
    let value = number(args, name)?;
    if value < 0.0 {
        return Err(Fault::Usage(format!("--{name} 必须是非负数")));
    }
    Ok(value)
}

fn positive(args: &Args, name: &str) -> Result<f64, Fault> {
    let value = number(args, name)?;
    if value <= 0.0 {
        return Err(Fault::Usage(format!("--{name} 必须为正数")));
    }
    Ok(value)
}

fn thresholds(args: &Args) -> Result<FitnessThresholds, Fault> {
    let thresholds = FitnessThresholds {
        coverage_floor: ratio(args, "coverage-floor")?,
        capacity_floor: ratio(args, "capacity-floor")?,
        damage_floor: non_negative(args, "damage-floor")?,
        generalization_floor: non_negative(args, "generalization-floor")?,
        train_gap_floor: non_negative(args, "train-gap-floor")?,
        identifiability_z: positive(args, "identifiability-z")?,
    };
    thresholds.validate().map_err(Fault::Usage)?;
    Ok(thresholds)
}

fn modes_for(
    measurement: &FitnessMeasurement,
    filter: Option<&str>,
    registry: &OperatorRegistry,
) -> Result<Vec<String>, Fault> {
    let modes: Vec<String> = match filter {
        Some(raw) => raw
            .split(',')
            .map(str::trim)
            .filter(|item| !item.is_empty())
            .map(|mode| {
                resolve_arm(registry, mode).map_err(Fault::Usage)?;
                Ok(mode.to_string())
            })
            .collect::<Result<Vec<_>, Fault>>()?,
        // 默认只判能在注册表里解析的候选算子；`lora_null` 等控制臂因为没有
        // 别名而自然被排除，不需要在代码里写死控制臂名单。
        None => resolvable_arms(registry, measurement)
            .into_iter()
            .map(str::to_string)
            .collect(),
    };
    if modes.is_empty() {
        return Err(Fault::Runtime("没有可判定的臂".to_string()));
    }
    for mode in &modes {
        if !measurement.arms.contains_key(mode) {
            return Err(Fault::Runtime(format!(
                "测量没有臂 {mode}；可用：{}",
                measurement.arm_names().join(", ")
            )));
        }
    }
    Ok(modes)
}

fn evaluate_measurement(
    measurement: &FitnessMeasurement,
    filter: Option<&str>,
    thresholds: &FitnessThresholds,
    registry: &OperatorRegistry,
    run: &str,
    created_at: &str,
) -> Result<Vec<Fitness>, Fault> {
    measurement.validate().map_err(Fault::Runtime)?;
    let modes = modes_for(measurement, filter, registry)?;
    modes
        .iter()
        .map(|mode| {
            evaluate(measurement, mode, thresholds, registry, run, created_at)
                .map_err(Fault::Runtime)
        })
        .collect()
}

fn drift_summary(item: &Fitness) -> String {
    match &item.drift_h {
        Some(drift) => format!(
            "mid={:.4} tail={:?} cka={:.3} signed={:?}",
            drift.rel_drift_mid,
            drift.slice_rel_drift.get("tail/body"),
            drift.cka_mid,
            drift.signed_overall
        ),
        None => "missing".to_string(),
    }
}

fn print_summary(fitness: &[Fitness]) {
    for item in fitness {
        eprintln!(
            "{} {} -> {:?} coverage={:?} tail_damage={:?} drift_H=[{}] holdout_delta={:?} rank={:?}",
            item.run,
            item.operator,
            item.verdict,
            item.coverage.value,
            item.damage.tail_body,
            drift_summary(item),
            item.generalization.holdout_delta,
            item.rank
        );
        if let Some(front) = &item.pareto {
            eprintln!(
                "  pareto on_front={} axes={}",
                front.on_front,
                front.axes.join("|")
            );
        }
    }
}

/// 把 `atlas.null_band/1` 注入测量；显式 band 覆盖测量内嵌的同臂 band。
fn apply_null_band(
    measurement: &mut FitnessMeasurement,
    artifact: &NullBandArtifact,
    registry: &OperatorRegistry,
) -> Result<(), String> {
    if artifact.schema != SCHEMA_NULL_BAND {
        return Err(format!(
            "null band schema 是 {:?}，不是 {SCHEMA_NULL_BAND}",
            artifact.schema
        ));
    }
    let control = artifact.control.as_str();
    let matched: Vec<String> = measurement
        .arm_names()
        .into_iter()
        .filter(|mode| {
            resolve_arm(registry, mode)
                .map(|arm| arm.operator == control)
                .unwrap_or(false)
        })
        .collect();
    if matched.is_empty() {
        return Err(format!(
            "null band 的 control {control} 在测量里没有对应臂；可用：{}",
            measurement.arm_names().join(", ")
        ));
    }
    for mode in &matched {
        measurement.null.remove(mode);
    }
    measurement
        .null
        .insert(control.to_string(), artifact.band.clone());
    Ok(())
}

/// fitness 入口。
pub(super) fn cmd_fitness(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let thresholds = thresholds(&args)?;
    let (registry, registry_receipt) = load_registry(&args)?;
    if let Some(receipt) = &registry_receipt {
        eprintln!("使用外部算子注册表：{receipt}");
    }
    let created_at = now_iso();
    match (args.flag("measurement"), args.flag("dir")) {
        (Some(measurement), None) => {
            let measurement_path = PathBuf::from(measurement);
            let mut parsed: FitnessMeasurement = read_json(&measurement_path)?;
            if let Some(path) = args.flag("null-band") {
                let artifact: NullBandArtifact = read_json(Path::new(path))?;
                apply_null_band(&mut parsed, &artifact, &registry).map_err(Fault::Runtime)?;
            }
            let out = args
                .flag("out")
                .ok_or_else(|| Fault::Usage("fitness 缺 --out".to_string()))?;
            let run = run_id(&measurement_path, args.flag("run"));
            let mut items = evaluate_measurement(
                &parsed,
                args.flag("arm"),
                &thresholds,
                &registry,
                &run,
                &created_at,
            )?;
            rank(&mut items);
            pareto(&mut items);
            write_json(Path::new(out), &items)?;
            print_summary(&items);
            eprintln!(
                "fitness 写入 {out}；证据 {}",
                file_receipt("measurement", &measurement_path)?
            );
            Ok(())
        }
        (None, Some(dir)) => {
            let out_dir = PathBuf::from(
                args.flag("out-dir")
                    .ok_or_else(|| Fault::Usage("批量模式缺 --out-dir".to_string()))?,
            );
            let band: Option<NullBandArtifact> = match args.flag("null-band") {
                Some(path) => Some(read_json(Path::new(path))?),
                None => None,
            };
            fs::create_dir_all(&out_dir)
                .map_err(|e| Fault::Runtime(format!("建目录 {} 失败：{e}", out_dir.display())))?;
            let mut files = Vec::new();
            let root = PathBuf::from(dir);
            let direct = root.join("fitness_test.json");
            if direct.is_file() {
                files.push(direct);
            }
            let entries = fs::read_dir(&root)
                .map_err(|e| Fault::Runtime(format!("读目录 {} 失败：{e}", root.display())))?;
            for entry in entries {
                let path = entry
                    .map_err(|e| Fault::Runtime(format!("读目录项失败：{e}")))?
                    .path();
                let candidate = path.join("fitness_test.json");
                if path.is_dir() && candidate.is_file() {
                    files.push(candidate);
                }
            }
            files.sort();
            if files.is_empty() {
                return Err(Fault::Runtime(format!(
                    "{} 下没有 fitness_test.json（也没有 */fitness_test.json）",
                    root.display()
                )));
            }
            let mut total = 0usize;
            let mut written = 0usize;
            let mut failures = Vec::new();
            for path in &files {
                let mut parsed: FitnessMeasurement = match read_json(path) {
                    Ok(value) => value,
                    Err(error) => {
                        eprintln!("[跳过] {}：{error}", path.display());
                        failures.push(format!("{}：{error}", path.display()));
                        continue;
                    }
                };
                if let Some(artifact) = &band {
                    if let Err(error) = apply_null_band(&mut parsed, artifact, &registry) {
                        eprintln!("[跳过] {}：{error}", path.display());
                        failures.push(format!("{}：{error}", path.display()));
                        continue;
                    }
                }
                let run = run_id(path, None);
                let mut items = match evaluate_measurement(
                    &parsed,
                    args.flag("arm"),
                    &thresholds,
                    &registry,
                    &run,
                    &created_at,
                ) {
                    Ok(value) => value,
                    Err(error) => {
                        eprintln!("[跳过] {}：{error}", path.display());
                        failures.push(format!("{}：{error}", path.display()));
                        continue;
                    }
                };
                rank(&mut items);
                pareto(&mut items);
                let out = out_dir.join(format!("{run}.fitness.json"));
                write_json(&out, &items)?;
                print_summary(&items);
                total += items.len();
                written += 1;
            }
            eprintln!(
                "fitness 写入 {written}/{} 个文件，共 {total} 条（schema {SCHEMA_FITNESS}）",
                files.len()
            );
            if !failures.is_empty() {
                return Err(Fault::Runtime(format!(
                    "{} 个测量失败，已跳过：{}",
                    failures.len(),
                    failures.join("；")
                )));
            }
            Ok(())
        }
        _ => Err(Fault::Usage(
            "fitness 需要二选一：--measurement <fitness_test.json> 或 --dir <目录>".to_string(),
        )),
    }
}

#[cfg(test)]
mod tests;
