//! `atlas prescribe fusion`：两份投影场 + CKA → `atlas.fusion.plan/1`。
//!
//! 这是联合模型的结构规划入口：先算 small 的 LoRA 欠能、big 的同角色供给、
//! 跨模型几何与路径方向，再给出接桥位置、覆盖上限与接口函数类。
//! 它不训练、不预测收益；缺的测量写入 `missing_measurements`。

use std::path::PathBuf;

use atlas_prescribe::fusion::{
    plan_fusion, FusionCka, FusionPlan, FusionThresholds, SCHEMA_FUSION_PLAN,
};
use atlas_prescribe::verdict::FieldArtifact;

use crate::{Args, Fault};

use super::{file_receipt, now_iso, read_json, write_json};

fn number(args: &Args, name: &str) -> Result<f64, Fault> {
    let raw = args.flag(name).ok_or_else(|| {
        Fault::Usage(format!(
            "缺 --{name}：规划阈值必须由调用方给出（不能硬编码默认值）"
        ))
    })?;
    let value: f64 = raw
        .parse()
        .map_err(|_| Fault::Usage(format!("--{name} 必须是数字")))?;
    if !value.is_finite() {
        return Err(Fault::Usage(format!("--{name} 必须是有限数字")));
    }
    Ok(value)
}

fn integer(args: &Args, name: &str) -> Result<usize, Fault> {
    let raw = args.flag(name).ok_or_else(|| {
        Fault::Usage(format!(
            "缺 --{name}：规划参数必须由调用方给出（不能硬编码默认值）"
        ))
    })?;
    raw.parse::<usize>()
        .map_err(|_| Fault::Usage(format!("--{name} 必须是非负整数")))
}

fn floors(args: &Args) -> Result<Vec<f64>, Fault> {
    let raw = required(args, "sensitivity-floors")?;
    let mut out = Vec::new();
    for item in raw.split(',') {
        let text = item.trim();
        if text.is_empty() {
            return Err(Fault::Usage("--sensitivity-floors 含空项".to_string()));
        }
        let value: f64 = text
            .parse()
            .map_err(|_| Fault::Usage(format!("--sensitivity-floors 的 {text} 不是数字")))?;
        if !value.is_finite() {
            return Err(Fault::Usage(format!(
                "--sensitivity-floors 的 {text} 不是有限数字"
            )));
        }
        out.push(value);
    }
    Ok(out)
}

fn thresholds(args: &Args) -> Result<FusionThresholds, Fault> {
    let t = FusionThresholds {
        cka_floor: number(args, "cka-floor")?,
        probe_floor: number(args, "probe-floor")?,
        path_floor: number(args, "path-floor")?,
        path_veto_floor: number(args, "path-veto-floor")?,
        min_tap: integer(args, "min-tap")? as i32,
        budget: integer(args, "budget")?,
        top: integer(args, "top")?,
        sensitivity_floors: floors(args)?,
    };
    t.validate().map_err(Fault::Usage)?;
    Ok(t)
}

fn required<'a>(args: &'a Args, name: &str) -> Result<&'a str, Fault> {
    args.flag(name)
        .ok_or_else(|| Fault::Usage(format!("fusion 缺 --{name}")))
}

fn print_summary(plan: &FusionPlan) {
    let p = &plan.possibility;
    eprintln!(
        "small {} → LoRA {:.2}%，欠能 {:.2}%（{}）",
        plan.small.id,
        100.0 * p.lora_reach_frac,
        100.0 * p.deficit_frac,
        p.deficit_by_role
            .iter()
            .filter(|(_, v)| **v > 0.0)
            .map(|(k, v)| format!("{k} {:.2}%", 100.0 * v))
            .collect::<Vec<_>>()
            .join(" / ")
    );
    match (&p.max_structural_site, p.max_structural_reach_frac) {
        (Some(site), Some(reach)) => eprintln!(
            "结构上限 L{}←tap{} CKA {:.3} {:?}：union {:.2}%，增量 {:+.2} pp",
            site.small_layer,
            site.big_tap,
            site.cka,
            site.status,
            100.0 * reach,
            100.0 * site.marginal_reach_frac
        ),
        _ => eprintln!("结构上限：无可用桥位"),
    }
    match (&p.gate_pass_site, p.gate_pass_reach_frac) {
        (Some(site), Some(reach)) => eprintln!(
            "全门最优 L{}←tap{}：union {:.2}%",
            site.small_layer,
            site.big_tap,
            100.0 * reach
        ),
        _ => eprintln!("全门最优：无（路径或几何未过门）"),
    }
    if let (Some(site), Some(reach)) = (&p.conditional_site, p.conditional_reach_frac) {
        eprintln!(
            "条件最优 L{}←tap{} CKA {:.3}：union {:.2}%，需补测量或换接口",
            site.small_layer,
            site.big_tap,
            site.cka,
            100.0 * reach
        );
    }
    if plan.selected.is_empty() {
        eprintln!("预算内选中 0 座桥");
    } else {
        for s in &plan.selected {
            eprintln!(
                "选中 L{}←tap{}：新增 {:.2} pp，接口 {:?}",
                s.small_layer,
                s.big_tap,
                100.0 * s.newly_covered_share,
                s.interface
            );
        }
    }
    eprintln!(
        "缺测量 {} 项；理由 {} 条",
        plan.missing_measurements.len(),
        plan.why.len()
    );
}

/// 规划入口。
pub(super) fn cmd_fusion(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let thresholds = thresholds(&args)?;
    let small_path = PathBuf::from(required(&args, "small-field")?);
    let big_path = PathBuf::from(required(&args, "big-field")?);
    let cka_path = PathBuf::from(required(&args, "cka")?);
    let out = PathBuf::from(required(&args, "out")?);

    let small: FieldArtifact = read_json(&small_path)?;
    let big: FieldArtifact = read_json(&big_path)?;
    let cka: FusionCka = read_json(&cka_path)?;
    let plan = plan_fusion(&small, &big, &cka, thresholds, &now_iso())
        .map_err(|e| Fault::Runtime(format!("融合规划失败：{e}")))?;

    write_json(&out, &plan)?;
    print_summary(&plan);
    eprintln!(
        "fusion 写入 {}（schema {SCHEMA_FUSION_PLAN}）；证据 {}；{}；{}",
        out.display(),
        file_receipt("small", &small_path)?,
        file_receipt("big", &big_path)?,
        file_receipt("cka", &cka_path)?
    );
    Ok(())
}
