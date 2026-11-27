//! `atlas prescribe null-band`：多个匹配 null run → `atlas.null_band/1`。
//!
//! 聚合在 Rust（`fitness::aggregate`），本入口只负责读测量、核对 schema、
//! 落盘与留证据。band 一旦落盘即冻结，后续 `fitness --null-band` 只读它。

use std::path::{Path, PathBuf};

use atlas_prescribe::fitness::{
    aggregate, FitnessMeasurement, NullArmMeta, SCHEMA_FITNESS_TEST, SCHEMA_NULL_BAND,
};

use crate::{Args, Fault};

use super::{file_receipt, now_iso, read_json, run_id, write_json};

/// null-band 入口。
pub(super) fn cmd_null_band(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let arm = args.required("arm", "匹配 null 的控制臂名")?;
    let meta = NullArmMeta {
        operator: args
            .required("operator", "该控制臂对应的算子 id")?
            .to_string(),
        content: args.required("content", "null 的随机内容口径")?.to_string(),
        source: args.required("source", "null 的顶层来源标签")?.to_string(),
        band_source: args
            .required("band-source", "null band 的来源标签")?
            .to_string(),
    };
    let raw = args.flag("measurements").ok_or_else(|| {
        Fault::Usage("null-band 缺 --measurements <a.json,b.json,...>".to_string())
    })?;
    let paths: Vec<PathBuf> = raw
        .split(',')
        .map(str::trim)
        .filter(|item| !item.is_empty())
        .map(PathBuf::from)
        .collect();
    if paths.len() < 2 {
        return Err(Fault::Usage(format!(
            "--measurements 至少需要 2 个 null run（现有 {}）",
            paths.len()
        )));
    }
    let out = args
        .flag("out")
        .ok_or_else(|| Fault::Usage("null-band 缺 --out".to_string()))?;

    let mut runs = Vec::with_capacity(paths.len());
    let mut receipts = Vec::with_capacity(paths.len());
    for path in &paths {
        let measurement: FitnessMeasurement = read_json(path)?;
        if measurement.schema != SCHEMA_FITNESS_TEST {
            return Err(Fault::Runtime(format!(
                "{} 的 schema 是 {:?}，不是 {SCHEMA_FITNESS_TEST}",
                path.display(),
                measurement.schema
            )));
        }
        runs.push((run_id(path, None), measurement));
        receipts.push(file_receipt("measurement", path)?);
    }

    let artifact = aggregate(&runs, arm, &meta, &now_iso()).map_err(Fault::Runtime)?;
    write_json(Path::new(out), &artifact)?;
    eprintln!(
        "null-band 写入 {out}；arm={arm} control={} mean={:.6} sd={:.6} n={}（schema {SCHEMA_NULL_BAND}）",
        artifact.control, artifact.band.mean, artifact.band.sd, artifact.band.n
    );
    for receipt in receipts {
        eprintln!("证据 {receipt}");
    }
    Ok(())
}
