//! `atlas prescribe calibrate`：已有实验矩阵 → `atlas.calibration/1` + LOCO 报告。

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use atlas_prescribe::calibrate::{fit, predict, FeatureVector, Observation, FEATURE_NAMES};
use atlas_prescribe::probe::ProbeArtifact;
use atlas_prescribe::profile::CorpusProfile;

use crate::{Args, Fault};

use super::{now_iso, read_json, write_json};

pub(super) fn cmd_calibrate(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let analysis_path = PathBuf::from(
        args.flag("analysis")
            .ok_or_else(|| Fault::Usage("calibrate 缺 --analysis".to_string()))?,
    );
    let probe_dir = PathBuf::from(
        args.flag("probe-dir")
            .ok_or_else(|| Fault::Usage("calibrate 缺 --probe-dir".to_string()))?,
    );
    let profile_dir = PathBuf::from(
        args.flag("profile-dir")
            .ok_or_else(|| Fault::Usage("calibrate 缺 --profile-dir".to_string()))?,
    );
    let lambda: f64 = args.number("lambda", "正数")?;
    let min_sp: f64 = args.number("min-median-spearman", "数字")?;
    if !(lambda > 0.0 && lambda.is_finite()) {
        return Err(Fault::Usage("--lambda 必须是正的有限数".to_string()));
    }
    if !min_sp.is_finite() {
        return Err(Fault::Usage(
            "--min-median-spearman 必须是有限数".to_string(),
        ));
    }
    let analysis: Value = read_json(&analysis_path)?;
    let runs = analysis
        .get("runs")
        .and_then(Value::as_array)
        .ok_or_else(|| Fault::Runtime("analysis.json 缺 runs 数组".to_string()))?;
    let seed_p90 = analysis
        .get("seed_spread")
        .and_then(|v| v.get("p90").or_else(|| v.get("seed_spread_p90")))
        .and_then(Value::as_f64)
        .ok_or_else(|| {
            Fault::Runtime(
                "analysis.json 缺 seed_spread.p90（或 seed_spread_p90）：没有测量就不补 0"
                    .to_string(),
            )
        })?;

    // 同一 (model, corpus) 的 3 个 seed 取均值；目标用 bits/char。
    struct Acc {
        gain: Vec<f64>,
    }
    let mut grouped: BTreeMap<(String, String), Acc> = BTreeMap::new();
    for r in runs {
        let model = r
            .get("model")
            .and_then(Value::as_str)
            .ok_or_else(|| Fault::Runtime("run 缺 model".to_string()))?;
        let corpus = r
            .get("corpus")
            .and_then(Value::as_str)
            .ok_or_else(|| Fault::Runtime("run 缺 corpus".to_string()))?;
        let gain = r
            .get("gain")
            .and_then(Value::as_f64)
            .ok_or_else(|| Fault::Runtime("run 缺 gain".to_string()))?;
        let e = grouped
            .entry((model.to_string(), corpus.to_string()))
            .or_insert(Acc { gain: Vec::new() });
        e.gain.push(gain);
    }

    let mut observations = Vec::new();
    let mut missing = Vec::new();
    for ((model, corpus), acc) in &grouped {
        let probe_path = probe_dir.join(format!("{model}__{corpus}.probe.json"));
        let profile_path = profile_dir.join(format!("{model}__{corpus}.profile.json"));
        if !probe_path.exists() || !profile_path.exists() {
            missing.push(format!("{model}__{corpus}"));
            continue;
        }
        let probe: ProbeArtifact = read_json(&probe_path)?;
        let profile: CorpusProfile = read_json(&profile_path)?;
        probe
            .validate()
            .map_err(|e| Fault::Runtime(format!("{} 不合格：{e}", probe_path.display())))?;
        if profile.model_id != probe.model.id
            || profile.corpus_id != probe.corpus.id
            || profile.fingerprint.trim_start_matches("sha256:")
                != probe.corpus.stream_sha256.trim_start_matches("sha256:")
        {
            return Err(Fault::Runtime(format!(
                "{} 与 {} 不是同一格",
                probe_path.display(),
                profile_path.display()
            )));
        }
        let features = FeatureVector::from_measurements(&probe, &profile)
            .map_err(|e| Fault::Runtime(format!("{} 画像缺实测统计：{e}", profile_path.display())))?;
        let gain_nll = acc.gain.iter().sum::<f64>() / acc.gain.len() as f64;
        observations.push(Observation {
            model: model.clone(),
            corpus: corpus.clone(),
            features,
            target_bpc: gain_nll * profile.split.tokens_per_char / std::f64::consts::LN_2,
        });
    }
    if !missing.is_empty() {
        return Err(Fault::Runtime(format!(
            "缺 {} 个格子的 probe/profile：{}",
            missing.len(),
            missing.join(", ")
        )));
    }
    let calibration = fit(&observations, seed_p90, &now_iso(), lambda)
        .map_err(|e| Fault::Runtime(e.to_string()))?;

    // 报告：全量拟合的逐格预测（用于展示与失败格标记；验收看 LOCO）。
    let mut cells = Vec::new();
    for o in &observations {
        let pred = predict(&calibration, &o.features).map_err(|e| Fault::Runtime(e.to_string()))?;
        cells.push(json!({
            "model": o.model,
            "corpus": o.corpus,
            "target_bpc": o.target_bpc,
            "pred_bpc": pred,
            "residual_bpc": o.target_bpc - pred,
        }));
    }
    let passed = calibration.loco.median_spearman >= min_sp;
    let report = json!({
        "schema": "atlas.calibration_report/1",
        "analysis": analysis_path.display().to_string(),
        "feature_names": FEATURE_NAMES,
        "cells": cells,
        "fit": calibration.fit,
        "loco": calibration.loco,
        "residuals": calibration.residuals,
        "seed_spread_p90_nll": seed_p90,
        "acceptance": {
            "criterion": "median per-corpus LOCO Spearman",
            "threshold": min_sp,
            "observed": calibration.loco.median_spearman,
            "passed": passed,
        }
    });
    if let Some(out) = args.flag("out") {
        write_json(Path::new(out), &calibration)?;
        eprintln!("校准写入 {out}");
    }
    if let Some(report_path) = args.flag("report") {
        write_json(Path::new(report_path), &report)?;
        eprintln!("报告写入 {report_path}");
    } else {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| Fault::Runtime(e.to_string()))?
        );
    }
    if !passed {
        return Err(Fault::Runtime(format!(
            "校准验收未通过：median LOCO Spearman {:.3} < {:.3}",
            calibration.loco.median_spearman, min_sp
        )));
    }
    Ok(())
}
