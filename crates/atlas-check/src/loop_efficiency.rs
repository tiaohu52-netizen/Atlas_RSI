//! Replay external loss contrasts, physical shape accounting and timed cache rates from receipts.
use crate::report::{violation, Rule};
#[allow(unused_imports)]
use serde_json::json;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
mod execution;
mod handoff;

const ID: &str = "loop_efficiency.replay";
const THRESHOLD: &str = "外部来源配对、实际形状、缓存耗时和导出身份的复算违例数必须为 0";
const FIX: &str = "恢复完整回执、逐例外部损失、同步耗时和真实物理张量账以复算";

pub(crate) fn rule() -> Rule {
    Rule {
        id: ID.into(),
        kind: "loop_efficiency".into(),
        threshold: THRESHOLD.into(),
        remediation: FIX.into(),
        check: |r| {
            replay(r)
                .err()
                .into_iter()
                .map(|error| violation(ID, THRESHOLD, FIX, &error))
                .collect()
        },
    }
}

fn number(v: &Value) -> Result<f64, String> {
    v.as_f64()
        .filter(|n| n.is_finite())
        .ok_or_else(|| "缺少有限实测值".into())
}
fn array(v: &Value) -> Result<&[Value], String> {
    v.as_array()
        .filter(|a| !a.is_empty())
        .map(Vec::as_slice)
        .ok_or_else(|| "缺少逐项证据".into())
}
fn word(v: &Value) -> Result<&str, String> {
    v.as_str()
        .filter(|n| !n.is_empty())
        .ok_or_else(|| "缺少模型或来源标识".into())
}
fn verify(ok: bool, reason: &str) -> Result<(), String> {
    if ok {
        Ok(())
    } else {
        Err(reason.into())
    }
}
fn same(a: f64, b: &Value) -> Result<(), String> {
    let b = number(b)?;
    verify(
        (a - b).abs() <= 1e-9 * (1. + a.abs().max(b.abs())),
        "汇总量与逐项复算不符",
    )
}

fn speed(pairs: &[Value], reference: &str, optimized: &str, report: &Value) -> Result<(), String> {
    let mut logs = 0.;
    let mut seconds = [0.; 2];
    let mut counts = [0usize; 2];
    for pair in pairs {
        let mut times = [0.; 2];
        for (i, arm) in [reference, optimized].iter().enumerate() {
            let samples = array(&pair[*arm]["decode_seconds"])?;
            for t in samples {
                let t = number(t)?;
                verify(t > 0., "解码耗时必须为正")?;
                times[i] += t;
            }
            counts[i] += samples.len();
            seconds[i] += times[i];
        }
        logs += (times[0] / times[1]).ln();
    }
    same(
        (logs / pairs.len() as f64).exp(),
        &report["geometric_decode_speedup"],
    )?;
    for (i, arm) in ["reference", "optimized"].iter().enumerate() {
        same(
            counts[i] as f64 / seconds[i],
            &report["decode_tokens_per_second"][*arm],
        )?;
    }
    verify(
        counts[0] == counts[1]
            && report["timed_decode_positions_per_arm"].as_u64() == Some(counts[0] as u64),
        "配对缓存位置数不同",
    )
}

fn loss(scores: &Value, arm: &str, gain: bool) -> Result<f64, String> {
    if gain {
        Ok(loss(scores, &format!("{arm}@1"), false)? - loss(scores, &format!("{arm}@2"), false)?)
    } else {
        number(&scores[arm]["mean_nll_nats"])
    }
}
fn audit(e: &Value, resources: &Value, require_ffn_reduction: bool) -> Result<(), String> {
    let rows = array(&e["rows"])?;
    let mut units = BTreeSet::new();
    let mut groups: BTreeMap<(&str, &str), Vec<&Value>> = BTreeMap::new();
    for r in rows {
        let p = word(&r["panel"])?;
        let g = word(&r["group"])?;
        verify(units.insert((p, word(&r["unit"])?)), "同一外部单位重复")?;
        let n = number(&r["target_tokens"])?;
        verify(n > 0., "目标为空")?;
        for score in r["scores"].as_object().ok_or("缺少具名读数")?.values() {
            same(number(&score["sum_nll_nats"])? / n, &score["mean_nll_nats"])?;
        }
        groups.entry((p, g)).or_default().push(r);
    }
    let arms = rows[0]["scores"].as_object().ok_or("缺少版本")?.len();
    let reused = match &resources["reused_score_rows"] {
        Value::Null => 0,
        v => v.as_u64().ok_or("reused_score_rows 非非负整数")?,
    };
    let verified = match &resources["baseline_verification_forwards"] {
        Value::Null => 0,
        v => v.as_u64().ok_or("baseline_verification_forwards 非非负整数")?,
    };
    let total = (rows.len() * arms) as u64;
    verify(
        reused <= total && (reused == 0 || verified > 0),
        "复用的读数缺少标准前向复核",
    )?;
    let actual = (total - reused + verified) as f64;
    same(actual, &resources["output_head_calls"])?;
    same(actual, &resources["decoder_forwards"])?;
    let contrasts = e["contrasts"]
        .as_object()
        .filter(|v| !v.is_empty())
        .ok_or("缺少配对比较")?;
    for (label, panels) in contrasts {
        let gain = label.contains(" loop gain");
        let names = label.replace(" loop gain", "");
        let (a, b) = names.split_once(" minus ").ok_or("未知配对名称")?;
        let mut macro_means: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
        for (&(p, g), items) in &groups {
            let mut sum = 0.;
            for r in items {
                sum += loss(&r["scores"], a, gain)? - loss(&r["scores"], b, gain)?;
            }
            let delta = sum / items.len() as f64;
            same(delta, &panels[p]["strata"][g]["delta_nats"])?;
            macro_means.entry(p).or_default().push(delta);
        }
        for (p, strata) in macro_means {
            same(
                strata.iter().sum::<f64>() / strata.len() as f64,
                &panels[p]["delta_nats"],
            )?;
        }
    }
    for k in ["1", "2"] {
        let old = &e["dense_ledger"][k];
        let new = &e["compact_ledger"][k];
        let removed = number(&old["resident_parameters"])? - number(&new["resident_parameters"])?;
        if require_ffn_reduction {
            verify(
                removed > 0.
                    && removed
                        == number(&old["physical_ffn_parameters"])?
                            - number(&new["physical_ffn_parameters"])?,
                "FFN 物理减参账不符",
            )?;
        }
    }
    Ok(())
}

fn replay(r: &Value) -> Result<(), String> {
    let e = &r["evidence"];
    let s = &r["resources"];
    let choice = &r["selection"];
    if r["action"] == "decode_profile" && s.get("root_forwards").is_none() {
        verify(
            s["model_forwards"].as_u64().is_some_and(|n| n > 0)
                && s["model_forwards"] == s["decoder_forwards"]
                && s["emitted_tokens"] == 0,
            "当前模型的测时前向与计数不符",
        )?;
        return handoff::profile(r);
    }
    verify(
        s["root_forwards"] == 0 && s["emitted_tokens"] == 0,
        "原始权重前向或生成计数不符",
    )?;
    if r["action"] == "weight_rows" {
        return execution::weight_rows(r);
    }
    if r["action"] == "quant_export" {
        return quant_export(r);
    }
    verify(
        number(&s["decoder_forwards"])? > 0. && number(&s["windows"])? > 0.,
        "缺少模型执行证据",
    )?;
    match word(&r["action"])? {
        "routing_kernel" => {
            let pairs = array(&e["pairs"])?;
            speed(pairs, "reference", "optimized", &e["speed"])?;
            let exact = pairs.iter().chain(std::iter::once(&e["warmup"])).all(|p| {
                p["exact_logits"] == true && p["max_logit_difference"].as_f64() == Some(0.)
            });
            let accepted = exact
                && e["router"]["equal_router_outputs"] == true
                && s["router_calls"]["accelerated"].as_u64().is_some_and(|n| n > 0)
                && s["router_calls"]["fallback"].as_u64() == Some(0)
                && e["speed"]["paired_ci"][0]
                    .as_f64()
                    .is_some_and(|lo| lo > 1.);
            verify(
                choice["accepted"].as_bool() == Some(accepted),
                "算子裁决与真实执行不符",
            )
        }
        "channel_audit" => audit(e, s, true),
        "checkpoint_reference" => {
            audit(e, s, false)?;
            handoff::full_hashes(e)
        }
        "decode_profile" => handoff::profile(r),
        "decode_graph" => execution::study(r),
        "graph_reference" => execution::reference(r),
        "execution_export" => execution::export(r),
        "cached_recurrence" => handoff::recurrence(r),
        "cached_conv" => handoff::recurrence(r),
        "weight_quant_probe" => quant_probe(r),
        "quant_adopt" => quant_adopt(r),
        "quant_deploy" => quant_deploy(r),
        "quant_deploy_arm" => quant_deploy_arm(r),
        "handoff_search" => handoff::search(r),
        "handoff_export" => handoff::export(r),
        "channel_speed" | "handoff_speed" => {
            if r["action"] == "handoff_speed" {
                handoff::timed_hashes(r)?;
            }
            let pairs = array(&e["pairs"])?;
            for (name, v) in e["contrasts"]
                .as_object()
                .filter(|v| !v.is_empty())
                .ok_or("缺少实测对照")?
            {
                let (b, a) = name.split_once(" vs ").ok_or("未知时间对照")?;
                speed(pairs, a, b, v)?;
            }
            Ok(())
        }
        "channel_search" | "readout_search" | "width_refinement" => {
            let cal: BTreeSet<_> = array(&e["calibration_units"])?
                .iter()
                .map(word)
                .collect::<Result<_, _>>()?;
            let held = array(&e["selection_units"])?;
            for row in held {
                verify(!cal.contains(word(&row["id"])?), "拟合与选择样本重叠")?;
            }
            word(&choice["recipe"]["child_digest"])?;
            let name = word(&choice["name"])?;
            let found = match &e["alternatives"] {
                Value::Array(v) => v.iter().any(|row| row["name"] == name),
                Value::Object(v) => v.contains_key(name),
                _ => false,
            };
            verify(found, "选择的程序不在已测候选中")
        }
        "channel_export" => {
            array(&e["reloaded"])?;
            verify(
                choice["verified_load"] == true
                    && word(&e["manifest"]["child_digest"])?.starts_with("sha256:")
                    && e["live_official"] == e["reloaded"],
                "重载权重或外部位置 logits 不符",
            )
        }
        other => Err(format!("未知循环效率操作 {other}")),
    }
}

#[cfg(test)]
mod tests;

fn quant_export(r: &Value) -> Result<(), String> {
    let m = &r["evidence"]["manifest"];
    verify(m["tensors"].as_u64().is_some_and(|n| n > 0), "量化张量清单为空")?;
    let bf16 = number(&m["parent_bf16_bytes"])?;
    let i8 = number(&m["sidecar_int8_bytes"])?;
    let saved = number(&m["prospective_resident_bytes_freed"])?;
    same(bf16 - i8, &m["prospective_resident_bytes_freed"])?;
    verify(saved > 0. && i8 < bf16, "sidecar 字节账不符")?;
    verify(
        (r["selection"]["sidecar_verified"] == true || r["selection"]["verified_load"] == true)
            && word(&m["destination"])?
                .rsplit('/')
                .next()
                .map(|n| !n.is_empty())
                .unwrap_or(false),
        "导出目录或装载声明不符",
    )
}

fn quant_deploy_arm(r: &Value) -> Result<(), String> {
    let e = &r["evidence"];
    let rows = array(&e["rows"])?;
    let steps = number(&r["protocol"]["decode_steps"])?;
    let warm = number(&r["protocol"]["decode_warmup"])?;
    let mut ids = BTreeSet::new();
    let arm = word(&r["arm"])?;
    verify(
        matches!(arm, "mixed" | "reference" | "bf16") && r["arm"] == r["selection"]["arm"],
        "装载测量的对照身份不符",
    )?;
    verify(
        number(&e["resident_bytes"])? > 0.
            && e["resident_bytes"] == r["baseline"]["resident_bytes"],
        "驻留字节不符",
    )?;
    for row in rows {
        verify(ids.insert(word(&row["id"])?), "重复测量的输入")?;
        number(&row["nll_nats"])?;
        let h = word(&row["logits_sha256"])?;
        verify(
            h.len() == 64 && h.bytes().all(|c| c.is_ascii_hexdigit()),
            "输出指纹不全",
        )?;
        let times = array(&row["decode_seconds"])?;
        verify(
            times.len() as f64 == steps && times.iter().all(|v| number(v).is_ok_and(|t| t > 0.)),
            "逐案计时不符",
        )?;
    }
    same(rows.len() as f64, &r["resources"]["windows"])?;
    same(
        rows.len() as f64 * (1. + warm + steps),
        &r["resources"]["decoder_forwards"],
    )
}

fn quant_deploy(r: &Value) -> Result<(), String> {
    let evidence = &r["evidence"];
    let deployment = &evidence["deployment"];
    let rows = array(&evidence["rows"])?;
    let protocol = &r["protocol"];
    let steps = protocol["decode_steps"].as_u64().ok_or("缺少计时位置数")?;
    let warm = protocol["decode_warmup"].as_u64().ok_or("缺少预热位置数")?;
    let mut ids = BTreeSet::new();
    let mut sum = 0.;
    let mut worst = f64::NEG_INFINITY;
    let mut gap: f64 = 0.;
    let full_logits = evidence.get("max_logit_abs_delta").is_some();
    for row in rows {
        verify(ids.insert(word(&row["id"])?), "重复配对的输入")?;
        let optimized = row
            .get("optimized_seconds")
            .unwrap_or(&row["mixed_seconds"]);
        for times in [&row["reference_seconds"], optimized] {
            verify(array(times)?.len() as u64 == steps, "逐案计时位置数不符")?;
        }
        for field in ["reference_logits_sha256", "mixed_logits_sha256"] {
            let h = word(&row[field])?;
            verify(
                h.len() == 64 && h.bytes().all(|c| c.is_ascii_hexdigit()),
                "输出指纹不全",
            )?;
        }
        let delta = number(&row["mixed_nll_nats"])? - number(&row["reference_nll_nats"])?;
        same(delta, &row["nll_delta"])?;
        sum += delta;
        worst = worst.max(delta);
        verify(
            row.get("max_logit_abs_delta").is_some() == full_logits,
            "逐案 logit 偏差与汇总范围不同",
        )?;
        if full_logits {
            let error = number(&row["max_logit_abs_delta"])?;
            verify(error >= 0., "logit 绝对偏差为负")?;
            gap = gap.max(error);
        }
        if let Some(mixed) = row.get("mixed_seconds") {
            verify(mixed == optimized, "混合精度计时记录不一致")?;
        }
    }
    let mean = sum / rows.len() as f64;
    same(mean, &evidence["mean_nll_delta"])?;
    same(worst, &evidence["max_case_nll_delta"])?;
    if full_logits {
        same(gap, &evidence["max_logit_abs_delta"])?;
    }
    speed(
        &pairs_of(&evidence["rows"])?,
        "reference",
        "optimized",
        &evidence["speed"],
    )?;
    same(rows.len() as f64, &r["resources"]["windows"])?;
    same(
        2. * rows.len() as f64 * (1. + warm as f64 + steps as f64),
        &r["resources"]["decoder_forwards"],
    )?;
    let resident_bf16 = number(&deployment["resident_bytes_bf16"])?;
    let resident_mixed = number(&deployment["resident_bytes_mixed"])?;
    verify(
        resident_bf16 > 0. && resident_mixed > 0.,
        "装载后的驻留字节数无效",
    )?;
    let saved = resident_bf16 - resident_mixed;
    same(saved, &deployment["realized_freed_bytes"])?;
    let quant = &deployment["quantization"];
    let active = word(&quant["status"])? == "active";
    if active {
        verify(
            quant["modules"].as_u64().is_some_and(|n| n > 0)
                && quant["verified_tensors"] == quant["modules"]
                && word(&quant["source_weight_digest"])? == word(&r["baseline"]["digest"])?
                && word(&deployment["mixed_digest"])? != word(&r["baseline"]["digest"])?,
            "量化挂载、张量数或父模型身份不符",
        )?;
    }
    let bounds = &protocol["bound"];
    let ok = mean <= number(&bounds["max_mean_nll_delta"])?
        && worst <= number(&bounds["max_case_nll_delta"])?;
    verify(
        deployment["quality_ok"].as_bool() == Some(ok)
            && r["selection"]["accepted"].as_bool() == Some(active && ok && saved > 0.),
        "量化部署裁决与逐案测量、驻留字节不符",
    )
}

fn quant_adopt(r: &Value) -> Result<(), String> {
    let e = &r["evidence"];
    let bound = &r["protocol"]["bound"];
    let max_mean = number(&bound["max_mean_nll_delta"])?;
    let max_case = number(&bound["max_case_nll_delta"])?;
    let mut accepted = Vec::new();
    for g in array(&e["groups"])? {
        let deltas: Vec<f64> = g["per_case_nll_delta"]
            .as_object()
            .ok_or("缺少逐案量化损失")?
            .values()
            .map(number)
            .collect::<Result<_, _>>()?;
        let mean = deltas.iter().sum::<f64>() / deltas.len() as f64;
        same(mean, &g["mean_nll_delta"])?;
        let worst = deltas.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        same(worst, &g["max_case_nll_delta"])?;
        speed(
            pairs_of(&g["pairs"])?.as_slice(),
            "reference",
            "optimized",
            &g["speed"],
        )?;
        let ok = mean <= max_mean && worst <= max_case;
        verify(
            g["accepted"].as_bool() == Some(ok),
            "量化采纳裁决与冻结界限不符",
        )?;
        if ok {
            accepted.push(word(&g["name"])?.to_string());
        }
    }
    accepted.sort();
    let listed = r["selection"]["accepted"]
        .as_array()
        .map(|v| {
            let mut names: Vec<String> = v
                .iter()
                .map(|x| x.as_str().unwrap_or("").to_string())
                .collect();
            names.sort();
            names
        })
        .ok_or("缺少量化采纳清单")?;
    verify(listed == accepted, "采纳清单与组裁决不符")
}

fn pairs_of(v: &Value) -> Result<Vec<Value>, String> {
    Ok(array(v)?
        .iter()
        .map(|p| {
            json!({
                "reference": {"decode_seconds": p["reference_seconds"]},
                "optimized": {"decode_seconds": p.get("optimized_seconds").unwrap_or(&p["mixed_seconds"])},
            })
        })
        .collect())
}

fn quant_probe(r: &Value) -> Result<(), String> {
    let e = &r["evidence"];
    let bound = &r["protocol"]["bound"];
    let max_mean = number(&bound["max_mean_nll_delta"])?;
    let max_case = number(&bound["max_case_nll_delta"])?;
    let max_gap = number(&bound["max_logit_abs_delta"])?;
    let mut accepted = Vec::new();
    for g in array(&e["groups"])? {
        let deltas: Vec<f64> = g["per_case_nll_delta"]
            .as_object()
            .ok_or("缺少逐案量化损失")?
            .values()
            .map(number)
            .collect::<Result<_, _>>()?;
        let mean = deltas.iter().sum::<f64>() / deltas.len() as f64;
        same(mean, &g["mean_nll_delta"])?;
        let worst = deltas.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        same(worst, &g["max_case_nll_delta"])?;
        let bf16 = number(&g["bf16_bytes"])?;
        let _i8 = number(&g["int8_bytes"])?;
        let rows = number(&g["output_rows"])?;
        same(bf16 / 2. + rows * 4., &g["int8_bytes"])?;
        let ok =
            mean <= max_mean && worst <= max_case && number(&g["max_logit_abs_delta"])? <= max_gap;
        verify(
            g["accepted"].as_bool() == Some(ok),
            "量化组裁决与冻结界限不符",
        )?;
        if ok {
            accepted.push(word(&g["name"])?.to_string());
        }
    }
    accepted.sort();
    let listed = r["selection"]["accepted"]
        .as_array()
        .map(|v| {
            let mut names: Vec<String> = v
                .iter()
                .map(|x| x.as_str().unwrap_or("").to_string())
                .collect();
            names.sort();
            names
        })
        .ok_or("缺少量化采纳清单")?;
    verify(listed == accepted, "采纳清单与组裁决不符")
}
