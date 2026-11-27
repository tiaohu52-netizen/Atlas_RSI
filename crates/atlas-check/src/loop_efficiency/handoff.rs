use super::{array, number, same, speed, verify, word};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn profile(r: &Value) -> Result<(), String> {
    let e = &r["evidence"];
    let rows = array(&e["rows"])?;
    let mut totals: BTreeMap<&str, (f64, f64)> = BTreeMap::new();
    let mut normal = 0.;
    let mut observed = 0.;
    let mut positions = 0;
    for row in rows {
        verify(row["full_logits_equal"] == true, "性能观测改变了 logits")?;
        let a = array(&row["normal"]["decode_seconds"])?;
        let b = array(&row["instrumented"]["decode_seconds"])?;
        verify(a.len() == b.len(), "计时位置不同")?;
        positions += a.len();
        for x in a {
            normal += number(x)?;
        }
        for x in b {
            observed += number(x)?;
        }
        for (k, v) in row["groups"].as_object().ok_or("缺少模块区间")? {
            let s = totals.entry(k).or_default();
            s.0 += number(&v["milliseconds"])?;
            s.1 += number(&v["calls"])?;
        }
    }
    let n = positions as f64;
    same(n, &r["resources"]["timed_positions_per_arm"])?;
    same(normal * 1000. / n, &e["normal_ms_per_token"])?;
    same(observed * 1000. / n, &e["instrumented_ms_per_token"])?;
    for (k, (ms, calls)) in totals {
        same(ms / n, &e["groups"][k]["milliseconds_per_token"])?;
        same(calls / n, &e["groups"][k]["calls_per_token"])?;
    }
    Ok(())
}

pub(super) fn recurrence(r: &Value) -> Result<(), String> {
    let e = &r["evidence"];
    let mut valid: BTreeMap<&str, bool> = BTreeMap::new();
    for row in array(&e["calibration"])? {
        let mode = word(&row["mode"])?;
        let good = row["equal_state"] == true
            && row["equal_output"] == true
            && row["exact_logits"] == true
            && row["calls"]["accelerated"].as_u64().is_some_and(|n| n > 0)
            && row["calls"]["fallback"].as_u64() == Some(0);
        if good {
            for key in ["max_output_error", "max_state_error", "max_logit_error"] {
                same(0., &row[key])?;
            }
        }
        *valid.entry(mode).or_insert(true) &= good;
    }
    let alternatives = e["alternatives"].as_object().ok_or("缺少已测算子")?;
    let mut winner = None;
    for (&name, &good) in &valid {
        verify(
            alternatives.contains_key(name) == good,
            "精度控制与进入计时的候选不符",
        )?;
        if !good {
            continue;
        }
        let pairs = array(&e["pairs"])?;
        let v = &alternatives[name];
        speed(pairs, "provider", name, &v["speed"])?;
        let exact = pairs
            .iter()
            .all(|p| p["full_logit_sha256"][name] == p["full_logit_sha256"]["provider"]);
        let accepted = exact
            && v["speed"]["paired_ci"][0]
                .as_f64()
                .is_some_and(|lo| lo > 1.);
        verify(
            v["exact_logits"] == exact && v["accepted"] == accepted,
            "递推算子采用裁决不符",
        )?;
        let ratio = number(&v["speed"]["geometric_decode_speedup"])?;
        if accepted && winner.is_none_or(|(_, best)| ratio > best) {
            winner = Some((name, ratio));
        }
    }
    let selected = winner.map(|(n, _)| n);
    verify(
        r["selection"]["accepted"] == selected.is_some()
            && r["selection"]["name"].as_str() == selected,
        "登记的最快精确递推不符",
    )
}

pub(super) fn search(r: &Value) -> Result<(), String> {
    let e = &r["evidence"];
    let held = array(&e["selection_units"])?;
    let fit: BTreeSet<_> = array(&e["calibration_units"])?
        .iter()
        .map(word)
        .collect::<Result<_, _>>()?;
    let mut groups: BTreeMap<(&str, &str), Vec<&Value>> = BTreeMap::new();
    for row in held {
        verify(!fit.contains(word(&row["id"])?), "拟合与选择重叠")?;
        groups
            .entry((word(&row["panel"])?, word(&row["group"])?))
            .or_default()
            .push(row);
    }
    let alternatives = e["alternatives"].as_object().ok_or("缺少交接程序")?;
    let chosen = word(&r["selection"]["name"])?;
    verify(
        alternatives.get(chosen) == Some(&r["selection"]["recipe"]["coefficients"]),
        "程序系数与选择不符",
    )?;
    let mut values = BTreeMap::new();
    for name in alternatives.keys() {
        let mut by_panel: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
        for (&(p, _), rows) in &groups {
            let mut sum = 0.;
            for row in rows {
                let s = &row["scores"][name];
                same(
                    number(&s["sum_nll_nats"])? / number(&row["target_tokens"])?,
                    &s["mean_nll_nats"],
                )?;
                sum += number(&s["mean_nll_nats"])?;
            }
            by_panel.entry(p).or_default().push(sum / rows.len() as f64);
        }
        let mut means = BTreeMap::new();
        for (p, x) in by_panel {
            let v = x.iter().sum::<f64>() / x.len() as f64;
            same(v, &e["selection_means"][name][p])?;
            means.insert(p, v);
        }
        values.insert(name.as_str(), means);
    }
    let parent = values.get("parent").ok_or("缺少原交接")?;
    let risk = |n: &str| {
        values[n]
            .iter()
            .map(|(p, x)| x - parent[p])
            .fold(f64::NEG_INFINITY, f64::max)
    };
    let best = values.keys().map(|n| risk(n)).fold(f64::INFINITY, f64::min);
    verify(
        (risk(chosen) - best).abs() < 1e-10 && r["selection"]["accepted"] == (risk(chosen) < 0.),
        "交接选择与配对面板损失不符",
    )?;
    if e["ordinary_only"] == false {
        verify(
            array(&e["matched_logits"])?
                .iter()
                .all(|v| v["exact"] == true && v["max_logit_error"].as_f64() == Some(0.)),
            "复用后缀与标准前向不符",
        )?;
    }
    Ok(())
}

pub(super) fn export(r: &Value) -> Result<(), String> {
    let e = &r["evidence"];
    let m = &e["manifest"];
    verify(
        r["selection"]["verified_load"] == true && e["live_official"] == e["reloaded"],
        "写盘后的完整 logits 不符",
    )?;
    let first = |v: &Value| -> Result<Vec<Value>, String> {
        Ok(array(v)?
            .iter()
            .filter(|x| x["loop_count"] == 1)
            .cloned()
            .collect())
    };
    let original = first(&e["parent"])?;
    verify(
        !original.is_empty() && original == first(&e["reloaded"])?,
        "单遍完整分布被改动",
    )?;
    let added = number(&m["added_values"])?;
    let removed = m
        .get("removed_values")
        .map(number)
        .transpose()?
        .unwrap_or(0.);
    same(
        number(&m["parent_parameters"])? - removed + added,
        &m["child_parameters"],
    )?;
    if m["specialization"] == "carry" {
        verify(
            added == 0.
                && (removed > 0. || m["child_digest"] == m["parent_digest"])
                && m["child_function_digest"] != m["parent_function_digest"],
            "直接传递应复用相同权重并具有独立程序身份",
        )?;
    }
    Ok(())
}

pub(super) fn timed_hashes(report: &Value) -> Result<(), String> {
    let e = &report["evidence"];
    let pairs = array(&e["pairs"])?;
    let accelerated = !report["selection"]["recurrence"].is_null();
    for row in pairs {
        let hashes = row["full_logit_sha256"]
            .as_object()
            .ok_or("缺少缓存解码摘要")?;
        let order = array(&row["order"])?;
        let arms = order.iter().map(word).collect::<Result<BTreeSet<_>, _>>()?;
        verify(
            arms.len() == order.len() && arms == hashes.keys().map(String::as_str).collect(),
            "计时次序与实测算子不符",
        )?;
        for name in &arms {
            let digest = word(&hashes[*name])?;
            verify(
                digest.len() == 64
                    && digest.bytes().all(|c| c.is_ascii_hexdigit())
                    && row[*name].is_object(),
                "缓存 logits 缺失",
            )?;
        }
        for (a, b, enabled) in [
            ("parent", "parent_fast", accelerated),
            ("handoff", "handoff_fast", accelerated),
            (
                "parent_one",
                "child_one",
                report["protocol"]["include_single_pass"] == true,
            ),
        ] {
            if enabled {
                verify(
                    arms.contains(a) && arms.contains(b) && hashes[a] == hashes[b],
                    "等价执行的全词表摘要不同",
                )?;
            }
        }
    }
    if accelerated {
        for key in ["parent_fast", "handoff_fast"] {
            let control = &e["child_kernel_control"][key];
            verify(
                control["equal_state"] == true
                    && control["equal_output"] == true
                    && control["calls"]["accelerated"]
                        .as_u64()
                        .is_some_and(|n| n > 0),
                "加速分支缺少完整递推状态对照",
            )?;
        }
    }
    Ok(())
}

pub(super) fn full_hashes(e: &Value) -> Result<(), String> {
    if let Some(agreements) = e["full_logit_agreement"].as_array() {
        let rows = array(&e["rows"])?;
        for v in agreements {
            let a = word(&v["arms"][0])?;
            let b = word(&v["arms"][1])?;
            let mut n = 0usize;
            let mut count = 0.;
            for row in rows {
                let x = &row["full_logits"][a];
                let y = &row["full_logits"][b];
                verify(
                    word(&x["sha256"])?.len() == 64 && word(&y["sha256"])?.len() == 64,
                    "缺少完整词表摘要",
                )?;
                if x == y {
                    n += 1;
                }
                count += number(&row["target_tokens"])?;
            }
            same(n as f64, &v["exact_units"])?;
            same(rows.len() as f64, &v["units"])?;
            same(count, &v["target_positions"])?;
            verify(
                v["all_equal"] == (n == rows.len()),
                "逐源完整分布一致数不符",
            )?;
        }
    }
    Ok(())
}
