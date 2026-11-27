use super::{array, number, same, speed, verify, word};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

fn sha(v: &Value) -> bool {
    v.as_str()
        .is_some_and(|s| s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit()))
}

pub(super) fn weight_rows(r: &Value) -> Result<(), String> {
    let e = &r["evidence"];
    let tables = e["tensors"].as_object().ok_or("缺少矩阵载荷清单")?;
    let mut total = [0u64; 4];
    for v in tables.values() {
        let integer = |x: &Value| x.as_u64().ok_or_else(|| "矩阵尺寸或索引无效".to_owned());
        let (rows, width) = (integer(&v["shape"][0])?, integer(&v["shape"][1])?);
        let row_bytes = integer(&v["row_bytes"])?;
        verify(
            rows > 0
                && width > 0
                && row_bytes >= width
                && row_bytes % width == 0
                && rows.checked_mul(row_bytes) == v["storage_bytes"].as_u64()
                && sha(&v["payload_sha256"]),
            "矩阵储存信息不符",
        )?;
        let mut targets = BTreeSet::new();
        for x in v["positive_zero_bit_rows"].as_array().ok_or("缺零行清单")? {
            let i = integer(x)?;
            verify(i < rows && targets.insert(i), "零行重复或越界")?;
        }
        let mut originals = BTreeSet::new();
        for pair in v["equal_nonzero_rows"].as_array().ok_or("缺相同行清单")? {
            let i = integer(&pair[0])?;
            let j = integer(&pair[1])?;
            verify(
                pair.as_array().is_some_and(|a| a.len() == 2)
                    && j < i
                    && i < rows
                    && targets.insert(i),
                "共享行索引无效",
            )?;
            originals.insert(j);
        }
        verify(originals.is_disjoint(&targets), "共享行需要唯一的保留源行")?;
        let n = targets.len() as u64;
        verify(
            n.checked_mul(width) == v["shareable_values"].as_u64()
                && n.checked_mul(row_bytes) == v["shareable_payload_bytes"].as_u64(),
            "逐矩阵共享量不符",
        )?;
        for (k, val) in [
            rows,
            integer(&v["storage_bytes"])?,
            integer(&v["shareable_values"])?,
            integer(&v["shareable_payload_bytes"])?,
        ]
        .into_iter()
        .enumerate()
        {
            total[k] = total[k].checked_add(val).ok_or("矩阵总数溢出")?;
        }
    }
    let s = &r["resources"];
    verify(
        !tables.is_empty()
            && s["decoder_forwards"] == 0
            && s["output_head_calls"] == 0
            && s["matrices"] == tables.len() as u64
            && s["matrix_rows"] == total[0]
            && s["matrix_storage_bytes"] == total[1]
            && r["selection"]["shareable_values"] == total[2]
            && r["selection"]["shareable_payload_bytes"] == total[3]
            && r["selection"]["actual_parameters_removed"] == 0,
        "离线矩阵测量或总账不符",
    )
}

fn witness(v: &Value) -> Result<(), String> {
    verify(
        sha(&v["full_logits_sha256"])
            && v["shape"][0].as_u64().is_some_and(|x| x > 0)
            && v["shape"][1].as_u64().is_some_and(|x| x > 0),
        "缺少逐位置完整输出摘要",
    )?;
    for state in array(&v["cache_states"])? {
        verify(
            sha(&state["sha256"]) && state["virtual_layers"].as_u64().is_some_and(|x| x > 0),
            "缺少虚拟层缓存证据",
        )?;
        let bytes = state["bytes"].as_object().ok_or("缺少缓存字节账")?;
        let tensors = state["tensors"].as_object().ok_or("缺少缓存张量账")?;
        verify(
            !bytes.is_empty()
                && bytes.keys().eq(tensors.keys())
                && bytes.iter().all(|(k, v)| {
                    v.as_u64().is_some_and(|n| n > 0) && tensors[k].as_u64().is_some_and(|n| n > 0)
                }),
            "缓存字节和张量数不符",
        )?;
    }
    Ok(())
}

pub(super) fn study(r: &Value) -> Result<(), String> {
    let e = &r["evidence"];
    let rows = array(&e["pairs"])?;
    let independent = !r["provenance"]["selected_report"].is_null();
    let all_arms = e["arm_groups"].as_object().ok_or("缺少执行组合")?;
    let mut units = BTreeSet::from([word(&e["primer"]["unit"])?]);
    let mut strata = BTreeMap::new();
    for row in rows {
        verify(units.insert(word(&row["unit"])?), "计时来源重复")?;
        *strata
            .entry((word(&row["panel"])?, word(&row["group"])?))
            .or_insert(0usize) += 1;
        let order = array(&row["order"])?;
        let names = order.iter().map(word).collect::<Result<BTreeSet<_>, _>>()?;
        verify(
            order.len() == names.len() && names == all_arms.keys().map(String::as_str).collect(),
            "执行组合与计时次序不符",
        )?;
        for key in &names {
            witness(&row["witnesses"][*key])?;
            same(
                1. + number(&r["protocol"]["decode_warmup"])?
                    + number(&r["protocol"]["decode_steps"])?,
                &row["witnesses"][*key]["shape"][0],
            )?;
            same(
                array(&row[*key]["decode_seconds"])?.len() as f64,
                &r["protocol"]["decode_steps"],
            )?;
        }
    }
    let mut extra_exact = true;
    let requested: BTreeSet<_> = r["protocol"]["compare_loop_counts"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|v| v.as_u64().map(|n| n.to_string()).ok_or("非法额外循环数"))
        .collect::<Result<_, _>>()?;
    verify(
        requested
            == e["additional_loop_counts"]
                .as_object()
                .ok_or("缺少遍数比较")?
                .keys()
                .cloned()
                .collect(),
        "额外遍数与冻结协议不符",
    )?;
    for (count, measured) in e["additional_loop_counts"]
        .as_object()
        .ok_or("缺少额外遍数状态")?
    {
        let a = format!("normal@{count}");
        let b = format!("selected@{count}");
        let actual = rows
            .iter()
            .all(|v| v["witnesses"].get(&a).is_some() && v["witnesses"][&a] == v["witnesses"][&b]);
        verify(*measured == actual, "其他循环次数的缓存或输出不匹配")?;
        extra_exact &= actual;
    }
    for (key, report) in e["additional_timings"]
        .as_object()
        .ok_or("缺少遍数耗时对照")?
    {
        let (b, a) = key.split_once(" vs ").ok_or("未知速度比较")?;
        speed(rows, a, b, report)?;
    }
    let mut accepted = BTreeMap::new();
    let min = number(&r["protocol"]["minimum_speedup"])?;
    let samples = strata.values().all(|v| *v >= 2);
    for (name, a) in e["alternatives"].as_object().ok_or("缺少执行候选")? {
        let s = &a["speed"];
        speed(rows, "normal", name, s)?;
        let exact = rows
            .iter()
            .all(|v| v["witnesses"]["normal"] == v["witnesses"][name])
            && (!independent
                || (extra_exact
                    && e["primer"]["witnesses"]["normal"] == e["primer"]["witnesses"]["all"]));
        let ran = rows
            .iter()
            .all(|v| v["replayed"][name].as_u64().is_some_and(|n| n > 0));
        let ratio = number(&s["geometric_decode_speedup"])?;
        let bound = if samples {
            let lo = number(&s["paired_ci"][0])?;
            let hi = number(&s["paired_ci"][1])?;
            verify(lo > 0. && hi >= lo, "配对区间无效")?;
            Some(lo)
        } else {
            verify(s["paired_ci"].is_null(), "每层一条来源不能确定抽样区间")?;
            (!independent).then_some(ratio)
        };
        let ok = exact && ran && bound.is_some_and(|v| v > min);
        verify(
            a["accepted"] == ok && a["exact"] == exact && a["replayed"] == ran,
            "执行候选裁决不符",
        )?;
        if ok {
            accepted.insert(name.as_str(), ratio);
        }
    }
    let chosen = r["selection"]["name"].as_str();
    verify(
        r["selection"]["accepted"] == !accepted.is_empty()
            && chosen.is_some() == !accepted.is_empty(),
        "采用的执行程序不符",
    )?;
    if let Some(name) = chosen {
        let best = accepted.values().copied().fold(f64::NEG_INFINITY, f64::max);
        verify(
            accepted.get(name) == Some(&best),
            "采用项未取得最佳实测速率",
        )?;
        let recipe = &r["selection"]["recipe"];
        let groups = array(&recipe["groups"])?
            .iter()
            .map(word)
            .collect::<Result<BTreeSet<_>, _>>()?;
        verify(
            groups
                == array(&e["arm_groups"][name])?
                    .iter()
                    .map(word)
                    .collect::<Result<BTreeSet<_>, _>>()?,
            "采用的模块族不符",
        )?;
        for path in array(&recipe["regions"])? {
            let n = word(path)?;
            let region = &e["regions"][n];
            verify(
                sha(&recipe["module_sources"][n])
                    && region["calls"]["replays"].as_u64().is_some_and(|v| v > 0)
                    && groups.contains(word(&region["family"])?)
                    && region["unavailable"].is_null(),
                "采用的物理模块未经实际重放",
            )?;
        }
    }
    same(rows.len() as f64, &r["resources"]["windows"])
}

pub(super) fn reference(r: &Value) -> Result<(), String> {
    let e = &r["evidence"];
    let rows = array(&e["rows"])?;
    let mut total = 0u64;
    let mut exact = true;
    let mut groups: BTreeMap<(&str, &str), Vec<f64>> = BTreeMap::new();
    for row in rows {
        let n = row["target_tokens"]
            .as_u64()
            .filter(|v| *v > 0)
            .ok_or("缺少目标 token")?;
        total += n;
        for name in ["normal", "comparison", "selected"] {
            let s = &row["scores"][name];
            let w = &row["witnesses"][name];
            witness(w)?;
            let losses = array(&s["position_nll_nats"])?;
            verify(
                losses.len() as u64 == n && w["shape"][0] == n,
                "完整参考目标位置数不符",
            )?;
            let mut sum = 0.;
            for v in losses {
                sum += number(v)?;
            }
            same(sum, &s["sum_nll_nats"])?;
            same(sum / n as f64, &s["mean_nll_nats"])?;
            same(
                number(&row["prefix_tokens"])? + n as f64 - 1.,
                &w["cache_length"],
            )?;
        }
        exact &= row["witnesses"]["normal"] == row["witnesses"]["selected"]
            && row["scores"]["normal"] == row["scores"]["selected"];
        groups
            .entry((word(&row["panel"])?, word(&row["group"])?))
            .or_default()
            .push(
                number(&row["scores"]["selected"]["mean_nll_nats"])?
                    - number(&row["scores"]["comparison"]["mean_nll_nats"])?,
            );
    }
    let mut panels: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    for ((p, g), v) in groups {
        let d = v.iter().sum::<f64>() / v.len() as f64;
        same(d, &e["loop_contrast"][p]["strata"][g]["delta_nats"])?;
        panels.entry(p).or_default().push(d);
    }
    for (p, v) in panels {
        same(
            v.iter().sum::<f64>() / v.len() as f64,
            &e["loop_contrast"][p]["delta_nats"],
        )?;
    }
    same(total as f64, &r["resources"]["target_positions"])?;
    same((3 * total) as f64, &r["resources"]["decoder_forwards"])?;
    same((3 * total) as f64, &r["resources"]["output_head_calls"])?;
    verify(
        e["complete_distributions_equal"] == exact
            && r["selection"]["accepted"]
                == (exact && e["graph_calls"]["replays"].as_u64().is_some_and(|n| n > 0)),
        "完整概率和缓存裁决不符",
    )
}

pub(super) fn export(r: &Value) -> Result<(), String> {
    let e = &r["evidence"];
    let m = &e["manifest"];
    let recipe = &r["selection"]["recipe"];
    let implementation = word(&recipe["implementation"])?;
    let before = array(&e["parent"])?;
    for w in before {
        witness(w)?;
    }
    verify(
        e["parent"] == e["reloaded"]
            && m["added_parameters"] == 0
            && r["selection"]["verified_load"] == true
            && m["weight_digest"] == r["baseline"]["digest"]
            && m["program_id"] == r["baseline"]["program_id"]
            && e["parent_load"]["parameters"] == m["resident_parameters"]
            && e["child_load"]["parameters"] == m["resident_parameters"]
            && e["parent_load"]["weight_bytes"] == m["resident_parameter_bytes"]
            && e["child_load"]["weight_bytes"] == m["resident_parameter_bytes"]
            && m["certified_by"]["recipe"] == *recipe
            && e["child_load"]["profile"]["operators"][implementation]["calls"]["replays"]
                .as_u64()
                .is_some_and(|v| v > 0),
        "常规加载、实际张量、缓存或执行程序不符",
    )
}
