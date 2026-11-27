use super::*;
use atlas_core::dynamics::TokenLogit;

fn property(s: &mut Scene, x: i32, y: i32, w: i32, key: &str, val: impl Into<String>) {
    s.text(Rect::new(x, y, 75, 21), key, Face::Body, 12, LABEL);
    s.right_text(Rect::new(x + 73, y, w - 73, 21), val, Face::Mono, 12, WHITE);
}

pub(super) fn render(s: &mut Scene, r: Rect, state: &ViewState, v: &View<'_>) {
    s.panel(r);
    let x = r.x + 16;
    let w = r.w - 32;
    s.text(
        Rect::new(x, r.y + 10, w, 26),
        "帧详情",
        Face::Strong,
        18,
        WHITE,
    );
    let Some(frame) = v.selected() else {
        s.text(
            Rect::new(x, r.y + 49, w, 28),
            "尚无可查看的观测帧",
            Face::Body,
            13,
            LABEL,
        );
        s.text(
            Rect::new(x, r.y + 79, w, 40),
            "启动 atlas workspace 并连接一个会话；或用 atlas agent narrate 提交一张转述卡。",
            Face::Body,
            12,
            LABEL,
        );
        return;
    };
    let accent = tracks::action_color(frame);
    s.dot(x, r.y + 55, 8, accent);
    s.text(
        Rect::new(x + 15, r.y + 42, w / 2, 32),
        kind(&frame.action),
        Face::Strong,
        17,
        accent,
    );
    s.right_text(
        Rect::new(x + w / 2, r.y + 45, w / 2, 26),
        format!("#{}", frame.seq),
        Face::Mono,
        16,
        WHITE,
    );
    let secs = frame.time_ms / 1000;
    let time = format!(
        "{:02}:{:02}:{:02}.{:03}",
        secs / 3600 % 24,
        secs / 60 % 60,
        secs % 60,
        frame.time_ms % 1000
    );
    let mut y = r.y + 82;
    let limit = r.bottom() - 40;
    if let Some(trial) = &frame.cooperation {
        let mut fields = vec![
            ("模型修订", frame.revision.to_string()),
            ("token 位置", frame.position.to_string()),
        ];
        if let Some(arm) = study::selected(state, trial) {
            fields.extend([
                ("候选", arm.id.clone()),
                (
                    "验证",
                    (if arm.eligible { "通过" } else { "未通过" }).into(),
                ),
                ("目标增益", study::number(arm.gain)),
                ("总体回退", study::number(arm.global_regression)),
                ("最坏组回退", study::number(arm.worst_group_regression)),
                ("最坏保留项", study::number(arm.worst_retention)),
            ]);
            if let Some(reason) = &arm.reason {
                fields.push(("判定依据", reason.clone()));
            }
            if let Some(pair) = trial.interactions.iter().find(|pair| pair.joint == arm.id) {
                fields.push(("交互绝对均值", study::number(pair.mean_abs_nats)));
            }
            if let Some(original) = trial.original.iter().find(|original| original.id == arm.id) {
                if let Some(revision) = trial.origin_revision {
                    fields.push(("起始修订", revision.to_string()));
                }
                fields.push(("累计总体回退", study::number(original.global_regression)));
                fields.push(("累计最坏保留", study::number(original.worst_retention)));
            }
        }
        if let Some(audit) = &trial.audit {
            fields.extend([
                ("留出候选", audit.id.clone()),
                (
                    "留出审计",
                    (if audit.eligible {
                        "通过"
                    } else {
                        "未通过"
                    })
                    .into(),
                ),
                ("留出增益", study::number(audit.gain)),
                ("留出最坏保留", study::number(audit.worst_retention)),
            ]);
        }
        fields.extend([
            ("前向次数", trial.forwards.to_string()),
            ("反向次数", trial.backwards.to_string()),
        ]);
        for (key, val) in fields {
            if y + 20 > limit {
                break;
            }
            property(s, x, y, w, key, val);
            y += 22;
        }
    }
    if let Some(id) = frame
        .adopted_proposal
        .as_ref()
        .or(frame.restored_proposal.as_ref())
    {
        let short = id.strip_prefix("sha256:").unwrap_or(id);
        property(
            s,
            x,
            y,
            w,
            "提案摘要",
            short.chars().take(16).collect::<String>(),
        );
        y += 24;
    }
    if let Some(id) = &frame.restored_patch {
        property(
            s,
            x,
            y,
            w,
            "恢复补丁",
            id.trim_start_matches("sha256:")
                .chars()
                .take(16)
                .collect::<String>(),
        );
        y += 24;
    }
    if matches!(frame.action.as_str(), "adopt" | "restore") {
        if let Some(chain) = &frame.weight_chain {
            property(
                s,
                x,
                y,
                w,
                "写后权重链",
                chain
                    .trim_start_matches("sha256:")
                    .chars()
                    .take(16)
                    .collect::<String>(),
            );
            y += 24;
        }
    }
    // An edit is identified by the actual target. Keep that evidence above secondary timing
    // metadata so a compact window still shows what changed.
    if !frame.edits.is_empty()
        && (r.w > 310 || !matches!(frame.action.as_str(), "adopt" | "restore"))
    {
        for edit in &frame.edits {
            if y + 38 > limit {
                break;
            }
            s.text(
                Rect::new(x, y, w, 19),
                format!("参数写入  ·  {}", edit.op),
                Face::Strong,
                12,
                AMBER,
            );
            y += 21;
            for line in path_lines(&edit.parameter, (w / 7).max(8) as usize) {
                if y + 18 > limit {
                    break;
                }
                s.text(Rect::new(x, y, w, 18), line, Face::Mono, 12, WHITE);
                y += 18;
            }
        }
        y += 5;
    }
    let mut rows = vec![("时间 / UTC", time)];
    if frame.cooperation.is_none() {
        rows.extend([
            ("token 位置", frame.position.to_string()),
            ("模型修订", frame.revision.to_string()),
        ]);
    }
    if let Some(token) = frame.token {
        rows.push(("token ID", token.to_string()));
    }
    if let Some(loss) = frame.reference_nll_nats {
        rows.push(("目标 NLL", format!("{loss:.4} nat")));
    }
    if let Some(n) = frame
        .execution_counters
        .values()
        .filter_map(|v| v.get("replays").copied())
        .reduce(u64::saturating_add)
    {
        rows.push(("累计图重放", format!("{n} 次")));
    }
    if let Some(program) = &frame.execution_program_id {
        rows.push((
            "交接程序",
            program
                .trim_start_matches("sha256:")
                .chars()
                .take(16)
                .collect(),
        ));
    } else if frame.action == "handoff" {
        rows.push(("交接程序", "原模型交接".into()));
    }
    if let Some(forward) = frame.forward.as_deref() {
        rows.push((
            "前向",
            if forward == "decode" {
                "KV decode"
            } else {
                forward
            }
            .to_owned(),
        ));
    }
    if let Some(elapsed) = frame.elapsed_ms {
        rows.push(("本次耗时", format!("{} ms", value(elapsed))));
    }
    if let Some(length) = frame.prompt_length {
        rows.push(("提示长度", length.to_string()));
    }
    if let Some(digest) = &frame.base_model_digest {
        rows.push(("基座摘要", digest.clone()));
    }
    if !frame.source.is_empty() {
        rows.push(("来源", frame.source.clone()));
    }
    for (key, val) in rows {
        if y + 20 > limit {
            break;
        }
        property(s, x, y, w, key, val);
        y += 23;
    }
    if let Some(layer) = &state.selected_layer {
        if y + 47 < limit {
            s.line(x, y + 4, x + w, y + 4, EDGE, 1);
            s.text(Rect::new(x, y + 10, w, 19), layer, Face::Mono, 12, MINT);
            if let Some(reading) = frame.layers.iter().find(|l| &l.name == layer) {
                property(s, x, y + 30, w, "层 RMS", value(reading.rms));
            } else {
                s.text(
                    Rect::new(x, y + 30, w, 20),
                    "本帧缺少该层读数",
                    Face::Body,
                    12,
                    LABEL,
                );
            }
            y += 57;
        }
    }
    if let Some(note) = &frame.layer_note {
        if y + 22 < limit {
            s.text(Rect::new(x, y, w, 20), note, Face::Body, 12, AMBER);
            y += 23;
        }
    }
    if let Some(mech) = &frame.mechanism {
        if y + 48 < limit {
            s.line(x, y + 4, x + w, y + 4, EDGE, 1);
            let badge_color = match mech.status.as_str() {
                "certified" | "ready" => MINT,
                "refuted" | "rejected" => AMBER,
                _ => BLUE,
            };
            s.text(
                Rect::new(x, y + 11, w, 20),
                format!("{} · {} · {}", mech.probe_kind, mech.precision, mech.status),
                Face::Strong,
                13,
                badge_color,
            );
            y += 33;
            if let Some(margin) = mech.margin_to_flip {
                if y + 20 < limit {
                    property(s, x, y, w, "翻转余量", study::number(margin));
                    y += 22;
                }
            }
            if let (Some(lo), Some(hi)) = (mech.interval_lower, mech.interval_upper) {
                if y + 20 < limit {
                    property(
                        s,
                        x,
                        y,
                        w,
                        "包络区间",
                        format!("[{}, {}]", study::number(lo), study::number(hi)),
                    );
                    y += 22;
                }
            }
            if !mech.dominant_axes.is_empty() && y + 20 < limit {
                property(s, x, y, w, "主导特征", mech.dominant_axes.join(", "));
                y += 22;
            }
            if let Some(ce) = &mech.counterexample {
                if y + 20 < limit {
                    s.text(Rect::new(x, y, w, 20), format!("反例: {ce}"), Face::Mono, 12, AMBER);
                    y += 22;
                }
            }
        }
    }
    if let Some(narr) = &frame.narration {
        if y + 48 < limit {
            s.line(x, y + 4, x + w, y + 4, EDGE, 1);
            let badge_color = match narr.status {
                atlas_core::dynamics::NarrationStatus::Certified
                | atlas_core::dynamics::NarrationStatus::Observed => MINT,
                atlas_core::dynamics::NarrationStatus::NeedsBackend
                | atlas_core::dynamics::NarrationStatus::Undetermined => AMBER,
                atlas_core::dynamics::NarrationStatus::Refuted
                | atlas_core::dynamics::NarrationStatus::Rejected => RED,
                atlas_core::dynamics::NarrationStatus::Proposed => BLUE,
            };
            s.text(
                Rect::new(x, y + 11, w, 20),
                format!(
                    "转述 · {} · {} · {}",
                    narr.precision.as_str(),
                    narr.status.as_str(),
                    if narr.verified { "已验证" } else { "未验证" }
                ),
                Face::Strong,
                13,
                badge_color,
            );
            y += 33;
            if y + 20 < limit {
                s.text(Rect::new(x, y, w, 20), narr.title.as_str(), Face::Strong, 13, WHITE);
                y += 22;
            }
            if !narr.conditions.is_empty() && y + 20 < limit {
                let conditions = narr
                    .conditions
                    .iter()
                    .map(|(key, value)| format!("{key}={value}"))
                    .collect::<Vec<_>>()
                    .join(" · ");
                s.text(
                    Rect::new(x, y, w, 20),
                    format!("条件 {conditions}"),
                    Face::Mono,
                    11,
                    LABEL,
                );
                y += 18;
            }
            let lines = wrapped_lines(&narr.body, 46);
            for (index, line) in lines.iter().enumerate() {
                if y + 20 >= limit {
                    if index < lines.len() && y < limit {
                        s.text(Rect::new(x, y, w, 20), "…", Face::Body, 12, LABEL);
                    }
                    break;
                }
                s.text(Rect::new(x, y, w, 20), line, Face::Body, 12, LABEL);
                y += 20;
            }
            if let Some(next) = &narr.next {
                if y + 20 < limit {
                    s.text(Rect::new(x, y, w, 20), format!("下一步: {next}"), Face::Body, 12, MINT);
                    y += 22;
                }
            }
            if y + 20 < limit {
                s.text(
                    Rect::new(x, y, w, 20),
                    format!("证据 {}", narr.evidence_digest),
                    Face::Mono,
                    11,
                    LABEL,
                );
                y += 20;
            }
        }
    }
    if y + 48 < limit && matches!(frame.action.as_str(), "step" | "reference") {
        s.line(x, y + 4, x + w, y + 4, EDGE, 1);
        s.text(
            Rect::new(x, y + 13, w, 20),
            "最高 logits",
            Face::Strong,
            14,
            WHITE,
        );
        y += 42;
        if frame.top_logits.is_empty() {
            s.text(Rect::new(x, y, w, 21), "该步未记录", Face::Body, 12, LABEL);
        } else {
            logits(s, Rect::new(x, y, w, limit - y), &frame.top_logits);
        }
    }
    let copy = Rect::new(x, r.bottom() - 32, w.min(148), 25);
    s.text(copy, "复制此帧   Ctrl+C", Face::Body, 12, MINT);
    s.hits.push((copy, Action::Copy));
}

/// 按显示宽度折行：宽字符占两列，避免中文长句被裁掉。
fn char_width(ch: char) -> usize {
    let code = ch as u32;
    if (0x1100..=0x115f).contains(&code)
        || (0x2e80..=0x9fff).contains(&code)
        || (0xac00..=0xd7a3).contains(&code)
        || (0xf900..=0xfaff).contains(&code)
        || (0xff00..=0xff60).contains(&code)
        || (0xffe0..=0xffe6).contains(&code)
    {
        2
    } else {
        1
    }
}

fn wrapped_lines(text: &str, width: usize) -> Vec<String> {
    let mut lines = Vec::new();
    for paragraph in text.split('\n') {
        let mut line = String::new();
        let mut used = 0;
        for ch in paragraph.chars() {
            let columns = char_width(ch);
            if used + columns > width && !line.is_empty() {
                lines.push(std::mem::take(&mut line));
                used = 0;
            }
            line.push(ch);
            used += columns;
        }
        lines.push(line);
    }
    lines
}

fn path_lines(path: &str, limit: usize) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut tail = path;
    while !tail.is_empty() {
        let mut width = 0;
        let mut split = tail.len();
        let mut component = None;
        for (index, ch) in tail.char_indices() {
            width += if ch.is_ascii() { 1 } else { 2 };
            if width > limit {
                split = component.unwrap_or(index);
                break;
            }
            if matches!(ch, '.' | '/') {
                component = Some(index + ch.len_utf8());
            }
        }
        let (line, rest) = tail.split_at(split);
        lines.push(line);
        tail = rest;
    }
    lines
}

fn logits(s: &mut Scene, r: Rect, values: &[TokenLogit]) {
    let rows = (r.h / 22).max(0) as usize;
    let extent = values
        .iter()
        .map(|v| v.logit.abs())
        .filter(|n| n.is_finite())
        .fold(0.0, f64::max);
    let signed = values.iter().any(|v| v.logit < 0.0);
    let left = r.x + 48;
    let right = r.right() - 64;
    let origin = if signed { (left + right) / 2 } else { left };
    let span = if signed {
        (right - left) / 2
    } else {
        right - left
    };
    for (i, v) in values.iter().take(rows).enumerate() {
        let y = r.y + i as i32 * 22;
        s.text(
            Rect::new(r.x, y, 47, 19),
            v.token.to_string(),
            Face::Mono,
            12,
            LABEL,
        );
        s.fill(Rect::new(origin, y + 5, 1, 10), EDGE);
        if extent > 0.0 && v.logit.is_finite() {
            let end = origin + (v.logit / extent * span as f64) as i32;
            s.fill(
                Rect::new(end.min(origin), y + 8, (end - origin).abs(), 4),
                BLUE,
            );
        }
        s.right_text(
            Rect::new(right + 3, y, 61, 19),
            value(v.logit),
            Face::Mono,
            12,
            WHITE,
        );
    }
}
