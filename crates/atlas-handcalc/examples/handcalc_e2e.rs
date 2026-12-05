//! Real end-to-end run of the hand-calc loop channel.
//!
//! Run it with ATLAS_WORK set to a writable directory outside the release tree:
//!
//!     ATLAS_WORK=/path/to/work cargo run -p atlas-handcalc --example handcalc_e2e
//!
//! It opens a loop, follows the named edges with hand-written evidence files,
//! closes the loop, recomputes it independently, then copies the directory,
//! tampers one byte and shows that the recomputation fails.

use atlas_handcalc::{
    check, close, next, open, step, HandcalcBudget, HandcalcClaim, HandcalcCondition,
    HandcalcEvidence, HandcalcOpenRequest, HandcalcProducer, HandcalcRequest,
    HandcalcRequiredEvidence, HandcalcStore, HandcalcSubject, SCHEMA_HANDCALC_EVIDENCE,
    SCHEMA_HANDCALC_OPEN_REQUEST, SCHEMA_HANDCALC_REQUEST,
};
use serde_json::json;
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

fn main() {
    if let Err(message) = run() {
        eprintln!("[端到端失败] {message}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let store = HandcalcStore::from_env().map_err(|error| error.to_string())?;
    println!("ATLAS_WORK = {}", store.work_root().display());

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| format!("取系统时间失败（时钟早于 Unix 纪元）：{error}"))?
        .as_secs();
    let loop_id = format!("e2e-{stamp}");

    let request = HandcalcOpenRequest {
        schema: SCHEMA_HANDCALC_OPEN_REQUEST.into(),
        id: loop_id.clone(),
        created_at: "2026-01-01T00:00:00Z".into(),
        title: Some("端到端演示".into()),
        claim: HandcalcClaim {
            subject_id: "subject-latency".into(),
            proposition_kind: "performance_claim".into(),
            statement: "批大小翻倍时推理延迟线性增长".into(),
            candidate_digest: None,
        },
        budget: HandcalcBudget {
            max_steps: 8,
            max_revisions: 2,
            used_steps: 0,
            used_revisions: 0,
        },
        required_evidence: Some(HandcalcRequiredEvidence {
            observation_kinds: vec!["latency".into(), "throughput".into()],
            comparison_relations: Vec::new(),
            counterfactual_required: false,
            negative_cases_required: false,
            independent_verifier_required: false,
        }),
        ledger: None,
        atlas_routes: Default::default(),
        meta: Default::default(),
    };
    let manifest = open(&store, request).map_err(|error| error.to_string())?;
    println!("[1] 已开 loop {}（状态 {}）", manifest.id, manifest.status);

    let mut index = 2;
    loop {
        let result = next(&store, &loop_id).map_err(|error| error.to_string())?;
        let Some(edge) = result.edge.clone() else {
            println!("[{index}] 没有待补的边了；closable = {}", result.closable);
            break;
        };
        println!("[{index}] 下一条缺失边：{} {}", edge.kind, edge.key);
        println!("{}", edge.instruction);

        // 手写一份证据文件：外部 agent 做的事，不是库替它做。
        let evidence = HandcalcEvidence {
            schema: SCHEMA_HANDCALC_EVIDENCE.into(),
            loop_id: loop_id.clone(),
            obligation_id: edge.obligation_id.clone(),
            edge_kind: edge.kind.clone(),
            key: edge.key.clone(),
            producer: HandcalcProducer {
                kind: "external".into(),
                name: "hand-written-by-an-external-agent".into(),
                method: "手工计时 100 次取中位数".into(),
                at: "2026-01-02T00:00:00Z".into(),
            },
            atlas_computed: false,
            subject: HandcalcSubject {
                subject_id: edge.subject_id.clone(),
                candidate_digest: None,
            },
            condition: HandcalcCondition {
                scope: "batch=1".into(),
                unit: "ms".into(),
                condition: "室温，单机".into(),
                estimator: "墙上时钟 100 次取中位数".into(),
                reference: None,
            },
            value: Some(json!(12.5)),
            status: "ok".into(),
            unresolved: Vec::new(),
            notes: None,
        };
        let evidence_path = store
            .work_root()
            .join("handcalc-scratch")
            .join(format!("{}-{}.json", loop_id, edge.key));
        fs::create_dir_all(evidence_path.parent().expect("parent"))
            .map_err(|error| error.to_string())?;
        fs::write(
            &evidence_path,
            serde_json::to_vec_pretty(&evidence).map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;

        let written: HandcalcEvidence =
            serde_json::from_slice(&fs::read(&evidence_path).map_err(|error| error.to_string())?)
                .map_err(|error| error.to_string())?;
        let stepped = step(
            &store,
            HandcalcRequest {
                schema: SCHEMA_HANDCALC_REQUEST.into(),
                loop_id: loop_id.clone(),
                evidence: Some(written),
                binding: None,
                to: None,
                reason: None,
            },
        )
        .map_err(|error| error.to_string())?;
        println!("    已推进；下一条边：{:?}", stepped.edge.map(|edge| edge.key));
        index += 1;
    }

    let closed = close(
        &store,
        HandcalcRequest {
            schema: SCHEMA_HANDCALC_REQUEST.into(),
            loop_id: loop_id.clone(),
            evidence: None,
            binding: None,
            to: None,
            reason: None,
        },
    )
    .map_err(|error| error.to_string())?;
    println!(
        "[闭合] 状态 {}；局部闭合说明：{}",
        closed.status,
        closed
            .manifest
            .as_ref()
            .and_then(|manifest| manifest.meta.get("closure_note"))
            .and_then(|note| note.as_str())
            .unwrap_or("")
    );

    let report = check(&store, &loop_id).map_err(|error| error.to_string())?;
    println!(
        "[复算] {}（回执链 {}、证据摘要 {}、台账规则 {}、会话规则 {}、预算 {}）",
        report.status,
        report.recomputed.receipt_chain_ok,
        report.recomputed.evidence_digests_ok,
        report.recomputed.ledger_rules_ok,
        report.recomputed.session_rules_ok,
        report.recomputed.budget_ok
    );
    if report.status != "pass" {
        for violation in &report.violations {
            println!(
                "    违例 {} {}：{}",
                violation.code, violation.path, violation.message
            );
        }
        return Err("复算没有通过".into());
    }

    // 复制一份目录到独立的 scratch 根，篡改一个字节：复算必须失败并点名该文件。
    // 副本不落在 handcalc/ 下面，否则 list 会把同一份 loop 列出两次。
    let source = store.loop_dir(&loop_id).map_err(|error| error.to_string())?;
    let scratch_store = HandcalcStore::at(store.work_root().join("handcalc-scratch"));
    let target = scratch_store
        .loop_dir(&loop_id)
        .map_err(|error| error.to_string())?;
    copy_dir(&source, &target).map_err(|error| error.to_string())?;
    let evidence_dir = target.join("evidence");
    let mut tampered = false;
    for entry in fs::read_dir(&evidence_dir).map_err(|error| error.to_string())? {
        let entry = entry.map_err(|error| error.to_string())?;
        let path = entry.path();
        let bytes = fs::read(&path).map_err(|error| error.to_string())?;
        let text = String::from_utf8(bytes).map_err(|error| error.to_string())?;
        let changed = text.replacen("latency", "latenxy", 1);
        if changed != text {
            fs::write(&path, changed).map_err(|error| error.to_string())?;
            tampered = true;
            break;
        }
    }
    if !tampered {
        return Err("没有找到可篡改的证据文件".into());
    }
    let tampered_report = check(&scratch_store, &loop_id).map_err(|error| error.to_string())?;
    println!("[篡改后复算] {}", tampered_report.status);
    for violation in &tampered_report.violations {
        println!(
            "    违例 {} {}：{}",
            violation.code, violation.path, violation.message
        );
    }
    if tampered_report.status != "fail" {
        return Err("篡改后复算必须失败".into());
    }
    let _ = fs::remove_dir_all(store.work_root().join("handcalc-scratch"));
    println!("[端到端] 通过：开 loop → next → 手写证据 → step → close → 复算通过；篡改后复算失败。");
    Ok(())
}

fn copy_dir(source: &Path, target: &Path) -> Result<(), std::io::Error> {
    fs::create_dir_all(target)?;
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let path = entry.path();
        let destination = target.join(entry.file_name());
        if path.is_dir() {
            copy_dir(&path, &destination)?;
        } else {
            fs::copy(&path, &destination)?;
        }
    }
    Ok(())
}
