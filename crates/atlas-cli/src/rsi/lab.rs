//! 实验室派发：循环里每一次 lab 调用怎么落到 worker 上。

use super::*;

fn run_and_check_lab_call(
    executor: &atlas_assembly::SharedWorkerExecutor,
    call: &atlas_assembly::WorkerCall,
    default_kind: &str,
    ref_id: String,
    fallback_precision: &str,
) -> Result<atlas_capability::ArtifactRef, String> {
    let typed = executor(call)?;
    let report = atlas_check::check_artifact_auto(&typed.value);
    if !report.ok {
        let failed: Vec<String> = report
            .checks
            .iter()
            .filter(|c| !c.ok)
            .map(|c| format!("{}: {}", c.name, c.details.join("; ")))
            .collect();
        return Err(format!("实验室输出未通过 atlas check：{}", failed.join(" | ")));
    }
    if let Some(raw_ref) = typed.value.get("artifact_ref") {
        serde_json::from_value::<atlas_capability::ArtifactRef>(raw_ref.clone())
            .map_err(|e| format!("解析实验室 artifact_ref 失败：{e}"))
    } else {
        let bytes = serde_json::to_vec(&typed.value).map_err(|e| e.to_string())?;
        Ok(atlas_capability::ArtifactRef {
            schema: typed.schema.clone(),
            kind: default_kind.into(),
            level: "L2".into(),
            precision: typed
                .value
                .get("precision")
                .and_then(serde_json::Value::as_str)
                .map(str::to_string)
                .or_else(|| Some(fallback_precision.to_string())),
            digest: atlas_digest::sha256_prefixed(&bytes),
            id: ref_id,
        })
    }
}

fn json_worker_call(op: &str, payload: serde_json::Value, output_schema: &str) -> atlas_assembly::WorkerCall {
    atlas_assembly::WorkerCall {
        op: op.into(),
        inputs: std::collections::BTreeMap::from([(
            "request".into(),
            atlas_assembly::TypedValue {
                schema: atlas_assembly::SCHEMA_VALUE_JSON.into(),
                value: payload,
            },
        )]),
        output_schema: output_schema.into(),
    }
}

pub(super) fn build_loop_lab_dispatcher(
    store_path: Option<&Path>,
    lab_artifact: Option<String>,
    lab_op: String,
) -> atlas_recursion::LabDispatcher {
    let executor = crate::worker::lazy_shared_executor(store_path, None);
    let persist = store_path.is_some();
    let paper_rotation = [
        "G1.1", "G1.2", "G2.1", "G2.2", "G3.1", "G3.2a", "G3.2b", "G3.3", "G3.4",
        "G4.1", "G4.2", "G4.3a", "G4.3b", "G4.4", "G5.1", "G5.2", "G5.3", "G5.4",
        "G5.5", "G5.6", "G6.1", "G6.2", "G6.3", "G6.4", "G6.5",
    ];
    let transformer_rotation = ["rollout", "hybrid_certify", "moe_route", "lifecycle", "zipf_probe"];
    Arc::new(move |dispatch| {
        if let Some(ref artifact_path) = lab_artifact {
            let call = json_worker_call(
                "continuous_equivalence",
                serde_json::json!({
                    "action": "capture_forward",
                    "artifact_path": artifact_path,
                    "tokens": [0, 1, 2, 3],
                    "shadow": ["1/3", "1/7", "5/11", "2/5"],
                    "persist_to_store": persist,
                }),
                "atlas.continuous_equivalence_report/1",
            );
            return Ok(vec![run_and_check_lab_call(
                &executor,
                &call,
                "continuous_equivalence_report",
                format!("lab:r{}:{}", dispatch.round, dispatch.seed),
                &dispatch.epistemic_level,
            )?]);
        }

        let effective_op = if lab_op == "auto" {
            match dispatch.round % 4 {
                0 => "paper",
                1 => "specimen",
                2 => "transformer",
                _ => "discover",
            }
        } else {
            lab_op.as_str()
        };

        if effective_op == "discover" {
            // Autonomous hypothesis -> divergence/refutation -> native parity double check
            let eps = if dispatch.round % 2 == 0 { 1e-5 } else { 0.45 };
            let t_call = json_worker_call(
                "specimen_transformer",
                serde_json::json!({
                    "action": "hybrid_certify",
                    "prompt_tokens": [1, 2, 4],
                    "eps": eps,
                    "steps": 2,
                    "seed": dispatch.seed.saturating_add(u64::from(dispatch.round)),
                    "persist_to_store": persist,
                }),
                "atlas.specimen_operator_report/1",
            );
            let p_call = json_worker_call(
                "paper_gauntlet",
                serde_json::json!({
                    "action": "native_parity",
                    "persist_to_store": persist,
                }),
                "atlas.specimen_operator_report/1",
            );
            let ref_t = run_and_check_lab_call(
                &executor,
                &t_call,
                "specimen_operator_report",
                format!("lab:discover-hybrid:r{}:{}", dispatch.round, dispatch.seed),
                &dispatch.epistemic_level,
            )?;
            let ref_p = run_and_check_lab_call(
                &executor,
                &p_call,
                "specimen_operator_report",
                format!("lab:discover-parity:r{}:{}", dispatch.round, dispatch.seed),
                "P0",
            )?;
            return Ok(vec![ref_t, ref_p]);
        }

        if effective_op == "transformer" {
            let mode = transformer_rotation[(dispatch.round as usize) % transformer_rotation.len()];
            let payload = match mode {
                "rollout" => serde_json::json!({
                    "action": "rollout",
                    "prompt_tokens": [1, 3, 5],
                    "steps": 3,
                    "persist_to_store": persist,
                }),
                "hybrid_certify" => serde_json::json!({
                    "action": "hybrid_certify",
                    "prompt_tokens": [1, 2, 4],
                    "eps": 1e-5,
                    "steps": 2,
                    "persist_to_store": persist,
                }),
                _ => serde_json::json!({
                    "action": mode,
                    "persist_to_store": persist,
                }),
            };
            let call = json_worker_call(
                "specimen_transformer",
                payload,
                "atlas.specimen_operator_report/1",
            );
            return Ok(vec![run_and_check_lab_call(
                &executor,
                &call,
                "specimen_operator_report",
                format!("lab:transformer-{mode}:r{}:{}", dispatch.round, dispatch.seed),
                &dispatch.epistemic_level,
            )?]);
        }

        if effective_op == "paper" {
            let paper_id = paper_rotation[(dispatch.round as usize) % paper_rotation.len()];
            let call = json_worker_call(
                "paper_gauntlet",
                serde_json::json!({
                    "action": "run_paper",
                    "paper_id": paper_id,
                    "persist_to_store": persist,
                }),
                "atlas.specimen_operator_report/1",
            );
            return Ok(vec![run_and_check_lab_call(
                &executor,
                &call,
                "specimen_operator_report",
                format!("lab:r{}:{}", dispatch.round, dispatch.seed),
                &dispatch.epistemic_level,
            )?]);
        }

        let base = serde_json::json!({
            "format": "atlas-multilinear-specimen-v1",
            "axes": ["x", "y"],
            "terms": [
                {"axes": [], "coefficient": [2]},
                {"axes": ["x"], "coefficient": [1]},
                {"axes": ["y"], "coefficient": [3]},
                {"axes": ["x", "y"], "coefficient": [5]},
            ],
            "readout": {"leaves": []},
            "reference": {"active": []},
        });
        let call = json_worker_call(
            "specimen_operator",
            serde_json::json!({
                "source": base,
                "surrogate": base,
                "domain": [[], ["x"]],
                "operators": {"id": [{"probe": {"mask": [], "output": 0}}]},
                "steps": ["id"],
                "persist_to_store": persist,
            }),
            "atlas.specimen_operator_report/1",
        );
        Ok(vec![run_and_check_lab_call(
            &executor,
            &call,
            "specimen_operator_report",
            format!("lab:r{}:{}", dispatch.round, dispatch.seed),
            &dispatch.epistemic_level,
        )?])
    })
}
