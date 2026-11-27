"""Deployed mixed-precision arms and their CPU comparison."""

operation_port_gap = "The action selects a model deployment measurement, one arm, or an offline comparison."


def op_quant_deploy(worker, req, emit_observation=None):
    action = req.get("action")
    if action in (None, "quant_deploy_arm"):
        from atlas_runtime.quant_deploy_study import arm_study, study

        def progress(i, info):
            emit_observation(
                {
                    "observe": {
                        "node": "quant_deploy." + str(info.get("arm", "load")),
                        "status": "ok",
                        "value": i,
                        "unit": "case",
                        "sample_count": info.get("source_units", i),
                        "meta": info,
                    }
                }
            )

        raw, protocol = req["study"], req["protocol"]
        from atlas_runtime.loop_reference import read_external_rows

        cases = read_external_rows(raw["reference_corpus"], raw["sources"])
        run = study if action is None else arm_study
        r = run(worker, raw, cases, protocol, progress if emit_observation else None)
        forwards = r["resources"]["decoder_forwards"]
        windows = r["resources"]["windows"]
    elif action == "quant_deploy":
        from atlas_runtime.loop_compaction_study import read_artifact
        from atlas_runtime.quant_deploy_study import compare

        r = compare(
            req["protocol"],
            read_artifact(req["mixed_report"]),
            read_artifact(req["reference_report"]),
        )
        forwards = 0
        windows = r["resources"]["windows"]
    else:
        raise ValueError("unknown quant deploy action")
    return [
        {
            "done": {
                "output": {"schema": r["schema"], "value": r},
                "device": worker.device,
                "n_forward": forwards,
                "n_rows": windows,
                "n_errors": 0,
                "n_skipped": 0,
            }
        }
    ]
