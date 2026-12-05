"""Deployed mixed-precision arms and their CPU comparison."""

operation_description = "验证已部署的混合精度加载：实测常驻字节、质量与图解码时延；也可以只跑一个臂，或对混合精度报告与参考报告做离线 CPU 对比。"
operation_when_not = "action 只认缺省（整场部署研究）、quant_deploy_arm 和 quant_deploy，别的名字直接报错；离线对比要一份 mixed 臂加一份 BF16 参考臂且协议一致，否则直接报错；它衡量部署后的字节与时延，不改权重也不导出 checkpoint。"

operation_port_gap = "The action selects a model deployment measurement, one arm, or an offline comparison."
operation_goals = [
   "测量部署混合精度臂并做 CPU 对比", "量化部署", "measure deployed mixed precision arms and compare on CPU",
   "quantization deployment study and comparison", "混合精度部署测量"]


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
