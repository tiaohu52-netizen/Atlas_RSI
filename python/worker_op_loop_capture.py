"""Measure the declared development examples with every available shortened loop plan."""

import time

from atlas_runtime.contract.generated import schema_id

operation_description = "用每一条可用的缩短循环计划测开发样例，交出每案每臂的读数、模型身份与用例摘要。"
operation_when_not = "只接受 fit 与 validation 两种 split 的开发样例，审计样例要留给 loop_audit；它只采集读数，不拟合策略。"

operation_effect = "read"
operation_ports = {"output": schema_id("loop_capture")}
operation_goals = [
   "用所有可用的缩短循环计划测开发样例", "循环采集读数", "measure development cases with every shortened loop plan",
   "loop capture observations per available plan", "循环计划采集读数"]
operation_required = ["model", "cases", "compile_measured_helper"]


def op_loop_capture(worker, req, emit_observation=None):
    from atlas_runtime.loop_benchmark import check_cases, panel_digest, station

    cases = req["cases"]
    check_cases(cases)
    if {c["split"] for c in cases} != {"fit", "validation"}:
        raise ValueError("loop capture accepts fit and validation examples only")
    rows = []
    started = time.perf_counter()
    with station(worker, req["model"], cases[0] if req["compile_measured_helper"] else None) as (
        decoder,
        identity,
        compiler,
    ):
        for index, case in enumerate(cases):
            ids = decoder.prompt(case)
            order = decoder.counts if index % 2 == 0 else decoder.counts[::-1]
            arms = {str(n): decoder.measured(case, ids, n) for n in order}
            rows.append(
                {
                    "id": case["id"],
                    "source": case["source"],
                    "split": case["split"],
                    "group": case["group"],
                    "prompt_digest": panel_digest(case["prompt"].strip()),
                    "prompt_length": len(ids),
                    "order": order,
                    "arms": arms,
                }
            )
            if emit_observation:
                emit_observation(
                    {
                        "observe": {
                            "node": "loop_capture.completed",
                            "status": "ok",
                            "value": len(rows),
                            "unit": "case",
                            "sample_count": len(rows),
                            "meta": {"case_id": case["id"], "forwards": decoder.forwards},
                        }
                    }
                )
        count = decoder.forwards
        counts = decoder.counts
    output = {
        "schema": schema_id("loop_capture"),
        "identity": identity,
        "counts": counts,
        "rows": rows,
        "cases_digest": panel_digest(cases),
        "compiler": compiler,
        "n_forward": count,
    }
    return [
        {
            "done": {
                "output": {"schema": output["schema"], "value": output},
                "device": worker.device,
                "elapsed_sec": time.perf_counter() - started,
                "n_forward": count,
                "n_rows": len(rows),
                "n_errors": 0,
                "n_skipped": 0,
            }
        }
    ]
