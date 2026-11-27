"""Inspect the hidden response of a frozen physical edit at every actual layer visit."""

from atlas_runtime.contract.generated import schema_id

operation_effect = "read"
operation_ports = {"output": schema_id("loop_footprint")}
operation_required = ["id", "study"]


def op_loop_footprint(worker, req, emit_observation=None):
    from atlas_runtime.loop_footprint import run

    def progress(index, row, visits, reading):
        emit_observation(
            {
                "observe": {
                    "node": "loop_footprint.window",
                    "status": "ok",
                    "value": index,
                    "unit": "window",
                    "sample_count": index,
                    "meta": {
                        "case_id": row["id"],
                        "input_tokens": len(row["ids"]),
                        "physical_visits": visits,
                        **reading,
                    },
                }
            }
        )

    result = run(worker, req, progress if emit_observation else None)
    return [
        {
            "done": {
                "output": {"schema": result["schema"], "value": result},
                "n_rows": len(result["contexts"]),
                "n_forward": result["forwards"],
                "n_errors": 0,
                "n_skipped": 0,
                "device": worker.device,
            }
        }
    ]
