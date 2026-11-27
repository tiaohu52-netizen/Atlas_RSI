"""Measure full output distributions for matched one- and two-loop forward passes."""

operation_effect = "read"
operation_required = ["study"]
operation_port_gap = "Output type varies by study.reference_corpus: reference likelihood or loop distribution."


def op_loop_distribution(worker, req, emit_observation=None):
    from atlas_runtime.loop_distribution import run

    def progress(step, index, meta):
        emit_observation(
            {
                "observe": {
                    "node": "loop_distribution." + step,
                    "status": "ok",
                    "value": index,
                    "unit": "window",
                    "sample_count": index,
                    "meta": meta,
                }
            }
        )

    result = run(worker, req, progress if emit_observation else None)
    return [
        {
            "done": {
                "output": {"schema": result["schema"], "value": result},
                "device": worker.device,
                "n_rows": result["resources"]["windows"],
                "n_forward": result["resources"]["decoder_forwards"],
                "n_errors": 0,
                "n_skipped": 0,
            }
        }
    ]
