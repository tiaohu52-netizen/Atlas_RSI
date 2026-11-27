"""Measure a declared loop optimization on an actual resident model."""

operation_port_gap = "The action selects different study inputs and may write a checkpoint."
operation_required = ["action", "study", "protocol"]


def op_loop_efficiency(worker, req, emit_observation=None):
    from atlas_runtime.loop_efficiency import run

    def progress(i, info):
        timing = req["action"] in ("routing_kernel", "channel_speed")
        value = info.get("measured", i)
        unit = "pair" if timing else "source_unit" if "measured" in info else "trial"
        emit_observation(
            {
                "observe": {
                    "node": "loop_efficiency." + req["action"],
                    "status": "ok",
                    "value": value,
                    "unit": unit,
                    "sample_count": info.get("source_units", value),
                    "meta": info,
                }
            }
        )

    r = run(worker, req, progress if emit_observation else None)
    return [
        {
            "done": {
                "output": {"schema": r["schema"], "value": r},
                **({"device": worker.known_device} if worker.known_device is not None else {}),
                "n_forward": r["resources"]["decoder_forwards"],
                "n_rows": r["resources"]["windows"],
                "n_errors": 0,
                "n_skipped": 0,
            }
        }
    ]
