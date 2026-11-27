"""Group-128 int8 probe on a resident loop model."""

from atlas_runtime.contract.generated import schema_id

operation_effect = "read"
operation_ports = {"output": schema_id("weight_quant_probe")}
operation_required = ["study", "protocol"]


def op_quant_g128(worker, req, emit_observation=None):
    import sys

    from atlas_runtime.loop_reference import read_external_rows
    from atlas_runtime.quant_g128_probe import study

    def progress(i, info):
        emit_observation(
            {
                "observe": {
                    "node": "weight_quant_probe." + str(info.get("group", "reference")),
                    "status": "ok",
                    "value": i,
                    "unit": "case",
                    "sample_count": info.get("source_units", i),
                    "meta": info,
                }
            }
        )

    raw, protocol = req["study"], req["protocol"]
    cases = read_external_rows(raw["reference_corpus"], raw["sources"])
    r = study(worker, raw, cases, protocol, progress if emit_observation else None)
    return [
        {
            "done": {
                "output": {"schema": r["schema"], "value": r},
                "device": worker.device,
                "n_forward": r["resources"]["decoder_forwards"],
                "n_rows": r["resources"]["windows"],
                "n_errors": 0,
                "n_skipped": 0,
            }
        }
    ]
