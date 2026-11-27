"""Measure declared int8 weight expressions against the resident BF16 program."""

from atlas_runtime.contract.generated import schema_id

operation_effect = "read"
operation_ports = {"output": schema_id("weight_quant_probe")}
operation_required = ["study", "protocol"]


def op_weight_quant_probe(worker, req, emit_observation=None):
    from atlas_runtime.weight_quant_probe import study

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
    from atlas_runtime.loop_reference import read_external_rows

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
