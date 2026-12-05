"""Witness the actual eager attention operator operands in one model forward."""
from atlas_runtime.attention_observation_contract import OBSERVATION_SCHEMA
from worker_inputs import reject_unsupported_primitives, same_execution_device


operation_description = "在一次模型前向里取证注意力算子的真实操作数。"
operation_when_not = "它每次都跑一次完整只读前向，不能用于已打开的修订。"

operation_effect = "read"
operation_returns = OBSERVATION_SCHEMA
operation_required = ["model", "frame"]
operation_ports = {"output": OBSERVATION_SCHEMA}
operation_goals = [
   "在一次前向里取证注意力算子的真实操作数", "注意力算子输入取证", "witness the eager attention operator operands in one forward",
   "attention operator observation with checkpoint attestation", "注意力算子操作数取证"]
operation_context = {"model": "/model", "frame": "/frame"}
operation_context_optional = {"expected_checkpoint": "/checkpoint", "expected_revision": "/revision", "device": "/device"}
operation_subject = "/subject"
operation_source_calls = 1
operation_evidence_check = "atlas_runtime.attention_observation_contract:verify_observation"


def op_attention_observe(worker, request):
    reject_unsupported_primitives(request)
    if request.get("interventions") or "forward_context" in request or "cache" in request:
        raise ValueError("attention_observe needs the complete read-only call and always runs one forward")
    if getattr(worker, "_live_generation", None) is not None:
        raise ValueError("use a live research action to observe an open revision")
    model = request.get("model")
    if not isinstance(model, str) or not model:
        raise ValueError("attention_observe requires a model spec")
    if "device" in request and not same_execution_device(request["device"], worker.device):
        raise ValueError("attention_observe request device differs from the worker execution device")
    from atlas_runtime.attention_observe import run_attention_observation
    from atlas_runtime.research_context import checkpoint_fingerprint

    checkpoint = checkpoint_fingerprint(model)
    if "expected_checkpoint" in request and request["expected_checkpoint"] != checkpoint:
        raise ValueError("the local checkpoint differs from the selected checkpoint identity")
    adapter = request.get("adapter", "")
    previous_hits = worker.load_counts["hits"]
    loaded = worker.load(model, adapter)
    cache_hit = worker.load_counts["hits"] != previous_hits
    if checkpoint_fingerprint(model) != checkpoint:
        if not cache_hit:
            worker.unload(model, adapter)
        raise ValueError("the local checkpoint changed while the model was loading")
    if checkpoint is not None and cache_hit:
        attested_checkpoint, attested_revision = getattr(loaded, "_atlas_attention_checkpoint", (None, None))
        if attested_checkpoint != checkpoint or attested_revision is None:
            raise ValueError("the cached model has no attestation for this checkpoint; select an independent Worker")
        if request.get("expected_revision", attested_revision) != attested_revision:
            raise ValueError("the cached model was not loaded at the selected revision")
        request = dict(request, expected_revision=attested_revision)
    report = run_attention_observation(loaded, request, worker.device, checkpoint=checkpoint)
    if checkpoint is not None and report["revision"] is not None:
        loaded._atlas_attention_checkpoint = (checkpoint, report["revision"])
    report["model"] = {"spec": model, "adapter": report["provenance"]["adapter"]}
    return [{"done": {"output": {"schema": OBSERVATION_SCHEMA, "value": report}, "n_forward": 1,
                      "n_rows": len(report["events"]), "device": worker.device}}]
