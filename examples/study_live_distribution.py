"""Measure prefill storage and the next-token effect of an edit and its correction on one model."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from examples.process_peak import peak_working_set_bytes


def arm(checkpoint, ids, chunk, last_only, device):
    import torch
    from python.atlas_worker import Worker

    worker = Worker(SimpleNamespace(device=device))
    handle = "read-boundary"
    state = {}
    def request(action, **fields):
        nonlocal state
        boundary = (dict(expected_position=state["position"], expected_revision=state["revision"])
                    if state else {})
        terminal = worker.handle(dict(op="live", action=action, session=handle, **boundary, **fields))[0]["done"]
        state = terminal["live"]
        return state, terminal["n_forward"]
    request("open", model=str(checkpoint), input_ids=ids, use_cache=True,
            observe=dict(vocab_chunk_size=chunk,last_position_only=last_only))
    live = worker._live_generation
    model_id = id(live.model)
    readings, calls = {}, {}
    def sample(name, action, **fields):
        result, calls[name] = request(action, **fields)
        if id(live.model) != model_id:
            raise ValueError("study lost its resident model")
        keep = ("position","revision","token","token_advanced","forward","prediction_reused","distribution",
                "readout_storage","reference_storage_bytes","full_logits_sha256","edits","reference_nll_nats")
        readings[name] = {key:result[key] for key in keep if key in result}
        return result
    peak_at_open = peak_working_set_bytes()
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    sample("first_token", "step")
    inc = sample("incremental", "peek", distribution_reference="capture")
    target = inc["token"]
    # Match prefill to prefill on both revisions, measuring the numerical KV replay control first.
    live.invalidate_predictions()
    sample("replay_control","peek",reference_token=target,distribution_reference="compare")
    baseline = sample("baseline", "peek", reference_token=target, hash_logits=True, distribution_reference="capture")
    head = live.model.get_output_embeddings()
    weight = getattr(head, "weight", None)
    if (not isinstance(head, torch.nn.Linear) or weight.ndim != 2 or
            weight.shape[0] != baseline["distribution"]["vocabulary_size"]):
        raise ValueError("this intervention requires a declared linear vocabulary head")
    name = next(n for n,p in live.model.named_parameters() if p is weight)
    first, stop = target*weight.shape[1], (target+1)*weight.shape[1]
    def edit(label, scale):
        return sample(label,"edit",metric_inline_limit=1,journal_chunk_bytes=60,
                      edits=[dict(parameter=name,op="scale",value=scale,start=first,stop=stop)])
    changed = edit("edit",.5)
    sample("after_edit", "peek", reference_token=target, hash_logits=True, distribution_reference="compare")
    restored = edit("correct",2.)
    corrected = sample("after_correction","peek",reference_token=target,hash_logits=True,distribution_reference="compare")
    if (changed["edits"][0]["before_digest"] != restored["edits"][0]["after_digest"] or
            corrected["full_logits_sha256"] != baseline["full_logits_sha256"]):
        raise ValueError("the inverse scale or the corrected full-vocabulary forward differed from its reference")
    sample("second_token","step")
    if calls["baseline"] or calls["second_token"] or sum(calls.values()) != live.forward_calls:
        raise ValueError("forward accounting or prediction reuse mismatch")
    resource = dict(peak_working_set_at_open_bytes=peak_at_open, process_peak_working_set_bytes=peak_working_set_bytes())
    if torch.device(device).type == "cuda":
        resource["torch_peak_allocated_since_open_bytes"] = torch.cuda.max_memory_allocated(device)
    request("close")
    return dict(readings=readings, calls=calls, resources=resource, revision=corrected["revision"],
                edited_parameter=name, flat_range=[first,stop], actual_model_class=type(live.model).__qualname__,
                torch_version=str(torch.__version__), input_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("ids", type=Path, help="JSON array of prompt token IDs, or an evidence object with input_ids")
    p.add_argument("out", type=Path)
    p.add_argument("--chunk", type=int, default=1024)
    p.add_argument("--device", default="cpu")
    p.add_argument("--arm", choices=["all_positions","last_position"])
    args = p.parse_args()
    if args.arm:
        data = json.loads(args.ids.read_bytes())
        ids = data["input_ids"] if isinstance(data, dict) else data
        output = arm(args.checkpoint.resolve(), ids, args.chunk,
                     args.arm=="last_position", args.device)
        args.out.write_text(json.dumps(output, indent=2)+"\n",encoding="utf8")
    else:
        args.out.mkdir(parents=True,exist_ok=False)
        for mode in ("all_positions","last_position"):
            subprocess.run([sys.executable,"-B","-m","examples.study_live_distribution",str(args.checkpoint),
                            str(args.ids),str(args.out/(mode+".json")),"--chunk",str(args.chunk),"--device",args.device,
                            "--arm",mode],check=True)
