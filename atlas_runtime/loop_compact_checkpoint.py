"""Write compact tensors to a fresh HF checkpoint and verify its normal Atlas load path."""

import gc
import hashlib
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .adapters import registry
from .checkpoint_patch import _clone_file
from .contract.generated import schema_id
from .cooperative_regions import transaction
from .loop_campaign_state import frozen_versions
from .loop_channels import blocks, compact_weights, parameter_ledger
from .loop_compaction_study import read_artifact, verify_recipe
from .loop_internal import Boundary
from .loop_layout import FixedLoopPlans
from .loop_replay import cached_replay
from .loop_weight_edit import resident_model
from .model_identity import state_sha256


def put(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def write_shards(source, staging, model, changed, new_width, original_width):
    index_name = "model.safetensors.index.json"
    index = (
        json.loads((source / index_name).read_bytes()) if (source / index_name).is_file() else None
    )
    weight_map = index["weight_map"] if index else dict.fromkeys(changed, "model.safetensors")
    touched = {weight_map[name] for name in changed}
    if any(Path(s).name != s for s in touched):
        raise ValueError("expected local shard filenames in checkpoint index")
    counts = Counter(reflinked=0, copied=0)
    excluded = {
        ".git",
        ".cache",
        "__pycache__",
        ".download-receipt.json",
        ".atlas-patch.json",
        ".atlas-loop-execution.json",
        ".atlas-compaction.json",
        ".atlas-compaction-program.json",
        "config.json",
        index_name,
        *touched,
    }
    shutil.copytree(
        source,
        staging,
        ignore=lambda path, names: (
            set(names) & (excluded if Path(path) == source else {"__pycache__"})
        ),
        copy_function=lambda a, b: _clone_file(a, b, counts),
    )
    saved = model.state_dict()
    replaced = set()
    delta_bytes = 0
    for shard in sorted(touched):
        with safe_open(str(source / shard), framework="pt", device="cpu") as reader:
            tensors = {}
            for key in reader.keys():
                old = reader.get_tensor(key)
                if key in changed:
                    new = saved[key].detach().cpu().contiguous()
                    if new.dtype != old.dtype:
                        raise ValueError(f"stored and edited tensor dtypes differ at {key}")
                    delta_bytes += (old.numel() - new.numel()) * old.element_size()
                    replaced.add(key)
                    tensors[key] = new
                else:
                    tensors[key] = old
            save_file(tensors, str(staging / shard), metadata=reader.metadata())
            del tensors
    if replaced != changed:
        raise ValueError(
            "not all addressed resident tensors were written to named checkpoint tensors"
        )
    if index:
        if "total_size" in index.get("metadata", {}):
            index["metadata"]["total_size"] -= delta_bytes
        put(staging / index_name, index)
    config = json.loads((source / "config.json").read_bytes())
    if config["text_config"]["intermediate_size"] != original_width:
        raise ValueError("gated axes and saved text configuration disagree")
    config["text_config"]["intermediate_size"] = new_width
    put(staging / "config.json", config)
    return dict(
        bytes_removed_from_tensors=delta_bytes,
        changed_tensors=sorted(changed),
        rewritten_shards=sorted(touched),
        **counts,
    )


def witness(model, device, cases, counts):
    plans = FixedLoopPlans(model)
    rows = []
    calls = Counter()

    def observe(module, inputs):
        calls["decoder_forwards"] += 1

    hook = plans.text.register_forward_pre_hook(observe)
    try:
        for count in counts:
            with plans.plan(count):
                for case in cases:
                    _, logits = cached_replay(model, device, case, 1, 2)
                    h = hashlib.sha256(logits.contiguous().view(torch.uint8).numpy()).hexdigest()
                    rows.append(
                        dict(
                            id=case["id"],
                            loop_count=count,
                            positions=logits.shape[0],
                            vocabulary=logits.shape[-1],
                            dtype=str(logits.dtype),
                            full_logit_sha256=h,
                        )
                    )
    finally:
        hook.remove()
    return rows, calls["decoder_forwards"]


@torch.no_grad()
def export_compact(worker, req, raw, cases, cert, recipe):
    protocol = req["protocol"]
    linked = {}
    for field, action in (("audit_report", "channel_audit"), ("speed_report", "channel_speed")):
        if field in req:
            receipt = read_artifact(req[field])
            identity = receipt["selection"]
            if (
                receipt["action"] != action
                or identity["recipe_id"] != recipe["id"]
                or identity["child_digest"] != recipe["child_digest"]
                or receipt["provenance"]["manifest_sha256"] != raw["reference_corpus"]["sha256"]
            ):
                raise ValueError(f"{field} measured another child or source cohort")
            linked[field] = {
                "recipe_id": identity["recipe_id"],
                "manifest_sha256": receipt["provenance"]["manifest_sha256"],
            }
    source = Path(registry.declared_location("hf", raw["model"])).resolve(strict=True)
    dest = Path(req["destination"]).resolve()
    if dest.exists() or source in dest.parents:
        raise ValueError("compact checkpoint needs an unused path outside its parent checkpoint")
    dest.parent.mkdir(parents=True, exist_ok=True)
    unique = {}
    for c in cases:
        if len(c["target_ids"]) >= 4:
            unique.setdefault((c["panel"], c["group"]), c)
    probes = list(unique.values())
    chunk = raw["fingerprint_chunk_bytes"]
    anchor = protocol["anchor"]
    version = next(v for v in raw["versions"] if v["name"] == anchor)
    verify_recipe(recipe, version["digest"])
    with tempfile.TemporaryDirectory(prefix=".atlas-compact-", dir=dest.parent) as tempdir:
        staging = Path(tempdir) / dest.name
        with resident_model(worker, req, raw, probes[0]["prefix_ids"]) as live:
            boundary = Boundary(live.model, live.device)
            plans = FixedLoopPlans(live.model)
            layout = blocks(live.model, plans.text)
            states, identities = frozen_versions(
                live, boundary.allowed, dict(raw, versions=[version])
            )
            before = parameter_ledger(live.model, layout, plans.plans[plans.full][0])
            with (
                transaction(list(states[anchor].values())),
                compact_weights(live.model, layout, recipe),
            ):
                measured = state_sha256(live.model, chunk)
                if measured != recipe["child_digest"]:
                    raise ValueError("resident compact weights differ from the frozen child")
                after = parameter_ledger(live.model, layout, plans.plans[plans.full][0])
                widths = set(after["intermediate_widths"])
                old_widths = set(before["intermediate_widths"])
                if len(widths) != 1 or len(old_widths) != 1:
                    raise NotImplementedError(
                        "needs_backend: this checkpoint declares one shared MLP width"
                    )
                changed = {
                    name
                    for block in layout
                    for name, _ in block.mlp.named_parameters(prefix=block.path)
                    if name.endswith(
                        (
                            "gate_proj.weight",
                            "gate_proj.bias",
                            "up_proj.weight",
                            "up_proj.bias",
                            "down_proj.weight",
                        )
                    )
                }
                changed.update(b["parameter"] for b in version["patch"]["blocks"])
                if recipe.get("readout"):
                    changed.add(recipe["readout"]["parameter"])
                files = write_shards(
                    source, staging, live.model, changed, widths.pop(), old_widths.pop()
                )
                expected, original_calls = witness(
                    live.model, live.device, probes, protocol["counts"]
                )
            if state_sha256(live.model, chunk) != live.base_model_digest:
                raise RuntimeError("export did not restore the source resident")
        del live, boundary, plans, layout, states
        gc.collect()
        if cert:
            put(
                staging / ".atlas-loop-execution.json",
                dict(
                    format="atlas-loop-execution-v1",
                    certificate=cert,
                    weight_digest=measured,
                    fingerprint_chunk_bytes=chunk,
                ),
            )
        spec = registry.compose("hf", staging)
        child = worker.load(spec)
        try:
            checksum = state_sha256(child.model, chunk)
            actual, reload_calls = witness(child.model, worker.device, probes, protocol["counts"])
            profile = child.meta.get("loop_execution", {})
            if checksum != measured or actual != expected:
                raise RuntimeError(
                    "saved model did not reproduce the resident weights and external-token logits"
                )
            if cert and (
                profile.get("status") != "active"
                or not profile["calls"].get("accelerated")
                or profile["calls"].get("fallback")
            ):
                raise RuntimeError("default checkpoint load did not execute the certified kernel")
        finally:
            worker.unload(spec)
            del child
        manifest = dict(
            measurements=linked,
            replay_program=".atlas-compaction-program.json",
            source=str(source),
            destination=str(dest),
            child_digest=checksum,
            anchor=identities[anchor],
            recipe_id=recipe["id"],
            ledger=after,
            default_profile=profile,
            **files,
        )
        put(staging / ".atlas-compaction.json", manifest)
        put(
            staging / ".atlas-compaction-program.json",
            dict(
                parent_digest=raw["root_digest"],
                anchor_patch=version["patch"],
                anchor_digest=version["digest"],
                channel_recipe=recipe,
            ),
        )
        if dest.exists():
            raise FileExistsError(dest)
        staging.rename(dest)
    return dict(
        schema=schema_id("loop_efficiency"),
        action="channel_export",
        model=spec.replace(str(staging), str(dest)),
        baseline=identities[anchor],
        protocol=protocol,
        evidence=dict(manifest=manifest, live_official=expected, reloaded=actual),
        resources=dict(
            windows=len(probes),
            decoder_forwards=original_calls + reload_calls,
            root_forwards=0,
            emitted_tokens=0,
        ),
        selection=dict(recipe_id=recipe["id"], verified_load=True),
        provenance=dict(
            parent_digest=raw["root_digest"], manifest_sha256=raw["reference_corpus"]["sha256"]
        ),
    )
