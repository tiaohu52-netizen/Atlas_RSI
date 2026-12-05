"""Publish a verified residual-stream transition on an original or already programmed parent."""

import gc
import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import torch
from safetensors.torch import save_file

from .adapters import registry
from .checkpoint_patch import _clone_file
from .contract.generated import schema_id
from .cooperative_lineage import digest
from .loop_compact_checkpoint import put, witness
from .loop_handoff_core import StreamHandoff, handoff
from .loop_handoff_install import CarryStreams
from .loop_layout import FixedLoopPlans
from .loop_program import provider_scope
from .model_identity import state_sha256


def wrapper(config):
    classes = {}
    for task, path in list(config["auto_map"].items()):
        if not task.startswith("AutoModel"):
            continue
        module, name = path.rsplit(".", 1)
        if not module.isidentifier() or not name.isidentifier():
            raise NotImplementedError("needs_backend: local importable HF model classes")
        child = "Atlas" + name
        classes[module, name] = child
        config["auto_map"][task] = "modeling_atlas_handoff." + child
    if not classes:
        raise NotImplementedError("needs_backend: a named auto model entry")
    config["architectures"] = [
        next((v for (_, k), v in classes.items() if k == c), c)
        for c in config.get("architectures", [])
    ]
    code = '"""Load a saved physical loop and its measured residual-stream handoff."""\nfrom .atlas_stream_handoff import install_program\n'
    for (module, name), child in classes.items():
        code += f"from .{module} import {name}\n"
    code += "\ndef _install(model, config):\n    text, = (m for m in model.modules() if hasattr(m, '_loop_plan') and hasattr(m, 'layers'))\n    install_program(text, config.atlas_loop_handoff)\n"
    for (_, name), child in classes.items():
        code += f"\nclass {child}({name}):\n    def __init__(self, config):\n        super().__init__(config)\n        _install(self, config)\n"
    return code


def portable_core():
    here = Path(__file__).parent
    binding = (here / "loop_operator_binding.py").read_text(encoding="utf8")
    core = (here / "loop_handoff_core.py").read_text(encoding="utf8")
    installer = (here / "loop_handoff_install.py").read_text(encoding="utf8")
    return (
        binding
        + "\n"
        + core.replace("from .loop_operator_binding import bind_helper", "")
        + "\n"
        + installer.replace("from .loop_handoff_core import handoff, install", "")
    )


def one_pass_witness(rows):
    return [r for r in rows if r["loop_count"] == 1]


def copy_payload(source, destination, counts, shared):
    if shared and Path(source).suffix == ".safetensors":
        os.link(source, destination)
        counts["shared_tensor_files"] += 1
        return destination
    return _clone_file(source, destination, counts)


@torch.no_grad()
def export(worker, raw, cases, protocol, search, recurrence=None):
    if not search["selection"]["accepted"]:
        raise ValueError(
            "fit and source selection did not identify a two-panel handoff improvement"
        )
    recipe = search["selection"]["recipe"]
    if recurrence and (
        recurrence["baseline"]["digest"] != raw["weight_digest"]
        or recurrence["baseline"].get("program_id") != raw.get("program_id")
    ):
        raise ValueError("selected recurrence was measured on a different physical parent")
    if (
        digest({k: v for k, v in recipe.items() if k != "id"}) != recipe["id"]
        or recipe["parent_digest"] != raw["weight_digest"]
    ):
        raise ValueError("handoff definition or parent differs")
    src = Path(registry.declared_location("hf", raw["model"])).resolve(strict=True)
    dest = Path(protocol["destination"]).resolve()
    if dest.exists() or src in dest.parents:
        raise ValueError("handoff export requires a fresh directory outside its parent")
    by_group = {}
    for c in cases:
        if len(c["target_ids"]) >= 4:
            by_group.setdefault((c["panel"], c["group"]), c)
    probes = list(by_group.values())
    chunk = raw["fingerprint_chunk_bytes"]
    spec = raw["model"]
    loaded = worker.load(spec)
    try:
        model = loaded.model
        plans = FixedLoopPlans(model)
        if state_sha256(model, chunk) != raw["weight_digest"]:
            raise ValueError("loaded parent bounds differ")
        if (
            hashlib.sha256(
                Path(__file__).with_name("loop_handoff_core.py").read_bytes()
            ).hexdigest()
            != recipe["core_sha256"]
            or hashlib.sha256(Path(plans.provider.__file__).read_bytes()).hexdigest()
            != recipe["provider_sha256"]
            or (
                "portable_source_sha256" in recipe
                and hashlib.sha256(portable_core().encode("utf8")).hexdigest()
                != recipe["portable_source_sha256"]
            )
        ):
            raise ValueError("the handoff implementation differs from the measured program")
        before, first_calls = witness(model, worker.device, probes, [1, 2])
        n_parent = sum(p.numel() for p in model.parameters())
        op = StreamHandoff(plans.text.embed_tokens.weight, recipe["coefficients"])
        path = (
            next(k for k, v in model.named_modules() if v is plans.text)
            + ".atlas_handoff.coefficients"
        )
        pure = recipe["coefficients"] == [1.0, 0.0, 0.0]
        with provider_scope(plans) as prior:
            old_id = prior.id if prior is not None else None
            if recipe.get("parent_program_id") != old_id or raw.get("program_id") != old_id:
                raise ValueError("the loaded parent execution program differs from the selection")
            old_weight = getattr(prior.module, "coefficients", None) if prior else None
            removed = old_weight.numel() if old_weight is not None else 0
            removed_bytes = (removed * old_weight.element_size()) if removed else 0
            plans.text.add_module("atlas_handoff", op)
            try:
                with handoff(plans.text, plans.first, plans.last, op) as transfer:
                    expected, edited_calls = witness(model, worker.device, probes, [1, 2])
                    child = state_sha256(model, chunk) if not pure else None
                    weight = op.coefficients.detach().cpu().contiguous()
                    if (
                        one_pass_witness(expected) != one_pass_witness(before)
                        or not transfer["transfers"]
                    ):
                        raise RuntimeError(
                            "first-pass logits changed or the transition did not execute"
                        )
            finally:
                delattr(plans.text, "atlas_handoff")
            specialized_calls = 0
            if pure:
                with handoff(plans.text, plans.first, plans.last, CarryStreams()):
                    specialized, specialized_calls = witness(model, worker.device, probes, [1, 2])
                if specialized != expected:
                    raise RuntimeError(
                        "raw residual streams did not match the measured affine program"
                    )
                child = state_sha256(model, chunk) if removed else raw["weight_digest"]
        added = 0 if pure else weight.numel()
        if state_sha256(model, chunk) != raw["weight_digest"]:
            raise RuntimeError("handoff trial changed parent")
    finally:
        worker.unload(spec)
    del loaded, model, plans, op
    gc.collect()
    counts = Counter(reflinked=0, copied=0, shared_tensor_files=0)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".atlas-handoff-", dir=dest.parent) as tmp:
        staged = Path(tmp) / dest.name
        replaced = {
            "config.json",
            "model.safetensors.index.json",
            ".atlas-loop-execution.json",
            ".atlas-compaction.json",
            ".atlas-compaction-program.json",
            ".atlas-handoff.json",
            ".atlas-handoff-program.json",
            "atlas_stream_handoff.py",
            ".git",
            ".cache",
            "__pycache__",
            ".download-receipt.json",
        }
        ix = json.loads((src / "model.safetensors.index.json").read_bytes())
        shard = "atlas-handoff.safetensors"
        owned = [k for k, s in ix["weight_map"].items() if s == shard]
        if removed:
            if owned != [path]:
                raise ValueError("stored predecessor coefficients do not own their declared shard")
            replaced.add(shard)
            del ix["weight_map"][path]
        elif path in ix["weight_map"] or (src / shard).exists():
            raise ValueError("handoff destination collides with a different source tensor")
        shutil.copytree(
            src,
            staged,
            copy_function=lambda a, b: copy_payload(
                a, b, counts, protocol.get("tensor_storage") == "shared_immutable"
            ),
            ignore=lambda p, names: set(names) & (replaced if Path(p) == src else {"__pycache__"}),
        )
        cfg = json.loads((src / "config.json").read_bytes())
        cfg["atlas_loop_handoff"] = {
            k: recipe[k] for k in ("format", "id", "first_layer", "last_layer")
        }
        cfg["atlas_loop_handoff"]["mode"] = "carry" if pure else "coefficients"
        if old_id is None:
            (staged / "modeling_atlas_handoff.py").write_text(wrapper(cfg), encoding="utf8")
        (staged / "atlas_stream_handoff.py").write_bytes(portable_core().encode("utf8"))
        put(staged / "config.json", cfg)
        if pure and not removed:
            _clone_file(
                src / "model.safetensors.index.json",
                staged / "model.safetensors.index.json",
                counts,
            )
        else:
            if not pure:
                save_file({path: weight}, str(staged / shard), metadata={"format": "pt"})
                ix["weight_map"][path] = shard
            if "total_size" in ix.get("metadata", {}):
                ix["metadata"]["total_size"] += added * weight.element_size() - removed_bytes
            put(staged / "model.safetensors.index.json", ix)
        profile_path = src / ".atlas-loop-execution.json"
        pipeline = json.loads(profile_path.read_bytes()) if profile_path.is_file() else {}
        certs = (
            list(pipeline.get("certificates", []))
            if pipeline.get("format") == "atlas-loop-execution-v2"
            else ([pipeline["certificate"]] if pipeline else [])
        )
        if recurrence and recurrence["selection"]["accepted"]:
            impl = recurrence["selection"]["recipe"]["implementation"]
            certs = [c for c in certs if c["recipe"]["implementation"] != impl]
            certs.append(
                dict(
                    accepted=True,
                    recipe=recurrence["selection"]["recipe"],
                    provenance=recurrence["provenance"],
                    evidence_sha256=digest(recurrence).removeprefix("sha256:"),
                )
            )
        recheck = [c for c in certs if c["recipe"].get("program_id", recipe["id"]) != recipe["id"]]
        certs = [c for c in certs if c not in recheck]
        if certs:
            put(
                staged / ".atlas-loop-execution.json",
                dict(
                    format="atlas-loop-execution-v2",
                    certificates=certs,
                    weight_digest=child,
                    fingerprint_chunk_bytes=chunk,
                ),
            )
        frozen = {"handoff": recipe}
        if recheck:
            frozen["parent_execution_certificates_to_remeasure"] = recheck
        if old_id is not None:
            frozen["parent"] = json.loads((src / ".atlas-handoff-program.json").read_bytes())
        for filename in (".atlas-compaction.json", ".atlas-compaction-program.json"):
            if (src / filename).is_file():
                frozen[filename] = json.loads((src / filename).read_bytes())
        put(staged / ".atlas-handoff-program.json", frozen)
        ss = registry.compose("hf", staged)
        actual = worker.load(ss)
        try:
            restored = state_sha256(actual.model, chunk)
            reloaded, loaded_calls = witness(actual.model, worker.device, probes, [1, 2])
            new_params = sum(p.numel() for p in actual.model.parameters())
            bound = actual.meta.get("loop_execution", {})
            if (
                restored != child
                or reloaded != expected
                or new_params != n_parent - removed + added
            ):
                raise RuntimeError(
                    "ordinary HF reload failed the weight, one-pass or two-pass full-logit witness"
                )
            if certs and any(
                bound.get("operators", {}).get(c["recipe"]["implementation"], {}).get("status")
                != "active"
                for c in certs
            ):
                raise RuntimeError("normal load did not activate each measured kernel")
        finally:
            worker.unload(ss)
            del actual
        manifest = dict(
            source=str(src),
            destination=str(dest),
            parent_digest=raw["weight_digest"],
            child_digest=child,
            recipe_id=recipe["id"],
            parameter=None if pure else path,
            specialization=cfg["atlas_loop_handoff"]["mode"],
            tensor_storage=protocol.get("tensor_storage", "independent"),
            parent_function_digest=digest({"weights": raw["weight_digest"], "handoff": old_id}),
            child_function_digest=digest({"weights": child, "handoff": recipe["id"]}),
            parent_parameters=n_parent,
            child_parameters=new_params,
            added_values=added,
            removed_values=removed,
            removed_tensor_bytes=removed_bytes,
            added_tensor_bytes=added * weight.element_size(),
            default_profile=bound,
            execution_to_remeasure=[c["recipe"]["implementation"] for c in recheck],
            portable_source_sha256=hashlib.sha256(
                (staged / "atlas_stream_handoff.py").read_bytes()
            ).hexdigest(),
            **counts,
        )
        put(staged / ".atlas-handoff.json", manifest)
        if dest.exists():
            raise FileExistsError(dest)
        staged.rename(dest)
    return dict(
        schema=schema_id("loop_efficiency"),
        action="handoff_export",
        model=registry.compose("hf", dest),
        baseline=dict(digest=raw["weight_digest"]),
        protocol=protocol,
        evidence=dict(manifest=manifest, parent=before, live_official=expected, reloaded=reloaded),
        selection=dict(recipe_id=recipe["id"], verified_load=True),
        resources=dict(
            windows=len(probes),
            decoder_forwards=first_calls + edited_calls + specialized_calls + loaded_calls,
            emitted_tokens=0,
            root_forwards=0,
        ),
        provenance=dict(manifest_sha256=raw["reference_corpus"]["sha256"]),
    )
