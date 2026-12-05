"""Export a mixed-precision checkpoint: certified int8 expressions as first-class tensors.

The destination keeps every source tensor (a normal HF load still works and the
parent execution profile stays valid) and adds one sidecar file holding the
certified per-output-row int8 values and FP32 scales for the adopted groups,
plus a declaration binding them to the implementation identity and the adoption
evidence. A quant-aware runtime mounts the sidecar in place of the BF16 weights;
the adoption study measured the resulting resident byte savings and paired
quality and timing on frozen panels.
"""

import json
import os
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .adapters import registry
from .contract.generated import schema_id
from .group_quant import deployment_group
from .loop_quant_kernel import _quantize, implementation_identity


def _matched_parameters(index, patterns):
    names = [k for k in index if k.rpartition(".")[2] == "weight"
             and any(pattern in k.rpartition(".")[0] for pattern in patterns)]
    if not names:
        raise ValueError(f"quant export patterns {patterns!r} matched no tensor")
    return sorted(names)


def export(worker, raw, protocol, adopt_report, *, evidence_path=None):
    if not adopt_report["selection"]["accepted"]:
        raise ValueError("quant export needs adopted groups")
    accepted = set(adopt_report["selection"]["accepted"])
    declared = {g["name"] for g in protocol["groups"]}
    if len(declared) != len(protocol["groups"]) or not declared or declared - accepted:
        raise ValueError(f"groups not adopted by the measured study: {sorted(declared - accepted)}")
    if (adopt_report["action"] != "quant_adopt" or adopt_report["baseline"]["digest"] != raw["weight_digest"]
            or adopt_report["baseline"].get("program_id") != raw.get("program_id")):
        raise ValueError("quantization study refers to a different parent or program")
    tested = {g["name"]: g for g in adopt_report["protocol"]["groups"]}
    observations = {g["name"]: g for g in adopt_report["evidence"]["groups"]}
    if len(declared) > 1 and (declared != tested.keys() or adopt_report["evidence"]["joint"]["accepted"] is not True):
        raise ValueError("this combination of quantized groups has no accepted joint measurement")
    widths_by_name = {g["name"]: deployment_group(g) for g in protocol["groups"]}
    if len(set(widths_by_name.values())) > 1 and adopt_report["evidence"]["joint"].get("groups") != widths_by_name:
        raise ValueError("mixed grids require the per-group widths used in the accepted joint measurement")
    src = Path(registry.declared_location("hf", raw["model"])).resolve(strict=True)
    dest = Path(protocol["destination"]).resolve()
    if dest.exists() or src in dest.parents or dest in src.parents:
        raise ValueError("quant export needs an unused, separate checkpoint directory")
    index_path = src / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_bytes())["weight_map"]
    else:
        with safe_open(str(src / "model.safetensors"), framework="pt") as shard:
            index = dict.fromkeys(shard.keys(), "model.safetensors")
    tensors = []
    sidecar = {}
    sidecar_bytes = 0
    parent_bytes = 0
    for declaration in protocol["groups"]:
        group = declaration["name"]
        if declaration["modules"] != tested[group]["modules"]:
            raise ValueError(f"export changed the measured patterns for {group!r}")
        names = _matched_parameters(index, tested[group]["modules"])
        measured = observations[group]
        if len(names) != measured["modules"] or ("parameters" in measured and names != measured["parameters"]):
            raise ValueError(f"export differs from the measured module set for {group!r}")
        before = parent_bytes - sidecar_bytes
        group_size = widths_by_name[group]
        # Old adoption receipts enacted the name convention even when a format was requested.
        if group_size != measured.get("group", deployment_group({"name": group})):
            raise ValueError(f"export differs from the measured integer grid for {group!r}")
        for parameter in names:
            with safe_open(str(src / index[parameter]), framework="pt") as shard:
                W = shard.get_tensor(parameter)
            if W.dim() != 2 or W.dtype != torch.bfloat16:
                raise NotImplementedError("needs_backend: two-dimensional BF16 source tensor")
            q, scale = _quantize(W, group=group_size)
            q_name = "atlas_quant." + parameter + ".q"
            s_name = "atlas_quant." + parameter + ".s"
            if q_name in sidecar:
                raise ValueError(f"quantization groups repeat {parameter!r}")
            sidecar[q_name] = q
            sidecar[s_name] = scale
            sidecar_bytes += q.numel() + scale.numel() * 4
            parent_bytes += W.numel() * 2
            tensors.append(
                dict(
                    parameter=parameter,
                    q=q_name,
                    s=s_name,
                    shape=list(W.shape),
                    output_rows=q.shape[0],
                    bf16_bytes=W.numel() * 2,
                    int8_bytes=q.numel() + scale.numel() * 4,
                    group=group_size,
                )
            )
            del W
        if parent_bytes - sidecar_bytes - before != measured["declared_bytes"]:
            raise ValueError(f"export byte count differs from adoption for {group!r}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile_dir(dest.parent) as staged:
        staged_dir = staged / dest.name
        staged_dir.mkdir(parents=True, exist_ok=True)
        copied = 0
        linked = 0
        for entry in sorted(src.iterdir()):
            if entry.name in (".git", "__pycache__", "atlas-quant.safetensors", ".atlas-quantization.json"):
                continue
            target = staged_dir / entry.name
            if entry.is_symlink():
                os.symlink(os.path.relpath(entry.resolve(strict=True), dest) if not os.path.isabs(os.readlink(entry))
                           else os.readlink(entry), target, target_is_directory=entry.is_dir())
                linked += 1
            elif entry.is_file():
                try:
                    os.link(entry, target)
                    linked += 1
                except OSError:
                    shutil.copy2(entry, target)
                    copied += 1
            else:
                shutil.copytree(entry, target, symlinks=True)
        save_file(sidecar, str(staged_dir / "atlas-quant.safetensors"))
        with safe_open(str(staged_dir / "atlas-quant.safetensors"), framework="pt") as stored:
            if set(stored.keys()) != sidecar.keys() or any(not torch.equal(stored.get_tensor(k), v)
                                                          for k, v in sidecar.items()):
                raise ValueError("saved quantization sidecar differs from the computed expression")
        widths = {entry["group"] for entry in tensors}
        default_group = next(iter(widths)) if len(widths) == 1 else 1
        implementation = {1: "w8a16_row_bf16_dequant", 32: "w8a16_group32_bf16_dequant"}.get(default_group)
        declaration = dict(
            format="atlas-mixed-precision-v1",
            implementation=implementation if len(widths) == 1 and implementation else "w8a16_grouped_bf16_dequant",
            group=default_group,
            implementation_sha256=implementation_identity(),
            source=str(src),
            source_weight_digest=raw["weight_digest"],
            program_id=raw.get("program_id"),
            groups=[g["name"] for g in protocol["groups"]],
            tensors=tensors,
            parent_bf16_bytes=parent_bytes,
            sidecar_int8_bytes=sidecar_bytes,
            adopt_evidence_sha256=_digest(adopt_report).removeprefix("sha256:"),
            adopt_report=evidence_path,
            note="A quant-aware runtime mounts these int8 expressions in place of the BF16 weights and frees the BF16 tensors, as measured in the adoption study; the BF16 tensors stay for a normal HF load.",
        )
        (staged_dir / ".atlas-quantization.json").write_text(
            json.dumps(declaration, ensure_ascii=False, indent=1), encoding="utf8"
        )
        staged_dir.rename(dest)
    return dict(
        schema=schema_id("loop_efficiency"),
        action="quant_export",
        model=raw["model"],
        baseline=dict(digest=raw["weight_digest"], program_id=raw.get("program_id")),
        protocol=protocol,
        evidence=dict(
            manifest=dict(
                destination=str(dest),
                tensors=len(tensors),
                parent_bf16_bytes=parent_bytes,
                sidecar_int8_bytes=sidecar_bytes,
                prospective_resident_bytes_freed=parent_bytes - sidecar_bytes,
                hardlinked_files=linked,
                copied_files=copied,
                source=str(src),
                implementation_sha256=implementation_identity(),
                adopt_evidence_sha256=_digest(adopt_report).removeprefix("sha256:"),
            ),
            declaration=declaration,
        ),
        selection=dict(
            sidecar_verified=True,
            groups=[g["name"] for g in protocol["groups"]],
        ),
        resources=dict(
            windows=0,
            decoder_forwards=0,
            root_forwards=0,
            emitted_tokens=0,
        ),
        provenance=dict(
            device="cpu",
            manifest_sha256=raw["reference_corpus"]["sha256"]
            if isinstance(raw.get("reference_corpus"), dict)
            else None,
        ),
    )


class tempfile_dir:
    """A named temporary directory that survives the with block's move."""

    def __init__(self, parent):
        import tempfile

        self._ctx = tempfile.TemporaryDirectory(prefix=".atlas-quant-", dir=parent)

    def __enter__(self):
        return Path(self._ctx.__enter__())

    def __exit__(self, *args):
        return self._ctx.__exit__(*args)


def _digest(report):
    from .cooperative_lineage import digest

    return digest(report)
