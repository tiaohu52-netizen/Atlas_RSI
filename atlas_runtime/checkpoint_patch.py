"""Materialize a resident Atlas patch as a new loadable local safetensors checkpoint."""

from __future__ import annotations

import base64
import errno
import gc
import hashlib
import json
import mmap
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile

import numpy as np

from .adapters import registry
from .live_generation import LiveGeneration
from .model_identity import state_sha256
from .weights import read_safetensors_index


def _clone_file(src, dest, counts):
    if sys.platform.startswith("linux"):
        import fcntl

        with open(src, "rb") as reader, open(dest, "xb") as writer:
            try:
                fcntl.ioctl(writer, 0x40049409, reader.fileno())  # FICLONE, independent inode
            except OSError as exc:
                if exc.errno not in (
                    errno.EOPNOTSUPP,
                    errno.ENOTTY,
                    errno.EINVAL,
                    errno.EXDEV,
                    errno.ENOSYS,
                ):
                    raise
            else:
                counts["reflinked"] += 1
                return dest
    shutil.copyfile(src, dest)
    counts["copied"] += 1
    return dest


def _write_block(parent, staged, entry):
    if os.path.samefile(parent, staged):
        raise RuntimeError("refusing to modify storage shared by hard link")
    header = read_safetensors_index(str(staged))[entry["parameter"]]
    dtypes = {
        "torch.bfloat16": ("BF16", 2),
        "torch.float16": ("F16", 2),
        "torch.float32": ("F32", 4),
        "torch.float64": ("F64", 8),
    }
    fmt, size = dtypes[entry["dtype"]]
    h, w = header["shape"]
    r0, r1 = entry["rows"]
    c0, c1 = entry["cols"]
    start, stop = header["data_offsets"]
    if (
        header["dtype"] != fmt
        or not (0 <= r0 < r1 <= h and 0 <= c0 < c1 <= w)
        or stop - start != h * w * size
    ):
        raise ValueError("patch differs from the physical checkpoint frame")
    data = base64.b64decode(entry["data"], validate=True)

    def sha(raw):
        return "sha256:" + hashlib.sha256(raw).hexdigest()

    if len(data) != (r1 - r0) * (c1 - c0) * size or sha(data) != entry["after_digest"]:
        raise ValueError("patch payload does not match the acknowledged weight bytes")
    dtype = np.dtype("<u" + str(size))
    with staged.open("r+b") as file:
        offset = 8 + struct.unpack("<Q", file.read(8))[0] + start
        with mmap.mmap(file.fileno(), 0) as mapping:
            matrix = np.ndarray((h, w), dtype=dtype, buffer=mapping, offset=offset)
            block = matrix[r0:r1, c0:c1]
            if sha(block.tobytes()) != entry["before_digest"]:
                raise ValueError("stored parent block differs from the trialled resident parent")
            block[:] = np.frombuffer(data, dtype=dtype).reshape(block.shape)
            if sha(block.tobytes()) != entry["after_digest"]:
                raise RuntimeError("stored child bytes differ from the accepted resident patch")
            del block, matrix
            mapping.flush()
        os.fsync(file.fileno())


def export(worker, source, destination, patch, chunk):
    source, destination = Path(source).resolve(strict=True), Path(destination).resolve()
    if destination == source or source in destination.parents or destination.exists():
        raise ValueError("export needs a new checkpoint directory outside the parent")
    if getattr(worker, "_live_generation", None) is not None:
        raise ValueError("checkpoint materialization requires a dedicated worker")
    index_path = source / "model.safetensors.index.json"
    index = (
        json.loads(index_path.read_text(encoding="utf8"))["weight_map"]
        if index_path.exists()
        else {}
    )
    blocks = patch["blocks"]
    budget = sum(len(base64.b64decode(b["data"], validate=True)) for b in blocks)
    parent_spec = registry.compose("hf", source)
    loaded = worker.load(parent_spec)
    try:
        # No forward is required to apply and fingerprint an offered program.
        live = LiveGeneration(
            "checkpoint-export",
            parent_spec,
            loaded,
            worker.device,
            [],
            None,
            False,
            fingerprint_chunk_bytes=chunk,
        )
        live.restore(patch, budget)
        expected = state_sha256(loaded.model, chunk)
        del live
    finally:
        worker.unload(parent_spec)
        del loaded
        gc.collect()
    counts = {"reflinked": 0, "copied": 0}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".atlas-child-", dir=destination.parent) as tmp:
        staging = Path(tmp) / destination.name
        shutil.copytree(
            source,
            staging,
            copy_function=lambda a, b: _clone_file(a, b, counts),
            ignore=shutil.ignore_patterns(
                ".git", ".cache", "__pycache__", ".download-receipt.json", ".atlas-patch.json"
            ),
        )
        for b in blocks:
            shard = index[b["parameter"]] if index else "model.safetensors"
            if Path(shard).name != shard:
                raise ValueError("unsupported shard path in checkpoint index")
            _write_block(source / shard, staging / shard, b)
        spec = registry.compose("hf", staging)
        child = worker.load(spec)
        try:
            actual = state_sha256(child.model, chunk)
        finally:
            worker.unload(spec)
            del child
        if actual != expected:
            raise RuntimeError(
                "reloaded checkpoint differs from the complete edited resident state"
            )
        manifest = {
            "source": str(source),
            "destination": str(destination),
            "parent_digest": patch["base_model_digest"],
            "child_digest": actual,
            "expected_resident_digest": expected,
            "patch_id": patch["id"],
            "changed_parameters": [b["parameter"] for b in blocks],
            **counts,
            "forwards": 0,
        }
        (staging / ".atlas-patch.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf8"
        )
        if destination.exists():
            raise FileExistsError(destination)
        staging.rename(destination)
    return manifest
