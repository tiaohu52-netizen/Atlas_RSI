"""Raw-bit undo journal for contiguous flat weight ranges, with bounded transfer tiles."""
import hashlib
import os
from pathlib import Path
import tempfile

import torch

from .paths import project_root


def open_disk():
    work = Path(os.environ.get("ATLAS_WORK") or project_root() / "work")
    directory = Path(os.environ.get("ATLAS_TMPDIR") or work / "tmp")
    directory.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryFile(dir=directory)


def tiles(view, elements):
    for i in range(0, view.numel(), elements):
        yield view[i:i + elements]


def store_bits(file, view, elements):
    h = hashlib.sha256()
    for part in tiles(view, elements):
        raw = part.detach().view(torch.uint8).cpu().numpy()
        if file.write(raw) != raw.nbytes:
            raise OSError("short write in weight journal")
        h.update(raw)
    return "sha256:" + h.hexdigest()


def originals(file, offset, view, elements):
    file.seek(offset)
    for part in tiles(view, elements):
        raw = bytearray(part.nbytes)
        if file.readinto(raw) != len(raw):
            raise OSError("truncated weight journal")
        yield part, torch.frombuffer(raw, dtype=view.dtype)
