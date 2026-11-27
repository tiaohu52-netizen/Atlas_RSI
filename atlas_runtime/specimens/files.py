"""Publish immutable model bytes under their content digest."""
import hashlib
import os
from pathlib import Path
import tempfile


def save_bytes(directory, data, suffix):
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    path = root / (hashlib.sha256(data).hexdigest() + suffix)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"stored specimen differs at {path}")
        return str(path)
    temp = tempfile.NamedTemporaryFile(dir=root, delete=False)
    try:
        with temp:
            temp.write(data)
        os.replace(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)
    return str(path)
