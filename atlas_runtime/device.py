"""Resolve an explicitly selected device or ask the installed Torch backend."""

import os


def resolve_device(name=None):
    selected = name or os.environ.get("ATLAS_DEVICE")
    if selected and selected != "auto":
        return selected
    try:
        import torch
    except ImportError:
        return "cpu"
    accelerator = getattr(torch, "accelerator", None)
    if accelerator is not None and accelerator.is_available():
        return accelerator.current_accelerator().type
    return "cuda" if torch.cuda.is_available() else "cpu"
