"""Identify an undeclared local HF architecture from the tensors actually stored."""

from copy import deepcopy
from pathlib import Path


def class_from_weights(config, directory):
    import torch
    import transformers
    from transformers.models.auto import modeling_auto
    from ..weights import source_from_path

    if not Path(directory).is_dir():
        return None
    try:
        source = source_from_path(str(directory))
    except ValueError:
        return None
    if source.kind != "safetensors":
        return None
    if source.meta.get("missing_shards"):
        raise ValueError(f"incomplete checkpoint inventory: {source.meta['missing_shards']}")
    stored = {name: tuple(info["shape"]) for name, info in source.tensors.items()}
    names = set()
    for registry_name, mapping in vars(modeling_auto).items():
        if registry_name.endswith("_MAPPING_NAMES") and isinstance(mapping, dict):
            registered = mapping.get(config.model_type, ())
            if registered:
                names.update([registered] if isinstance(registered, str) else registered)
    matches = set()
    for name in sorted(names):
        try:
            cls = getattr(transformers, name)
            # Compare keys, shapes and tied parameters without allocating model weights.
            with torch.random.fork_rng(devices=[]), torch.device("meta"):
                expected = cls(deepcopy(config)).state_dict(keep_vars=True)
        except (AttributeError, ImportError, TypeError, ValueError, OSError, RuntimeError):
            continue
        if any(k not in expected or tuple(expected[k].shape) != dims for k, dims in stored.items()):
            continue
        if {id(expected[k]) for k in stored} == {id(v) for v in expected.values()}:
            matches.add(cls)
    if len(matches) == 1:
        return matches.pop()
    classes = sorted(cls.__name__ for cls in matches)
    raise NotImplementedError(f"needs_backend: checkpoint does not declare its architecture; "
                              f"classes matching all stored tensor names and shapes: {classes}")
