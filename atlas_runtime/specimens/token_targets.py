"""Teacher-forced probabilities at the input positions paired with each selected output."""
import torch

from .readouts import child


def _get(tree, path):
    for item in path:
        tree = child(tree, item)
    return tree


def token_readings(raw, inputs, targets):
    results = {}
    for target in targets:
        name, offset = target["name"], target["offset"]
        if not isinstance(name, str) or not name or name in results or type(offset) is not int:
            raise ValueError("token targets require distinct names and integer position offsets")
        logits = torch.as_tensor(_get(raw, target["output_path"]))
        ids = torch.as_tensor(_get(inputs, target["input_path"]), device=logits.device)
        if "head_index" in target:
            logits = logits.select(target["head_axis"], target["head_index"])
        logits = logits.movedim((target.get("position_axis",-2),target.get("vocab_axis",-1)), (-2,-1))
        if not logits.is_floating_point() or ids.is_floating_point() or ids.is_complex() or ids.dtype == torch.bool:
            raise ValueError("teacher forcing requires floating logits and integer target IDs")
        if logits.shape[:-2] != ids.shape[:-1]:
            raise ValueError("logits and target IDs have different batch dimensions")
        lo, hi = max(0,-offset), min(logits.shape[-2],ids.shape[-1]-offset)
        if hi <= lo:
            raise ValueError(f"no paired positions for {name} at offset {offset}")
        scores = logits[...,lo:hi,:].double()
        labels = ids[...,lo+offset:hi+offset].long().unsqueeze(-1)
        results[name] = scores.gather(-1,labels).squeeze(-1) - torch.logsumexp(scores, dim=-1)
    return results
