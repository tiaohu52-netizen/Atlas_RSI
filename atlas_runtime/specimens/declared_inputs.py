"""Compose examples from input names and dimensions declared by an eager model and its submodels."""
import math
import random

import torch


def examples(model, names, options):
    if not isinstance(model, torch.nn.Module) or isinstance(model, torch.jit.ScriptModule):
        return None
    declarations = {}
    for part in model.modules():
        name = getattr(part, "main_input_name", None)
        config = getattr(part, "config", None)
        if name not in names or config is None or name in declarations:
            continue
        extent = getattr(config, "image_size", None)
        if extent is not None:
            conv = next((m for m in part.modules() if hasattr(m, "in_channels") and
                         torch.is_tensor(getattr(m, "weight", None)) and m.weight.ndim > 2), None)
            if conv is not None:
                if isinstance(extent, int):
                    extent = [extent]*(conv.weight.ndim-2)
                if isinstance(extent, (list, tuple)) and all(type(n) is int and n>0 for n in extent):
                    declarations[name] = ((1,conv.in_channels,*extent), conv.weight.dtype, None)
                    continue
        vocab = getattr(config, "vocab_size", None)
        if type(vocab) is int and vocab>0:
            length = options.get("positions",4)
            bound = getattr(config, "max_position_embeddings", None)
            if type(length) is not int or length < 1:
                raise ValueError("positions must be a positive integer")
            if type(bound) is int and bound > 0:
                length = min(length, bound)
            declarations[name] = ((1,length), torch.long, vocab)
    if not any(alphabet is None for _,_,alphabet in declarations.values()):
        return None
    cap = options.get("max_input_elements")
    if cap is not None and (type(cap) is not int or sum(math.prod(s) for s,_,_ in declarations.values())>cap):
        raise ValueError("declared input dimensions exceed max_input_elements")
    rng = random.Random(options.get("seed",0))
    base, other = {}, {}
    for name in names:
        if name not in declarations:
            continue
        shape, dtype, alphabet = declarations[name]
        if alphabet is None:
            a = torch.zeros(shape, dtype=dtype)
            b = torch.ones_like(a)
        else:
            ids = [rng.randrange(alphabet) for _ in range(math.prod(shape))]
            alt = [(v+rng.randrange(1,alphabet)) % alphabet for v in ids] if alphabet>1 else ids
            a,b = (torch.tensor(seq,dtype=dtype).reshape(shape) for seq in (ids,alt))
        base[name],other[name]=a,b
    return base,other,"declared submodel inputs and dimensions"
