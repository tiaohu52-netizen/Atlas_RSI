"""Observe a returned affine score tensor and a token-callable producer of its input."""
from collections import Counter
from contextlib import ExitStack
import inspect
import weakref

import torch

from .output_head import observe
from .specimens.readouts import leaves
from .stream_training_loss import _inputs


def _same_view(a, b):
    return (torch.is_tensor(a) and torch.is_tensor(b) and a.device == b.device and a.dtype == b.dtype and
            a.layout == b.layout == torch.strided and a.shape == b.shape and a.stride() == b.stride() and
            a.storage_offset() == b.storage_offset() and a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr())


def discover_affine(model, control, output_path=None):
    kwargs, _, _, _ = _inputs(model,control)
    ids = kwargs["input_ids"]
    try:
        if "use_cache" in inspect.signature(model.forward).parameters:
            kwargs["use_cache"]=False
    except (ValueError,TypeError):
        pass
    visits, links, producers = Counter(), {}, []
    def record(name):
        def observed(module, args, kw, output):
            visits[name] += 1
            try:
                arguments = inspect.signature(module.forward).bind(*args, **kw).arguments
            except (ValueError, TypeError):
                return
            if type(module) is torch.nn.Linear:
                input_value = arguments.get("input")
                links[name,visits[name]] = [
                    dict(backbone=path, hidden=leaf, head=name, input_style=style, body_options=options)
                    for path,leaf,style,options,ref in producers if _same_view(input_value,ref())
                ]
            if not any(_same_view(value,ids) for value in arguments.values()):
                return
            # Preserve the observed calling convention. Tensor auxiliaries computed by the
            # surrounding model cannot be reconstructed just from an input_ids keyword.
            positional = len(args) == 1 and _same_view(args[0],ids)
            named = not args and _same_view(kw.get("input_ids"),ids)
            if not (positional or named):
                return
            options = {}
            for key,value in kw.items():
                if key == "input_ids" or (key == "attention_mask" and _same_view(value,kwargs.get(key))):
                    continue
                if value is None or type(value) in (int,float,bool,str):
                    options[key]=value
                else:
                    return
            for leaf,t in leaves(output):
                if torch.is_tensor(t) and t.is_floating_point() and t.ndim == 3 and t.shape[:2] == ids.shape:
                    producers.append((name,list(leaf),"positional" if positional else "named",options,weakref.ref(t)))
        return observed
    with ExitStack() as hooks:
        for name,module in model.named_modules():
            if name:
                hooks.callback(module.register_forward_hook(record(name),with_kwargs=True).remove)
        binding={"inputs":kwargs}
        if output_path is not None:
            binding["output_path"]=output_path
        reading = observe(model,{},binding,ids.device)
    candidates = []
    for visit in reading["matching_visits"]:
        for candidate in links.get((visit["module"],visit["visit"]),()):
            if candidate not in candidates:
                candidates.append(candidate)
    reading["matching_affine_paths"] = candidates
    # When a wrapper returns its child's tensor unchanged, prefer retaining the wrapper's
    # surrounding program. Unrelated producers remain ambiguous.
    reading["affine_paths"] = [c for c in candidates if not any(
        c["head"] == outer["head"] and c["backbone"].startswith(outer["backbone"]+".")
        for outer in candidates)]
    return reading
