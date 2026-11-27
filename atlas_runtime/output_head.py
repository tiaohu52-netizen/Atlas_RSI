"""Address returned token scores and observe which module visits supplied that exact tensor."""
from collections import Counter
from collections.abc import Mapping
from contextlib import ExitStack
from contextvars import ContextVar
from copy import copy
import dataclasses
import inspect
import weakref

import torch


def declared_head(model):
    getter = getattr(model, "get_output_embeddings", None)
    if callable(getter):
        try:
            return getter(), True
        except (AttributeError, NotImplementedError):
            pass
    return None, False


def registered_aliases(model):
    modules = list(model.named_modules())
    names = {id(m): path for path, m in modules}
    aliases = {}
    for parent, module in modules:
        # named_children() intentionally discards repeated registrations of the same module.
        children = getattr(module, "_modules", None)
        for key, child in (children.items() if isinstance(children, Mapping) else module.named_children()):
            path = f"{parent}.{key}" if parent else key
            canonical = names.get(id(child))
            if canonical is not None and canonical != path:
                aliases.setdefault(canonical, []).append(path)
    return aliases


def _child(obj, key):
    if isinstance(obj, Mapping) or isinstance(key, int):
        return obj[key]
    return getattr(obj, key)


def _scores(out, path, vocab, *, as_observation=False):
    value = out
    for key in path:
        try:
            value = _child(value, key)
        except (KeyError, AttributeError, IndexError, TypeError) as exc:
            raise ValueError(f"no token scores at output path {list(path)!r}") from exc
    if as_observation and not torch.is_tensor(value):
        value = torch.as_tensor(value)
    if not torch.is_tensor(value) or not value.is_floating_point() or value.ndim != 3:
        raise ValueError("token readout requires a [batch, position, vocabulary] score tensor")
    if vocab is not None and value.shape[-1] != vocab:
        raise ValueError(f"output width {value.shape[-1]} differs from vocabulary {vocab}")
    return value


def _replace(obj, path, value):
    if not path:
        return value
    key, *rest = path
    new = _replace(_child(obj, key), rest, value)
    if isinstance(obj, tuple):
        if hasattr(obj, "_fields"):
            return obj._replace(**{obj._fields[key] if isinstance(key, int) else key: new})
        items = list(obj)
        items[key] = new
        return tuple(items)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type) and not isinstance(obj, Mapping):
        return dataclasses.replace(obj, **{key: new})
    changed = copy(obj)
    if changed is obj:
        raise TypeError("returned output container cannot isolate the edited scores")
    if isinstance(obj, (Mapping, list)):
        changed[key] = new
    else:
        setattr(changed, key, new)
    return changed


def _path(binding):
    path = binding.get("output_path", ["logits"])
    if not isinstance(path, (list, tuple)) or any(type(k) not in (str, int) for k in path):
        raise ValueError("output_path must contain string fields or integer indices")
    return tuple(path)


def observe(model, manifest, binding, device):
    """One caller-requested forward. A matching identity is scoped to this input and visit."""
    path = _path(binding)
    inputs = {k: torch.as_tensor(v, device=device) if isinstance(v, (tuple, list)) else v
              for k, v in binding["inputs"].items()}
    visits, values, unavailable = Counter(), [], []
    def hook(name):
        def record(module, args, out):
            visits[name] += 1
            if torch.is_tensor(out):
                values.append((name, visits[name], weakref.ref(out)))
        return record
    call = model if callable(model) else getattr(model, "forward", None)
    if not callable(call):
        raise NotImplementedError("needs_backend: a callable forward to observe the returned scores")
    named = getattr(model, "named_modules", None)
    with ExitStack() as scope, torch.inference_mode():
        for name, module in named() if callable(named) else ():
            if name:
                try:
                    handle = module.register_forward_hook(hook(name))
                except (RuntimeError, TypeError, NotImplementedError) as exc:
                    unavailable.append(dict(module=name, reason=str(exc)))
                else:
                    scope.callback(handle.remove)
        out = call(**inputs)
    vocab = binding.get("vocab_size", manifest.get("capabilities", {}).get("vocab_size"))
    if torch.is_tensor(out) and "output_path" not in binding and declared_head(model)[0] is not None:
        path = ()
    scores = _scores(out, path, vocab, as_observation=True)
    observed = dict(output_path=list(path), shape=list(scores.shape), dtype=str(scores.dtype),
                matching_visits=[dict(module=n, visit=i) for n, i, ref in values if ref() is scores],
                criterion="same tensor object as returned scores on this forward", n_forward=1,
                training=getattr(model, "training", None))
    if unavailable:
        observed["unobserved_modules"] = unavailable
    return observed


def attach_token_intervention(model, manifest, binding, transform, active):
    """Edit only returned scores; preserve a native label loss when its declared head is used exactly once."""
    path = _path(binding)
    vocab = binding.get("vocab_size", (manifest or {}).get("capabilities", {}).get("vocab_size"))
    head, _ = declared_head(model)
    target = binding.get("source_visit")
    visit = None
    if target is not None:
        if not isinstance(target, Mapping) or not isinstance(target.get("module"), str):
            raise ValueError("source_visit needs a module path and a positive visit number")
        visit = target.get("visit")
        if type(visit) is not int or visit < 1:
            raise ValueError("source_visit needs a positive visit number")
        head = model.get_submodule(target["module"])
    can_generate = getattr(model, "can_generate", None)
    if head is None and "output_path" not in binding and callable(can_generate) and not can_generate():
        raise ValueError("model exposes no token readout; supply a measured output_path and token vocabulary")
    frames = ContextVar("token_intervention_frames", default=())
    try:
        signature = inspect.signature(model.forward)
    except (TypeError, ValueError):
        signature = None

    def begin(module, args, kwargs):
        labels = kwargs.get("labels")
        if labels is None and args and signature is not None and "labels" in signature.parameters:
            labels = signature.bind_partial(*args, **kwargs).arguments.get("labels")
        frame = dict(internal=labels is not None, edited=None, visits=0)
        frames.set((*frames.get(), frame))

    def inside(module, args, out):
        stack = frames.get()
        if not stack or not stack[-1]["internal"] or not active():
            return
        frame = stack[-1]
        frame["visits"] += 1
        if visit is not None and frame["visits"] != visit:
            return
        if frame["edited"] is not None:
            raise NotImplementedError("needs_backend: native loss visits the declared output head more than once")
        scores = _scores(out, (), vocab)
        frame["edited"] = transform(scores.clone())
        return frame["edited"]

    def finish(module, args, out):
        stack = frames.get()
        if not stack:
            return
        frame = stack[-1]
        frames.set(stack[:-1])
        if out is None or not active():
            return
        selected = () if torch.is_tensor(out) and "output_path" not in binding and head is not None else path
        scores = _scores(out, selected, vocab)
        if frame["edited"] is not None:
            if scores is not frame["edited"]:
                raise NotImplementedError("needs_backend: verify how the native loss and scores use this output head")
            return out
        loss = out.get("loss") if isinstance(out, Mapping) else getattr(out, "loss", None)
        if loss is not None:
            raise NotImplementedError("needs_backend: bind the scores before native loss evaluation or score the edited output externally")
        return _replace(out, selected, transform(scores.clone()))

    with ExitStack() as cleanup:
        handles = []
        def keep(h):
            handles.append(h)
            cleanup.callback(h.remove)
        keep(model.register_forward_pre_hook(begin, with_kwargs=True))
        if isinstance(head, torch.nn.Module) and head is not model:
            keep(head.register_forward_hook(inside))
        keep(model.register_forward_hook(finish, always_call=True))
        cleanup.pop_all()
    return handles
