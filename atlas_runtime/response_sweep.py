"""Reversible, caller-selected model interventions for native-loss measurements.

Only model execution lives here. Sensitivity, loss differences, uncertainty and
ranking belong to Atlas computation documents, not to this L1 producer.
"""
from contextlib import contextmanager
import math


@contextmanager
def intervention(model, arm):
    import torch

    kind = arm.get("kind", "baseline")
    state = {"hits": 0, "parameter_count": 0}
    if kind == "baseline":
        yield state
        return
    if kind == "scale_parameters":
        params = dict(model.named_parameters())
        names = arm["parameters"]
        factor = float(arm["factor"])
        if not names or len(set(names)) != len(names) or not math.isfinite(factor):
            raise ValueError("require unique nonempty parameter names and finite factor")
        for name in names:
            if name not in params or not params[name].is_floating_point():
                raise ValueError("unknown/nonfloating parameter: " + name)
        saved = []
        try:
            with torch.no_grad():
                for name in names:
                    weight = params[name]
                    before = weight.detach().clone()
                    saved.append((weight, before))
                    weight.copy_((before.float() * factor).to(weight.dtype))
                    state["parameter_count"] += weight.numel()
                    state["hits"] += 1
            yield state
        finally:
            with torch.no_grad():
                for weight, before in saved:
                    weight.copy_(before)
        return
    if kind == "repeat_residual":
        module = dict(model.named_modules())[arm["module"]]
        alpha = float(arm["alpha"])
        repeats = arm.get("extra_passes", 1)
        if not math.isfinite(alpha) or isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
            raise ValueError("require finite alpha and positive integer extra_passes")
        original = module.forward
        had_instance_forward = "forward" in module.__dict__

        def forward(*args, **kwargs):
            if any(kwargs.get(k) is not None for k in ("past_key_values", "past_key_value")) or kwargs.get("use_cache"):
                raise ValueError("repeat_residual requires cache-free execution")
            if not args or not torch.is_tensor(args[0]):
                raise TypeError("repeat_residual requires positional hidden-state tensor")
            hidden = original(*args, **kwargs)
            if not torch.is_tensor(hidden) or hidden.shape != args[0].shape:
                raise TypeError("repeat_residual requires tensor-to-tensor residual module")
            for _ in range(repeats):
                proposal = original(hidden, *args[1:], **kwargs)
                hidden = hidden + alpha * (proposal - hidden)
                state["hits"] += 1
            return hidden

        module.forward = forward
        try:
            yield state
        finally:
            if had_instance_forward:
                module.forward = original
            else:
                del module.forward
        return
    raise ValueError("unknown intervention kind: " + str(kind))


def native_losses(model, cases, device, forward_kwargs):
    """Read loss returned by the model; labels and their mask come from inputs."""
    import torch

    if forward_kwargs.get("use_cache", False):
        raise ValueError("response sweep requires use_cache=False")
    readings = []
    with torch.inference_mode():
        for case in cases:
            ids = case["input_ids"]
            labels = case["labels"]
            if len(ids) != len(labels) or len(ids) < 2 or not any(x != -100 for x in labels[1:]):
                raise ValueError("invalid or empty shifted labels: " + case["id"])
            output = model(input_ids=torch.tensor([ids], device=device),
                           labels=torch.tensor([labels], device=device),
                           **forward_kwargs)
            loss = output.loss
            if loss is None or loss.numel() != 1 or not torch.isfinite(loss).item():
                raise ValueError("model did not return a finite scalar native loss")
            readings.append(loss.item())
    return readings
