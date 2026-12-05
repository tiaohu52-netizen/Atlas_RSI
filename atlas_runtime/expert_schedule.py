"""Caller-declared expert/depth schedules on a replaceable residual ModuleList.

No router is inferred, and no architecture is guessed. The caller supplies the
stack path, each source module (or declared external bridge), residual step size,
optional step-scoped intervention, and attributes the outer model reads from a layer.
Cache is forbidden because physical layers may be reused at different virtual depths.
The original stack is restored even after failures.
"""
from contextlib import contextmanager
import math


def layer_stack(model, path=None):
    """Resolve an explicit module list or the unique outermost list on the model."""
    import torch

    if path is None:
        outer = []
        for name, module in model.named_modules():
            if name and isinstance(module, torch.nn.ModuleList) and not any(
                name.startswith(parent + ".") for parent in outer
            ):
                outer.append(name)
        if len(outer) != 1:
            raise ValueError(f"select stack_path from the model's module lists: {outer}")
        path = outer[0]
    prefix, _, field = path.rpartition(".")
    parent = model.get_submodule(prefix) if prefix else model
    stack = getattr(parent, field)
    if not isinstance(stack, torch.nn.ModuleList):
        raise TypeError("stack_path must identify a ModuleList")
    return path, parent, field, stack


@contextmanager
def scheduled_stack(shell, experts, stack_path, sequence, attributes,
                    trace=None, attention_state=None, bridges=None):
    import torch

    if not sequence:
        raise ValueError("expert schedule must be nonempty")
    _, parent, field, original = layer_stack(shell, stack_path)
    bridges = bridges or {}
    state = {
        "layer_calls": 0,
        "expert_calls": {name: 0 for name in experts},
        "bridge_calls": {name: 0 for name in bridges},
        "depth": len(sequence),
        "intervene_hits": 0,
    }
    memory = None
    if attention_state:
        from .loop_attention_state import LoopAttentionState
        memory = LoopAttentionState(attention_state)
        state["attention_state"] = memory.receipt
    trace = trace or {}
    indices = set(trace.get("indices", []))
    positions = trace.get("positions", [-1])
    if any(not isinstance(i, int) or i < 0 or i >= len(sequence) for i in indices):
        raise ValueError("trace indices must name virtual steps in this schedule")
    if indices:
        state["trace"] = {str(i): [] for i in sorted(indices)}

    has_interventions = any("intervene" in spec and spec["intervene"] is not None for spec in sequence)
    iv_mod = None
    if has_interventions:
        from . import intervention as iv_mod

    class Step(torch.nn.Module):
        def __init__(self, index, spec):
            super().__init__()
            self.spec = spec
            self.index = index
            self.alpha = float(spec.get("alpha", 1.0))
            self.input_scale = float(spec.get("input_scale", 1.0))
            if not math.isfinite(self.alpha):
                raise ValueError("step alpha must be finite")
            if not math.isfinite(self.input_scale):
                raise ValueError("step input_scale must be finite")

            if "bridge" in spec:
                if "expert" in spec or "module" in spec:
                    raise ValueError("schedule step cannot specify both 'bridge' and 'expert'/'module'")
                bname = spec["bridge"]
                if bname not in bridges:
                    raise KeyError("unknown bridge in schedule: %r" % (bname,))
                self.is_bridge = True
                self.bridge_name = bname
                self.expert_name = None
                self.source = bridges[bname]
            else:
                self.is_bridge = False
                self.bridge_name = None
                self.expert_name = spec["expert"]
                self.source = experts[self.expert_name].get_submodule(spec["module"])

            for name in attributes:
                if name.startswith("_") or name in ("source", "forward", "alpha",
                                                   "expert_name", "bridge_name", "is_bridge"):
                    raise ValueError("invalid forwarded attribute: " + name)
                if hasattr(self.source, name):
                    setattr(self, name, getattr(self.source, name))
                elif name in spec:
                    setattr(self, name, spec[name])
                else:
                    raise AttributeError("step %d source missing attribute %r" % (index, name))

            self.intervene_spec = spec.get("intervene")
            self.intervene_target = None
            if self.intervene_spec is not None:
                if iv_mod.needs_calibration(self.intervene_spec):
                    raise ValueError("step intervene does not support calibrated primitives without direction")
                sub = self.intervene_spec.get("submodule")
                self.intervene_target = self.source.get_submodule(sub) if sub else self.source
                # Validate slice and where eagerly before altering the shell.
                iv_mod._specific_slice(self.intervene_spec)
                iv_mod._where(self.intervene_spec)

        def forward(self, hidden, *args, **kwargs):
            if kwargs.get("use_cache") or any(kwargs.get(k) is not None for k in ("past_key_value", "past_key_values")):
                raise ValueError("expert schedule requires cache-free execution")
            hidden = hidden if self.input_scale == 1.0 else hidden * self.input_scale
            handles = []
            hits = [0]
            if self.intervene_spec is not None:
                where = iv_mod._where(self.intervene_spec)
                target = self.intervene_target

                def _count(*_args):
                    hits[0] += 1

                if where == "input":
                    handles.append(target.register_forward_pre_hook(
                        iv_mod.make_pre_hook(self.intervene_spec, None)))
                    handles.append(target.register_forward_pre_hook(_count))
                else:
                    handles.append(target.register_forward_hook(
                        iv_mod.make_hook(self.intervene_spec, None)))
                    handles.append(target.register_forward_hook(_count))

            try:
                if self.is_bridge:
                    proposal = self.source(hidden)
                elif memory is not None:
                    if self.index == 0:
                        memory.begin_sample()
                    with memory.bind(self.source, self.spec, kwargs) as bound_kwargs:
                        proposal = self.source(hidden, *args, **bound_kwargs)
                else:
                    proposal = self.source(hidden, *args, **kwargs)
            finally:
                for h in handles:
                    h.remove()

            if self.intervene_spec is not None:
                if hits[0] <= 0:
                    raise RuntimeError("step %d intervene hook did not execute" % (self.index,))
                state["intervene_hits"] += hits[0]

            if not torch.is_tensor(proposal) or proposal.shape != hidden.shape:
                raise TypeError("scheduled modules must preserve the residual tensor shape")
            state["layer_calls"] += 1
            if self.is_bridge:
                state["bridge_calls"][self.bridge_name] += 1
            else:
                state["expert_calls"][self.expert_name] += 1
            result = proposal if self.alpha == 1.0 else hidden + self.alpha * (proposal - hidden)
            if self.index in indices:
                state["trace"][str(self.index)].append({
                    "before": hidden[0, positions].detach().float().cpu().tolist(),
                    "after": result[0, positions].detach().float().cpu().tolist()})
            return result

    # Resolve every source before changing the shell. A shell can also be an expert.
    steps = torch.nn.ModuleList([Step(i, spec) for i, spec in enumerate(sequence)])
    setattr(parent, field, steps)
    try:
        yield state
    finally:
        setattr(parent, field, original)
