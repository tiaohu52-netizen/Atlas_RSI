"""Measure trajectory losses and their restricted derivatives on a single resident model."""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager, ExitStack
import math


from .nodes.generation import _call_forward, _call_plain, _last_logits, _split_output
from .nodes.generation import _signature, _has_var_keyword
from .cooperative_vjp import affine_vjp, weight_tangent
from .parameter_edit import ParameterEditRestoreError


@contextmanager
def isolate_torch_rng(model):
    """A stochastic eval forward would confound paired deterministic trials and affect generation."""
    import torch

    device_ids = sorted({p.device.index for p in model.parameters() if p.device.type == "cuda"})
    with torch.random.fork_rng(devices=device_ids):
        cpu = torch.get_rng_state()
        cuda = [torch.cuda.get_rng_state(idx) for idx in device_ids]
        yield
        if (not torch.equal(cpu, torch.get_rng_state()) or
                any(not torch.equal(old, torch.cuda.get_rng_state(idx)) for old, idx in zip(cuda, device_ids))):
            raise NotImplementedError("needs_backend: stochastic evaluation consumed Torch RNG in paired trials")


@contextmanager
def frozen_parameters(model):
    import torch

    changed = []
    try:
        for p in model.parameters():
            if p.requires_grad:
                if torch.is_inference(p):
                    raise NotImplementedError("needs_backend: immutable inference tensor in gradient measurement")
                p.requires_grad_(False)
                changed.append(p)
        yield
    finally:
        errors = []
        for p in changed:
            try:
                p.requires_grad_(True)
            except BaseException as exc:
                errors.append(str(exc))
        if errors:
            raise ParameterEditRestoreError("could not restore parameter gradient flags: " + ", ".join(errors))


def weighted_edges(cases, mixture):
    """Chain-rule weights of the mean trajectory loss, coalesced by causal prefix."""
    scale = max(case.weight for case in cases)
    normalizer = math.fsum(case.weight / scale for case in cases)
    edges = defaultdict(lambda: defaultdict(float))
    for case in cases:
        for probability, path in zip(mixture[case.id], case.paths):
            for prefix, token in case.edges(path):
                edges[prefix][token] += (case.weight / scale / normalizer) * probability
    return edges


class Measurements:
    def __init__(self, live, study, regions):
        self.live = live
        self.study = study
        self.regions = regions
        self.counters = {"forwards": 0, "backwards": 0, "shared_prefixes": 0, "candidates": 0,
                         "factor_materializations": 0, "factor_reuses": 0,
                         "fit_region_vjp_calls": 0,
                         "editable_elements": sum(r.view.numel() for r in regions.values())}
        self.anchors = {name: [] for name in regions}
        self.anchor_sources = {name: [] for name in regions}
        params = _signature(live.model.forward)
        self.cache_switch = params is not None and ("use_cache" in params or _has_var_keyword(params))
        # A bad embedding input on CUDA can invalidate the whole device context.
        embed = getattr(live.model, "get_input_embeddings", None)
        limit = getattr(embed(), "num_embeddings", None) if callable(embed) else None
        if limit is None:
            limit = getattr(getattr(live.model, "config", None), "vocab_size", None)
        if limit is not None:
            for case in study.cases:
                if any(t >= limit for t in case.prefix) or any(t >= limit for path in case.paths for t in path[:-1]):
                    raise ValueError(f"{case.id}: conditioning token outside input vocabulary")

    def predict(self, prefix, tokens):
        import torch

        self.study.check("max_forwards", self.counters["forwards"] + 1)
        self.counters["forwards"] += 1
        self.live.forward_calls += 1
        ids = torch.tensor([prefix], dtype=torch.long, device=self.live.device)
        if self.live._cache_kwargs:
            output = _call_forward(self.live.model, ids, use_cache=False)
        elif self.cache_switch:
            output = self.live.model(input_ids=ids, use_cache=False)
        else:
            output = _call_plain(self.live.model, ids)
        logits, _, _ = _split_output(output)
        row = _last_logits(logits)
        if row.shape[0] != 1 or max(tokens) >= row.shape[1]:
            raise ValueError("cooperative probe requires one full next-token distribution in the requested vocabulary")
        scores = row[0]
        if scores.dtype != torch.float64:
            scores = scores.float()
        selected = scores[list(tokens)] - torch.logsumexp(scores, dim=-1)
        if not selected.isfinite().all().item():
            raise ValueError("nonfinite teacher-forced log probabilities")
        return selected

    @contextmanager
    def capture_inputs(self, case_ids, prefix):
        import torch

        hits = defaultdict(int)

        def tap(region):
            def capture(_module, args):
                x = args[0] if args else None
                if (not torch.is_tensor(x) or not x.is_floating_point() or x.ndim not in (2, 3)
                        or (x.ndim == 3 and x.shape[0] != 1) or x.shape[-2] != len(prefix)
                        or x.shape[-1] != region.module.in_features):
                    raise NotImplementedError(f"needs_backend: token-aligned hidden input unavailable for {region.id}")
                row = (x[0, -1] if x.ndim == 3 else x[-1])[slice(*region.cols)].detach()
                if not torch.isfinite(row).all().item():
                    raise ValueError(f"nonfinite hidden input at {region.id}")
                hits[region.id] += 1
                self.anchors[region.id].append(row.cpu().double().tolist())
                self.anchor_sources[region.id].append({"cases": case_ids, "position": len(prefix) - 1,
                                                       "invocation": hits[region.id]})
            return capture

        with ExitStack() as stack:
            for r in self.regions.values():
                hook = r.module.register_forward_pre_hook(tap(r))
                stack.callback(hook.remove)
            yield
        missing = self.regions.keys() - hits
        if missing:
            raise NotImplementedError(f"needs_backend: protected forward did not visit {sorted(missing)}")

    def panel(self, panel, anchors=False):
        import torch

        observations = {}
        with torch.inference_mode():
            for prefix, choices in panel.edges.items():
                ids = sorted(choices)
                with ExitStack() as stack:
                    if anchors and prefix in panel.fit_anchors:
                        stack.enter_context(self.capture_inputs(panel.fit_anchors[prefix], prefix))
                    values = self.predict(prefix, ids)
                observations[prefix] = dict(zip(ids, values.cpu().double().tolist()))
        # Each actual prefix forward supplies all requested successors and all cases that use it.
        naive = sum(len(path) for case in panel.cases for path in case.paths)
        self.counters["shared_prefixes"] += naive - len(panel.edges)
        readings, mixture = {}, {}
        for case in panel.cases:
            path_logs = torch.tensor([
                math.fsum(observations[p][t] for p, t in case.edges(path)) for path in case.paths
            ], dtype=torch.float64)
            log_mass = torch.logsumexp(path_logs, dim=0)
            if case.reference is None:
                proportions = torch.softmax(path_logs, dim=0)
                loss = -log_mass
            else:
                proportions = torch.tensor(case.reference, dtype=torch.float64)
                loss = -torch.dot(proportions, path_logs)
            if not loss.isfinite().item():
                raise ValueError(f"{case.id}: trajectory loss is unrepresentable")
            readings[case.id] = {"loss": loss.item(), "log_accepted_mass": log_mass.item(),
                                 "path_log_probabilities": path_logs.tolist()}
            mixture[case.id] = proportions.tolist()
        return readings, mixture

    def fit_gradients(self, mixture):
        import torch

        # Chain rule: d log(sum p_i) = sum_i softmax(log p)_i d log p_i.
        # Replay one distinct prefix graph at a time; full vocab logits stay on the model device.
        goal = self.study.fit_goals
        self.counters["shared_prefixes"] += sum(len(path) for c in goal.cases for path in c.paths) - len(goal.edges)
        edge_weights = weighted_edges(goal.cases, mixture)
        with torch.inference_mode(False), torch.enable_grad(), frozen_parameters(self.live.model), ExitStack() as stack:
            variables, grads = {}, {}
            owners = defaultdict(list)
            for name, region in self.regions.items():
                variables[name] = weight_tangent(region)
                owners[region.module].append(region)
            for module, blocks in owners.items():
                tangents = [variables[r.id] for r in blocks]
                handle = module.register_forward_hook(affine_vjp(blocks, tangents, self.counters), prepend=True)
                stack.callback(handle.remove)
            for prefix, weights in edge_weights.items():
                tokens = sorted(weights)
                values = self.predict(prefix, tokens)
                coeff = values.new_tensor([weights[t] for t in tokens])
                objective = -torch.dot(values, coeff)
                if not objective.requires_grad:
                    continue
                self.study.check("max_backwards", self.counters["backwards"] + 1)
                self.counters["backwards"] += 1
                partials = torch.autograd.grad(objective, tuple(variables.values()), allow_unused=True)
                for name, partial in zip(variables, partials):
                    if partial is None:
                        continue
                    if name in grads:
                        grads[name].add_(partial.detach())
                    else:
                        grads[name] = partial.detach()
        missing = self.regions.keys() - grads.keys()
        if missing:
            raise NotImplementedError(f"needs_backend: no differentiable target path for {sorted(missing)}")
        if any(not g.isfinite().all().item() for g in grads.values()):
            raise ValueError("nonfinite restricted gradient")
        return {name: g.cpu().double().tolist() for name, g in grads.items()}

