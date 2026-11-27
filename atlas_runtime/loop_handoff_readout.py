"""Reuse an observed first traversal only after comparison with ordinary full-vocabulary logits."""

import inspect
from collections import Counter
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass

import torch

from .loop_handoff_core import StreamHandoff, endpoints, handoff
from .loop_layout import FixedLoopPlans
from .loop_operator_binding import bind_helper
from .loop_program import provider_scope
from .loop_reference import reference_logits, target_loss


@dataclass
class Prefix:
    entry: torch.Tensor
    streams: torch.Tensor
    mean: torch.Tensor

    def to(self, device):
        return Prefix(self.entry.to(device), self.streams.to(device), self.mean.to(device))

    def features(self):
        h = self.mean.float()
        contrast = (self.streams[..., 0, :].float() - self.streams[..., 1, :].float()) * 0.5
        norm = h.square().mean().sqrt().clamp_min(1e-20)
        return [
            float(contrast.square().mean().sqrt() / norm),
            float((h - self.entry.float()).square().mean().sqrt() / norm),
        ]


class PrefixComplete(Exception):
    pass


class HandoffReadout:
    def __init__(self, model, device, raw, scope):
        self.model, self.device, self.raw = model, device, raw
        self.plans = FixedLoopPlans(model)
        self.text = self.plans.text
        prior = scope.enter_context(provider_scope(self.plans))
        self.initial_program_id = prior.id if prior else None
        self.center = prior.coefficients() if prior else [0.0, 0.0, 0.0]
        self.first, self.last = self.plans.first, self.plans.last
        self.provider = endpoints(self.text, self.first, self.last)
        if self.plans.full != 2:
            raise NotImplementedError(
                "needs_backend: calibrated first-to-second pass suffix required"
            )
        order = list(self.text._loop_plan)
        boundary = order.index(self.first, order.index(self.first) + 1)
        self.suffix = order[boundary:]
        self.keep_tail = "logits_to_keep" in inspect.signature(model.forward).parameters
        self.head = model.get_output_embeddings()
        self.mode = "idle"
        self.counts = Counter()
        for modules, key in (
            ([self.text], "decoder_forwards"),
            ([self.head], "output_head_calls"),
            (self.text.layers, "layer_visits"),
        ):

            def record(module, args, key=key):
                self.counts[(self.mode, key)] += 1

            for module in modules:
                scope.callback(module.register_forward_pre_hook(record).remove)
        self.stored = {}
        self.official_only = False
        self.matches = []

    def operator(self, values):
        return StreamHandoff(self.text.embed_tokens.weight, values)

    def capture(self, case):
        entry = None

        def before(layer, args):
            nonlocal entry
            entry = args[0].detach()

        def finish(streams, physical, settings):
            mean = self.provider.leave(streams, physical, settings)
            self.stored[case["id"]] = Prefix(entry, streams.detach(), mean.detach()).to("cpu")
            raise PrefixComplete()

        self.mode = "capture_first_pass"
        with ExitStack() as scope:
            scope.callback(self.text.layers[self.first].register_forward_pre_hook(before).remove)
            bound = scope.enter_context(
                bind_helper(self.text.layers[self.last], self.provider, "leave", finish)
            )
            if bound != 1:
                raise NotImplementedError("needs_backend: final residual-stream readout")
            ids = torch.tensor([case["prefix_ids"] + case["target_ids"][:-1]], device=self.device)
            try:
                self.text(input_ids=ids, use_cache=False)
            except PrefixComplete:
                return
        raise RuntimeError("decoder returned before supplying its actual residual streams")

    def ordinary(self, case, operator, count=2):
        self.mode = "ordinary"
        active = (
            handoff(self.text, self.first, self.last, operator)
            if operator is not None
            else nullcontext()
        )
        with self.plans.plan(count), active:
            return reference_logits(
                self.model, self.device, case["prefix_ids"], case["target_ids"], self.keep_tail
            )

    def resumed(self, case, prefix, operator):
        self.mode = "resumed_second_pass"

        def enter(h, physical, settings):
            if operator is None:
                return self.provider.enter(h, physical, settings)
            return operator(h, prefix.entry, prefix.streams)

        original = self.text._loop_plan
        with bind_helper(self.text.layers[self.first], self.provider, "enter", enter):
            try:
                self.text._loop_plan = self.suffix
                h = self.text(
                    inputs_embeds=prefix.mean, use_cache=False, return_dict=True
                ).last_hidden_state
            finally:
                self.text._loop_plan = original
        return self.head(h[:, -len(case["target_ids"]) :])[0]

    def check(self, cases):
        by_group = {}
        for c in cases:
            by_group.setdefault((c["panel"], c["group"]), c)
        for c in by_group.values():
            p = self.stored[c["id"]].to(self.device)
            for name, op in (("provider", None), ("carry", self.operator([1.0, 0.0, 0.0]))):
                normal = self.ordinary(c, op)
                resumed = self.resumed(c, p, op)
                exact = torch.equal(normal, resumed)
                self.matches.append(
                    dict(
                        id=c["id"],
                        arm=name,
                        exact=exact,
                        shape=list(normal.shape),
                        max_logit_error=float((normal - resumed).abs().amax()),
                    )
                )
                if not exact:
                    self.official_only = True

    def panel(self, cases, programs, emit=None):
        ops = {n: self.operator(v) if any(v) else None for n, v in programs.items()}
        rows = []
        for i, c in enumerate(cases):
            p = self.stored[c["id"]].to(self.device) if not self.official_only else None
            row = {k: c[k] for k in ("id", "unit", "group", "panel")}
            scores = {}
            for n, op in ops.items():
                logits = self.ordinary(c, op) if self.official_only else self.resumed(c, p, op)
                r = target_loss(logits, c["target_ids"], self.raw["position_chunk"])
                del r["position_nll_nats"]
                scores[n] = r
            rows.append(dict(row, target_tokens=len(c["target_ids"]), scores=scores))
            if emit and ((i + 1) % 12 == 0 or i + 1 == len(cases)):
                emit(i + 1, dict(measured=i + 1, total=len(cases), programs=len(ops)))
        return rows

    def resource_counts(self):
        return {
            name: {k: v for (phase, k), v in self.counts.items() if phase == name}
            for name in sorted({key[0] for key in self.counts})
        }
