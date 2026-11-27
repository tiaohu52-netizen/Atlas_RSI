"""Read the normal post-loop output path at every supplied position and vocabulary entry."""

import math
from collections import Counter
from contextlib import ExitStack

import torch

from .loop_benchmark import max_logit_error
from .loop_internal import Boundary
from .loop_layout import FixedLoopPlans
from .nodes.generation import _split_output


class Readout:
    def __init__(self, live, scope: ExitStack):
        self.model = live.model
        self.boundary = Boundary(live.model, live.device)
        self.plans = FixedLoopPlans(live.model)
        if self.plans.full != 2:
            raise NotImplementedError(
                "needs_backend: this readout compares an original two-visit loop with one visit"
            )
        getter = getattr(self.model, "get_output_embeddings", None)
        self.head = getter() if callable(getter) else None
        if not isinstance(self.head, torch.nn.Module):
            raise NotImplementedError(
                "needs_backend: expose the actual LM output head and full-vocabulary forward to measure distribution KL"
            )
        self.backbone = getattr(self.model, "base_model", None)
        self.control = False
        self.counts = Counter()
        for module, key in (
            (self.boundary.text, "decoder_forwards"),
            (self.head, "output_head_calls"),
        ):

            def count(m, args, k=key):
                self.counts[k] += 1
                if self.control:
                    self.counts["control_" + k] += 1

            scope.callback(module.register_forward_pre_hook(count).remove)

    def arm(self, tokens, count, paired):
        exits = []

        def capture(module, args, out):
            if not torch.is_tensor(out) or out.ndim != 3 or out.shape[:2] != tokens.shape:
                raise ValueError("loop exit must be token-aligned")
            exits.append(out[0].detach().clone())

        layer = self.boundary.last
        with self.plans.plan(count):
            hook = layer.register_forward_hook(capture)
            try:
                if paired:
                    value = self.backbone(
                        input_ids=tokens, use_cache=False, return_dict=True
                    ).last_hidden_state
                else:
                    output = self.model(input_ids=tokens, use_cache=False, return_dict=True)
                    value, _, _ = _split_output(output)
                    if not torch.is_tensor(value):
                        raise NotImplementedError(
                            "needs_backend: return next-token logits from the full model forward to measure distribution KL"
                        )
            finally:
                hook.remove()
        if len(exits) != count or value.ndim != 3 or value.shape[:2] != tokens.shape:
            raise NotImplementedError(
                "needs_backend: full per-position head input/logits and both loop exits are required"
            )
        return value, exits

    def both(self, tokens, paired):
        one, exit1 = self.arm(tokens, 1, paired)
        two, exit2 = self.arm(tokens, 2, paired)
        if paired:
            logits = self.head(torch.cat((one, two), dim=0))
            if logits.ndim != 3 or logits.shape[:2] != (2, tokens.shape[1]):
                raise ValueError("batched head changed position coordinates")
            a, b = logits.unbind(0)
        else:
            a, b = one[0], two[0]
        if a.shape != b.shape or a.shape[1] < 2:
            raise ValueError("invalid vocabulary coordinates")
        prefix_error = max_logit_error(exit1[0], exit2[0])
        return (a, b), exit2, prefix_error if math.isfinite(prefix_error) else None

    def match(self, tokens):
        """Use the top-level model as the reference, including any output transform."""
        if self.backbone is None or self.backbone is self.model:
            return dict(
                mode="official",
                reason="no independent pre-head backbone",
                max_calibration_logit_error=None,
            )
        self.control = True
        try:
            full, _, _ = self.both(tokens, False)
            try:
                paired, _, _ = self.both(tokens, True)
            except (AttributeError, NotImplementedError) as error:
                return dict(mode="official", reason=str(error), max_calibration_logit_error=None)
            if any(a.shape != b.shape for a, b in zip(full, paired, strict=True)):
                return dict(
                    mode="official",
                    reason="batched head and official forward expose different coordinates",
                    max_calibration_logit_error=None,
                )
            errors = [max_logit_error(a, b) for a, b in zip(full, paired, strict=True)]
            if not all(math.isfinite(e) for e in errors):
                raise ValueError("nonfinite matched full-logit control")
            equal = all(torch.equal(a, b) for a, b in zip(full, paired, strict=True))
            return dict(
                mode="paired_head" if equal else "official",
                bitwise_equal=equal,
                max_calibration_logit_error=max(errors),
                per_plan_max_logit_error=errors,
            )
        finally:
            self.control = False


def hidden_metrics(states, root):
    teacher = root[-1].float()
    gap = (root[0].float() - teacher).square().sum()
    if not torch.isfinite(gap).item() or gap.item() <= 0:
        return dict(
            first_gap=None,
            final_drift=None,
            hidden_status="undetermined",
            reason="original first-to-final squared distance is zero or nonfinite",
        )
    a, b = [float((h.float() - teacher).square().sum() / gap) for h in states]
    if not math.isfinite(a) or not math.isfinite(b):
        return dict(
            first_gap=None,
            final_drift=None,
            hidden_status="undetermined",
            reason="nonfinite normalized hidden distances",
        )
    return dict(first_gap=a, final_drift=b)


def distributions(logits, chunk):
    """Natural-log KL per position, with FP64 log-softmax over the complete vocabulary."""
    root = ("root", 2)
    names = list(dict.fromkeys(k[0] for k in logits))
    pairs = {
        name: dict(
            loop_shortening=((name, 2), (name, 1)),
            final_preservation=(root, (name, 2)),
            first_to_teacher=(root, (name, 1)),
        )
        for name in names
    }
    unique = dict.fromkeys(pair for arm in pairs.values() for pair in arm.values())
    parts = {pair: [] for pair in unique}
    maxima = {pair: [] for pair in unique}
    positions, vocab = logits[root].shape
    if any(t.shape != (positions, vocab) for t in logits.values()):
        raise ValueError("comparisons require identical token positions and vocabulary")
    for i in range(0, positions, chunk):
        batch = {key: t[i : i + chunk].double() for key, t in logits.items()}
        logs = {key: t.log_softmax(-1) for key, t in batch.items()}
        probs = {k: logs[k].exp() for k in {a for a, b in unique}}
        for pair in unique:
            a, b = pair
            if a == b:
                kls = batch[a].new_zeros((batch[a].shape[0],))
                maximum = kls[0]
            else:
                kls = (probs[a] * (logs[a] - logs[b])).sum(-1)
                maximum = (batch[a] - batch[b]).abs().amax()
            parts[pair].append(kls)
            maxima[pair].append(maximum)
    metrics = {}
    for pair in unique:
        values = torch.cat(parts[pair]).tolist()
        worst = torch.stack(maxima[pair]).max().item()
        if not math.isfinite(worst) or any(not math.isfinite(v) or v < -1e-10 for v in values):
            raise ValueError("invalid full-vocabulary distribution comparison")
        # Only round-off within the explicit FP64 check above can cross zero.
        values = [max(0.0, v) for v in values]
        metrics[pair] = dict(
            mean_kl_nats=math.fsum(values) / positions,
            max_position_kl_nats=max(values),
            max_abs_logit_delta=worst,
            position_kl_nats=values,
        )
    return {
        name: {k: metrics[pair] for k, pair in by_name.items()} for name, by_name in pairs.items()
    }
