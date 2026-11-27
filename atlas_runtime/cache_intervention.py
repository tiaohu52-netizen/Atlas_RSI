"""Measure changes to a frozen prefix KV cache with real, teacher-forced suffix forwards."""

from collections.abc import Mapping
from contextlib import contextmanager
import math

import torch

from .cache_intervention_layout import cache_tensors, fork_cache, isolated, observe
from .cache_intervention_quant import prepare_intervention, symmetric_grid
from .nodes.generation import _call_forward, _is_kwarg_rejection, _split_output


def _native_forward(model, input_ids, cache, use_cache):
    try:
        raw = _call_forward(model, input_ids, past=cache, use_cache=use_cache)
    except TypeError as err:
        if _is_kwarg_rejection(err):
            raise NotImplementedError(f"needs_backend: supply the native cache forward adapter ({err})") from err
        raise
    logits, past, _ = _split_output(raw)
    return logits, past


def _input_device(model, tokens):
    embedding = getattr(model, "get_input_embeddings", None)
    if callable(embedding):
        try:
            weight = getattr(embedding(), "weight", None)
        except NotImplementedError:
            weight = None
        if torch.is_tensor(weight) and not weight.is_meta:
            return weight.device
    if isinstance(model, torch.nn.Module):
        first = next(model.parameters(), None)
        if first is not None and not first.is_meta:
            return first.device
    return torch.as_tensor(tokens).device


def _tokens(values, device):
    tokens = torch.as_tensor(values)
    if tokens.is_floating_point() or tokens.is_complex() or tokens.dtype == torch.bool:
        raise ValueError("prefix and suffix inputs must be integer token IDs")
    if tokens.ndim == 1:
        tokens = tokens.unsqueeze(0)
    if tokens.ndim != 2 or not tokens.numel():
        raise ValueError("supply nonempty token IDs of shape [batch, positions] or [positions]")
    return tokens.to(device=device, dtype=torch.long, copy=True)


@contextmanager
def _evaluation(model):
    modules = tuple((m, m.training) for m in model.modules()) if isinstance(model, torch.nn.Module) else ()
    try:
        for module, _ in modules:
            module.training = False
        with torch.no_grad():
            yield
    finally:
        for module, training in modules:
            module.training = training


def _logits(tensor, inputs):
    if (not torch.is_tensor(tensor) or not tensor.is_floating_point() or tensor.ndim != 3 or
            tensor.shape[:2] != inputs.shape or tensor.shape[-1] < 2):
        raise NotImplementedError("needs_backend: full vocabulary logits aligned with the supplied token positions")
    if not torch.isfinite(tensor).all():
        raise ValueError("nonfinite decoder logits")
    return tensor.detach()


def distribution_change(reference, variant):
    """KL(reference || variant), including every vocabulary entry at every supplied position."""
    if reference.shape != variant.shape:
        raise ValueError("cache trials produced different output coordinates")
    a, b = reference.double(), variant.to(device=reference.device, dtype=torch.float64)
    logp = a.log_softmax(-1)
    kl = (logp.exp() * (logp - b.log_softmax(-1))).sum(-1)
    if not torch.isfinite(kl).all() or kl.min() < -1e-12:
        raise ValueError("invalid cached forward distribution divergence")
    kl = kl.clamp_min(0)
    return dict(mean_kl_nats=kl.mean().item(), position_kl_nats=kl.tolist(),
                max_abs_logit_delta=(a - b).abs().max().item(),
                positions=kl.numel(), vocabulary=a.shape[-1])


class CacheExperiment:
    """Capture the actual prefill result and reuse it across independent suffixes and edit rules.

    `forward(model, ids, past, use_cache)` returns `(logits, cache)`, `layout(cache)` yields
    `(layer, kind, tensor)`. A custom `fork(cache, slots, replacements)` returns an isolated
    native cache carrying the requested replacement values; it must also copy unedited state.
    A `codec(values, rule)` returns hard-decoded native values and its stored tensor payloads.
    The built-in codec groups along the declared physical axis. Only the original prefix is
    compressed; new suffix KV is computed by the native decoder at its normal precision.
    """

    def __init__(self, model, prefix_ids, suffixes, *, device=None, forward=_native_forward,
                 layout=cache_tensors, fork=fork_cache, codec=symmetric_grid, max_control_logit_error=None):
        self.model, self._forward, self._layout, self._fork, self._codec = model, forward, layout, fork, codec
        if not isinstance(suffixes, Mapping) or not suffixes:
            raise ValueError("supply at least one named suffix panel for the same prefix")
        if max_control_logit_error is not None and (not math.isfinite(max_control_logit_error) or
                                                     max_control_logit_error < 0):
            raise ValueError("the optional control tolerance must be finite and nonnegative")
        if device is None:
            device = _input_device(model, prefix_ids)
        prefix = _tokens(prefix_ids, device)
        self._suffixes = {name: _tokens(ids, device) for name, ids in suffixes.items()}
        if any(ids.shape[0] != prefix.shape[0] for ids in self._suffixes.values()):
            raise ValueError("each suffix batch must match the prefix batch")
        self._reference, self.controls = {}, {}
        self.setup_forwards = 0
        with _evaluation(model):
            prefix_logits, native = forward(model, prefix, None, True)
            del prefix_logits
            self.setup_forwards += 1
            if native is None:
                raise NotImplementedError("needs_backend: the prefix forward returned no editable cache")
            source_slots = observe(layout, native)
            self._cache = isolated(native, layout, source_slots, {}, fork)
            del native, source_slots
            self._slots = observe(layout, self._cache)
            self.slots = [dict(layer=layer, kind=kind, shape=list(t.shape), dtype=str(t.dtype),
                               device=str(t.device), nbytes=t.numel() * t.element_size())
                          for (layer, kind), t in self._slots.items()]
            for name, suffix in self._suffixes.items():
                full_ids = torch.cat((prefix, suffix), dim=1)
                plain, _ = forward(model, full_ids, None, False)
                full = _logits(plain, full_ids)[:, prefix.shape[1]:].to("cpu", copy=True)
                del plain
                cached = self._suffix(suffix, {})
                self.setup_forwards += 2
                self._reference[name] = cached
                control = distribution_change(full, cached)
                self.controls[name] = control
                if max_control_logit_error is not None and control["max_abs_logit_delta"] > max_control_logit_error:
                    raise ValueError(f"the floating cache control for suffix {name!r} exceeds the supplied tolerance")

    def _suffix(self, tokens, replacements):
        past = isolated(self._cache, self._layout, self._slots, replacements, self._fork)
        scores, _ = self._forward(self.model, tokens, past, True)
        return _logits(scores, tokens).to("cpu", copy=True)

    def measure(self, rules):
        """Compare a freshly forked edited prefix with the floating cached forward on identical tokens."""
        with _evaluation(self.model):
            edited, sizes = prepare_intervention(self._slots, rules, self._codec)
            panels = {name: distribution_change(self._reference[name], self._suffix(tokens, edited))
                      for name, tokens in self._suffixes.items()}
        return dict(panels=panels, bytes=sizes, forwards=len(panels), emitted_tokens=0)

    def prefix_sha256(self, chunk_bytes=4 * 1024 * 1024):
        """Fingerprint the observed prefix KV coordinates, dtype, shape and bits on demand."""
        from hashlib import sha256
        import json
        from .model_identity import _byte_chunks

        if type(chunk_bytes) is not int or chunk_bytes < 1:
            raise ValueError("chunk_bytes must be a positive integer")
        entries = []
        for (layer, kind), tensor in self._slots.items():
            header = json.dumps([layer, kind, str(tensor.dtype), list(tensor.shape)], ensure_ascii=False,
                                separators=(",", ":"), allow_nan=False).encode("utf8")
            entries.append((header, tensor))
        digest = sha256(b"atlas.observed_prefix_kv/1\0")
        for header, tensor in sorted(entries, key=lambda entry: entry[0]):
            digest.update(len(header).to_bytes(8, "little"))
            digest.update(header)
            for block in _byte_chunks(tensor, chunk_bytes):
                digest.update(block)
        return "sha256:" + digest.hexdigest()

    def attention_bound(self, query, layer, rules, *, scale, key_kind="key", value_kind="value",
                        tail_key=None, tail_value=None, **options):
        """Bound a supplied query on measured prefix KV, optionally including unchanged suffix KV.

        The caller supplies the actual query at this layer. An edit upstream may change that
        query; this conditional calculation holds it fixed. The layouts determine the position
        axis for concatenating any native suffix KV.
        """
        from .attention_cache_bound import attention_cache_bound

        if (tail_key is None) != (tail_value is None):
            raise ValueError("both key and value tensors are required for the unchanged suffix")
        with torch.no_grad():
            edited, sizes = prepare_intervention(self._slots, rules, self._codec)
            tensors = {}
            for name, kind, tail in (("key", key_kind, tail_key), ("value", value_kind, tail_value)):
                slot = (layer, kind)
                original = self._slots[slot]
                changed = edited.get(slot, original)
                if tail is not None:
                    order = (options.get("layouts") or {}).get(name)
                    axis = order[-2] if order else -2
                    if tail.dtype != original.dtype or tail.device != original.device:
                        raise ValueError(f"suffix {name} must preserve the native slot dtype and device")
                    changed = torch.cat((changed, tail), dim=axis)
                    original = torch.cat((original, tail), dim=axis)
                tensors[name], tensors["decoded_"+name] = original, changed
            result = attention_cache_bound(query, **tensors, scale=scale, **options)
        result.update(layer=layer, key_kind=key_kind, value_kind=value_kind,
                      unchanged_suffix_included=tail_key is not None, cache_bytes=sizes)
        return result
