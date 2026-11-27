"""Parameter-space perturbations over caller-selected, already loaded tensors.

This module does not load checkpoints, select model paths, or run forward passes.
It applies a deterministic temporary transform to explicitly supplied parameters
and restores every touched block on context exit or a failed application.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Sequence

from . import ir_eval


@dataclass(frozen=True)
class ParameterNoiseSpec:
    """A reproducible perturbation for one flat block of one named parameter."""
    parameter: str
    start: int
    stop: int
    distribution: str
    strength: float
    seed: int
    strength_mode: str = "absolute"


@dataclass
class _SavedBlock:
    parameter: str
    start: int
    stop: int
    tensor: Any


class ParameterIntervention:
    """Temporarily perturb caller-owned tensors and restore them on exit."""

    def __init__(self, parameters: Mapping[str, Any], specs: Sequence[ParameterNoiseSpec],
                 metric_inline_limit: int):
        import torch

        if (not isinstance(metric_inline_limit, int) or isinstance(metric_inline_limit, bool)
                or metric_inline_limit <= 0):
            raise TypeError("metric_inline_limit must be a positive integer")
        self.parameters = parameters
        self.specs = list(specs)
        self.metric_inline_limit = metric_inline_limit
        self.saved: list[_SavedBlock] = []
        self.readings: list[Dict[str, Any]] = []
        self._active = False
        self._torch = torch

    def _validate(self) -> None:
        torch = self._torch
        spans: Dict[str, list[tuple[int, int]]] = {}
        for spec in self.specs:
            parameter = self.parameters.get(spec.parameter)
            if parameter is None or not torch.is_tensor(parameter):
                raise KeyError("parameter not found or is not a tensor: %s" % spec.parameter)
            if not parameter.is_floating_point():
                raise TypeError("parameter must have floating dtype: %s" % spec.parameter)
            if (not isinstance(spec.start, int) or isinstance(spec.start, bool)
                    or not isinstance(spec.stop, int) or isinstance(spec.stop, bool)):
                raise TypeError("block bounds must be integers")
            if spec.start < 0 or spec.start >= spec.stop or spec.stop > parameter.numel():
                raise ValueError("invalid flat block [%d,%d) for %s with %d elements"
                                 % (spec.start, spec.stop, spec.parameter, parameter.numel()))
            existing = spans.setdefault(spec.parameter, [])
            if any(spec.start < stop and start < spec.stop for start, stop in existing):
                raise ValueError("overlapping perturbation blocks for %s" % spec.parameter)
            existing.append((spec.start, spec.stop))
            if not isinstance(spec.strength, (int, float)) or isinstance(spec.strength, bool):
                raise TypeError("strength must be numeric")
            if not torch.isfinite(torch.tensor(float(spec.strength))):
                raise ValueError("strength must be finite")
            if spec.strength < 0:
                raise ValueError("strength must be non-negative")
            if spec.distribution not in ("gaussian", "uniform", "constant", "drop"):
                raise ValueError("unsupported noise distribution: %s" % spec.distribution)
            if spec.strength_mode not in ("absolute", "relative_rms"):
                raise ValueError("unsupported strength_mode: %s" % spec.strength_mode)
            if spec.distribution == "drop" and (spec.strength_mode != "absolute" or spec.strength > 1):
                raise ValueError("drop strength is a probability in [0,1] and requires absolute mode")

    def __enter__(self) -> "ParameterIntervention":
        if self._active:
            raise RuntimeError("parameter intervention is already active")
        self._validate()
        self._active = True
        try:
            self._apply()
        except BaseException:
            self.restore()
            raise
        return self

    def _apply(self) -> None:
        torch = self._torch
        with torch.no_grad():
            for spec in self.specs:
                view = self.parameters[spec.parameter].view(-1)[spec.start:spec.stop]
                if view.numel() > self.metric_inline_limit:
                    raise ValueError("perturbation block has %d elements; metric inline limit is %d"
                                     % (view.numel(), self.metric_inline_limit))
                original = view.detach().clone()
                self.saved.append(_SavedBlock(spec.parameter, spec.start, spec.stop, original))
                noise = self._noise(spec, view.numel(), view.device, view.dtype)
                if spec.strength_mode == "relative_rms":
                    base_rms = original.float().square().mean().sqrt()
                    noise_rms = noise.float().square().mean().sqrt()
                    if float(noise_rms.cpu()) == 0.0:
                        raise ValueError("generated noise has zero RMS")
                    noise = noise * (base_rms * float(spec.strength) / noise_rms).to(view.dtype)
                elif spec.distribution != "drop":
                    noise = noise * float(spec.strength)
                transformed = view * (1.0 - noise) if spec.distribution == "drop" else view + noise
                view.copy_(transformed)
                delta = view.detach().float() - original.float()
                original_values = original.float().reshape(-1).cpu().tolist()
                delta_values = delta.reshape(-1).cpu().tolist()
                after_values = view.detach().float().reshape(-1).cpu().tolist()
                base_norm_value = float(ir_eval.evaluate(
                    "slice_norm", [("x", original_values, "scalar")], out_unit="scalar"))
                delta_norm_value = float(ir_eval.evaluate(
                    "slice_norm", [("x", delta_values, "scalar")], out_unit="scalar"))
                relative_delta_norm = (None if base_norm_value == 0.0 else float(ir_eval.evaluate(
                    "ratio", [("x", delta_norm_value, "scalar"),
                              ("y", base_norm_value, "scalar")], out_unit="ratio")))
                zero_share_after = float(ir_eval.evaluate(
                    "slice_sparsity", [("x", after_values, "scalar")], out_unit="share"))
                self.readings.append({
                    "parameter": spec.parameter,
                    "flat_range": [spec.start, spec.stop],
                    "distribution": spec.distribution,
                    "strength": float(spec.strength),
                    "strength_mode": spec.strength_mode,
                    "seed": int(spec.seed),
                    "numel": int(view.numel()),
                    "base_norm": base_norm_value,
                    "delta_norm": delta_norm_value,
                    "relative_delta_norm": relative_delta_norm,
                    "zero_share_after": zero_share_after,
                })

    def _noise(self, spec: ParameterNoiseSpec, size: int, device: Any, dtype: Any):
        torch = self._torch
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(spec.seed))
        if spec.distribution == "gaussian":
            noise = torch.randn(size, generator=generator, dtype=torch.float32)
        elif spec.distribution == "uniform":
            noise = torch.rand(size, generator=generator, dtype=torch.float32) * 2.0 - 1.0
        elif spec.distribution == "constant":
            noise = torch.ones(size, dtype=torch.float32)
        else:
            noise = (torch.rand(size, generator=generator, dtype=torch.float32)
                     < float(spec.strength)).float()
        return noise.to(device=device, dtype=dtype)

    def restore(self) -> None:
        if not self.saved:
            self._active = False
            return
        restore_error = None
        try:
            with self._torch.no_grad():
                for saved in reversed(self.saved):
                    parameter = self.parameters[saved.parameter].view(-1)
                    parameter[saved.start:saved.stop].copy_(saved.tensor)
        except BaseException as exc:
            restore_error = exc
        finally:
            self.saved.clear()
            self._active = False
        if restore_error is not None:
            raise RuntimeError("failed to restore one or more parameter blocks") from restore_error

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.restore()
        return False


def apply_parameter_noise(parameters: Mapping[str, Any], specs: Sequence[ParameterNoiseSpec],
                          metric_inline_limit: int) -> ParameterIntervention:
    """Create a reversible intervention over caller-owned loaded parameter tensors.

    ``metric_inline_limit`` is supplied by the caller: it caps how many elements of a
    perturbation block may be inlined into the Rust metric evaluator. It is a resource
    declaration, not a measurement threshold, and has no default.
    """
    if not specs:
        raise ValueError("at least one parameter noise spec is required")
    return ParameterIntervention(parameters, specs, metric_inline_limit)
