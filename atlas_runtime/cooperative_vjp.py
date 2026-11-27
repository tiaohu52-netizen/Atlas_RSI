"""Restricted weight VJPs for an actual affine call, without adding a zero GEMM to its forward."""
from __future__ import annotations

from functools import cache


@cache
def _linear_region_function():
    import torch

    class _LinearRegions(torch.autograd.Function):
        @staticmethod
        def forward(ctx, output, hidden, coordinates, *tangents):
            ctx.coordinates = coordinates
            ctx.dtypes = [t.dtype for t in tangents]
            # An owned copy of the selected columns avoids pinning a larger hidden allocation.
            ctx.save_for_backward(*(hidden[..., slice(*cols)].detach().clone(
                memory_format=torch.contiguous_format) for _, cols in coordinates))
            # A fresh output also permits a subsequent in-place activation. Its actual values are unchanged.
            return output.clone()

        @staticmethod
        def backward(ctx, output_cotangent):
            blocks = []
            for ((start, stop), _), hidden, dtype in zip(ctx.coordinates, ctx.saved_tensors, ctx.dtypes):
                grad = output_cotangent[..., start:stop].reshape(-1, stop - start)
                x = hidden.reshape(-1, hidden.shape[-1]).to(grad.dtype)
                blocks.append((grad.T @ x).to(dtype))
            # The identity on output propagates through the true model to any earlier selected layer.
            # At the parent state the added weight perturbation is zero, so its input derivative is zero.
            return output_cotangent, None, None, *blocks

    return _LinearRegions


def weight_tangent(region):
    import torch

    # Only shape, device and dtype enter autograd. No dense zero matrix is read or multiplied.
    view = region.view
    dtype = torch.float64 if view.dtype == torch.float64 else torch.float32
    return torch.empty((), dtype=dtype, device=view.device).expand(view.shape).detach().requires_grad_(True)


def affine_vjp(regions, tangents, counters):
    import torch

    apply = _linear_region_function().apply
    coordinates = tuple((r.rows, r.cols) for r in regions)

    def hook(module, args, output):
        hidden = args[0] if args else None
        if (not torch.is_tensor(hidden) or not torch.is_tensor(output) or
                not hidden.is_floating_point() or not output.is_floating_point() or
                hidden.shape[:-1] != output.shape[:-1] or not hidden.ndim or
                hidden.shape[-1] != module.in_features or output.shape[-1] != module.out_features):
            raise NotImplementedError("needs_backend: affine VJP requires matching input/output feature axes")
        counters["fit_region_vjp_calls"] += len(regions)
        return apply(output, hidden, coordinates, *tangents)
    return hook
