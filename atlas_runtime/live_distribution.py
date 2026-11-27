"""Full-vocabulary statistics from bounded tiles of the actual next-token scores."""
from __future__ import annotations

import hashlib
import math

import torch


def score_digest(row, chunk):
    hasher = hashlib.sha256()
    for offset in range(0, row.numel(), chunk):
        block = row[offset:offset+chunk]
        hasher.update(block.detach().contiguous().view(torch.uint8).cpu().numpy())
    return hasher.hexdigest()


def measure(row, token, chunk, reference=None):
    """Use max-centered log partitions and first moments, with FP64 tile reductions."""
    if row.ndim != 1 or not row.is_floating_point() or type(token) is not int or not 0 <= token < row.numel():
        raise ValueError("one floating vocabulary row and an in-range token are required")
    if type(chunk) is not int or chunk <= 0:
        raise ValueError("the vocabulary tile size must be positive")
    if reference is not None and (reference.shape != row.shape or not reference.is_floating_point()):
        raise ValueError("the saved distribution has different vocabulary coordinates")
    try:
        sums = torch.zeros(4, dtype=torch.float64, device=row.device)
    except (TypeError, NotImplementedError, RuntimeError):
        if row.device.type == "cpu":
            raise
        # Backends without FP64 transfer only the current vocabulary tile to the host.
        sums = torch.zeros(4, dtype=torch.float64, device="cpu")
    maximum = row.max().to(sums)
    old_max = reference.max().to(maximum) if reference is not None else None
    blocks = 0
    for start in range(0, row.numel(), chunk):
        sl = slice(start, start + chunk)
        current = row[sl].to(sums) - maximum
        mass = current.exp()
        sums[0] += mass.sum()
        sums[1] += torch.where(mass == 0, 0., mass * current).sum()
        if reference is not None:
            old = reference[sl].to(sums) - old_max
            old_mass = old.exp()
            sums[2] += old_mass.sum()
            sums[3] += torch.where(old_mass == 0, 0., old_mass * (old-current)).sum()
        blocks += 1
    total, moment, old_total, delta = sums.tolist()
    log_mass = math.log(total)
    # Center before adding log_mass so an enormous shared logit offset does not erase NLL.
    entropy = log_mass - moment/total
    nll = (maximum - row[token].to(sums)).item() + log_mass
    if not math.isfinite(entropy) or not math.isfinite(nll):
        raise ArithmeticError("distribution moment exceeds finite binary64 range")
    values = dict(entropy_nats=entropy, selected_token=token, selected_nll_nats=nll,
                  max_logit=maximum.item(), log_partition_minus_max=log_mass,
                  vocabulary_size=row.numel(), chunks=blocks, largest_tile_elements=min(chunk, row.numel()))
    if reference is not None:
        kl = delta/old_total + (log_mass-math.log(old_total))
        if not math.isfinite(kl) or kl < -1e-10:
            raise ArithmeticError("invalid binary64 distribution divergence")
        values["kl_reference_to_current_nats"] = max(0., kl)
    return values
