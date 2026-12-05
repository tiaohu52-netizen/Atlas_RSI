"""Add paired editorial decisions to an existing causal-LM SFT loss.

A pair uses two observed contexts and two decisions. Each plan column scores
the same candidate in both contexts. Each prose row scores the same fixed
human passage under both accepted decisions. A true pair mask entry requires
evidence for the whole contrast. Diagonal choices are the default.
"""

from collections.abc import Mapping
from math import isfinite

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .creative_state_operator import paired_loss


def _validate_payoff_mask(labels, payoff_mask):
    if payoff_mask is not None and (
        payoff_mask.shape != labels.shape or payoff_mask.dtype != torch.bool
        or payoff_mask.device != labels.device
    ):
        raise ValueError("payoff_mask must be boolean and match labels in shape and device")


def _token_logp(logits, targets):
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    return -F.cross_entropy(logits, targets, reduction="none")


def continuation_mean_logp(
    logits: Tensor, labels: Tensor, *, payoff_mask: Tensor | None = None,
    token_chunk_size: int = 256, payoff_fraction: float = 1.0,
) -> Tensor:
    """Score one mean log probability per causal-LM continuation.

    Logits have shape ``[sequence, time, vocabulary]`` and labels have shape
    ``[sequence, time]``. At time t, logits predict the label at t+1. Mask
    prompts and padding with -100. An optional boolean payoff mask selects
    token positions in label coordinates. payoff_fraction mixes the whole
    target mean (0) and the marked-position mean (1). Each scored mean must
    contain a token.
    """
    if (logits.ndim != 3 or labels.shape != logits.shape[:2]
            or not logits.is_floating_point() or labels.dtype != torch.long
            or logits.device != labels.device):
        raise ValueError("expected floating logits [N,T,V] and long labels [N,T] on one device")
    batch_size, width, vocabulary = logits.shape
    if batch_size == 0 or width < 2 or vocabulary == 0:
        raise ValueError("expected at least one sequence, two positions and one vocabulary item")
    if not isinstance(token_chunk_size, int) or token_chunk_size < 1:
        raise ValueError("token_chunk_size must be a positive integer")
    if not 0.0 <= payoff_fraction <= 1.0:
        raise ValueError("payoff_fraction must lie between 0 and 1")
    _validate_payoff_mask(labels, payoff_mask)

    targets = labels[:, 1:]
    active = targets.ne(-100)
    if payoff_mask is not None and payoff_fraction == 1.0:
        active &= payoff_mask[:, 1:]
    counts = active.sum(dim=1)
    if (counts == 0).any():
        raise ValueError("every continuation must contain at least one scored next token")
    rows, positions = active.nonzero(as_tuple=True)
    targets = targets[rows, positions]
    if ((targets < 0) | (targets >= vocabulary)).any():
        raise ValueError("scored labels must be vocabulary token IDs")

    selected_logits = logits[rows, positions]
    chunks = []
    for slab, token_ids in zip(selected_logits.split(token_chunk_size), targets.split(token_chunk_size)):
        if slab.requires_grad and slab.dtype in (torch.float16, torch.bfloat16):
            # Hold the original half-precision rows and recompute CE during backward.
            logp = checkpoint(_token_logp, slab, token_ids, use_reentrant=False, preserve_rng_state=False)
        else:
            logp = _token_logp(slab, token_ids)
        chunks.append(logp)
    token_logp = torch.cat(chunks)
    means = token_logp.new_zeros(batch_size).index_add(0, rows, token_logp) / counts
    if payoff_mask is None or payoff_fraction in (0.0, 1.0):
        return means
    marked = payoff_mask[rows, positions + 1]
    marked_rows = rows[marked]
    marked_counts = torch.bincount(marked_rows, minlength=batch_size)
    if (marked_counts == 0).any():
        raise ValueError("every continuation must contain at least one marked next token")
    marked_means = token_logp.new_zeros(batch_size).index_add(0, marked_rows, token_logp[marked]) / marked_counts
    return torch.lerp(means, marked_means, payoff_fraction)


def _has_active_pairs(sft_loss, valid_pairs, plan_weight, prose_weight, temperature):
    if sft_loss.ndim != 0 or not sft_loss.is_floating_point():
        raise ValueError("sft_loss must be a floating scalar tensor")
    if valid_pairs.dtype != torch.bool:
        raise ValueError("valid_pairs must be boolean")
    if any(not isfinite(weight) or weight < 0 for weight in (plan_weight, prose_weight)):
        raise ValueError("pair weights must be finite and nonnegative")
    if not isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    return (plan_weight > 0 or prose_weight > 0) and bool(valid_pairs.any())


def _selected_choices(observed, valid_pairs):
    if observed is None:
        return None
    if observed.shape != valid_pairs.shape + (2,) or observed.dtype != torch.long:
        raise ValueError("observed_choices must be a long pair of option indices per context pair")
    selected = observed[valid_pairs.to(observed.device)].reshape(-1, 2)
    if ((selected < 0) | (selected > 1)).any():
        raise ValueError("each observed choice must be column 0 or 1")
    return selected


def _add_term(total, active_scores, weight, temperature, observed):
    if not active_scores.is_floating_point() or not torch.isfinite(active_scores).all():
        raise ValueError("active pair scores must be finite floating values")
    if active_scores.dtype in (torch.float16, torch.bfloat16):
        active_scores = active_scores.float()
    if observed is None:
        term = paired_loss(active_scores, temperature)
    else:
        indices = observed.to(active_scores.device)
        margins = (active_scores.gather(-1, indices.unsqueeze(-1))
                   - active_scores.gather(-1, (1 - indices).unsqueeze(-1))).squeeze(-1)
        per_row = F.softplus(-margins / temperature).mean(-1)
        switched = indices[:, 0] != indices[:, 1]
        # A repeated choice supplies two positive row comparisons. It says nothing
        # about whether confidence should be equal or reverse between the two times.
        change = F.softplus(-margins.mean(-1) / temperature)
        term = torch.where(switched, (per_row + change) / 2, per_row).mean()
    return total + weight * term.to(total.device)


def add_decision_pair_loss(
    sft_loss: Tensor, plan_scores: Tensor | None, prose_scores: Tensor | None, *,
    valid_pairs: Tensor, plan_weight: float, prose_weight: float, temperature: float,
    observed_choices: Tensor | None = None,
) -> Tensor:
    """Add the weighted plan and prose penalties to an existing SFT loss.

    Each enabled score tensor has shape ``valid_pairs.shape + (2, 2)``.
    Masking excludes the entire matrix from the loss and its denominator.
    Zero weight disables that term. With no active terms return sft_loss itself.
    Defaults to diagonal choices. Supply actual indices for repeated or reverse-order choices.
    """
    if not _has_active_pairs(sft_loss, valid_pairs, plan_weight, prose_weight, temperature):
        return sft_loss

    choices = _selected_choices(observed_choices, valid_pairs)
    total = sft_loss
    for name, scores, weight in (("plan", plan_scores, plan_weight), ("prose", prose_scores, prose_weight)):
        if weight == 0:
            continue
        if scores is None or scores.shape != valid_pairs.shape + (2, 2):
            raise ValueError(f"{name} scores must have shape valid_pairs.shape + (2, 2)")
        total = _add_term(total, scores[valid_pairs.to(scores.device)], weight, temperature, choices)
    return total


def add_reason_preference_loss(
    base_loss: Tensor, scores: Tensor, *, supported_column: Tensor,
    valid_rows: Tensor, weight: float, temperature: float,
) -> Tensor:
    """Compare two explanations after the *same* accepted decision and public context.

    Scores are mean continuation log probabilities. Mark a row valid only when
    the sources distinguish the factual grounds at that point in the book.
    Each valid row contributes once, independently of any earlier/later row.
    """
    if not _has_active_pairs(base_loss, valid_rows, weight, 0.0, temperature):
        return base_loss
    if scores.shape != valid_rows.shape + (2,) or not scores.is_floating_point():
        raise ValueError("each reason row must have two floating scores")
    if supported_column.shape != valid_rows.shape or supported_column.dtype != torch.long:
        raise ValueError("each reason row must have a long supported column index")
    active = scores[valid_rows.to(scores.device)]
    choices = supported_column[valid_rows.to(supported_column.device)].to(scores.device)
    if not torch.isfinite(active).all() or ((choices < 0) | (choices > 1)).any():
        raise ValueError("active reason rows require finite scores and a supported column of 0 or 1")
    if active.dtype in (torch.float16, torch.bfloat16):
        active = active.float()
    selected = choices.unsqueeze(-1)
    margins = active.gather(-1, selected) - active.gather(-1, 1 - selected)
    return base_loss + weight * F.softplus(-margins / temperature).mean().to(base_loss.device)


def _require_fixed_targets(labels, payoff_mask, is_prose):
    # The same target can begin at different absolute positions in different cells.
    targets = labels[:, 1:].reshape(-1, 2, 2, labels.shape[1] - 1)
    axis = 2 if is_prose else 1
    comparison = "the two columns of each prose row" if is_prose else "the two rows of each plan column"
    left, right = targets.unbind(dim=axis)
    left_valid, right_valid = left.ne(-100), right.ne(-100)
    if (not torch.equal(left_valid.sum(dim=-1), right_valid.sum(dim=-1))
            or not torch.equal(left[left_valid], right[right_valid])):
        raise ValueError(f"{comparison} must supervise the same target tokens")
    if payoff_mask is not None:
        left_payoff, right_payoff = payoff_mask[:, 1:].reshape_as(targets).unbind(dim=axis)
        if not torch.equal(left_payoff[left_valid], right_payoff[right_valid]):
            raise ValueError(f"{comparison} must score the same payoff positions")


def _forward_scores(model, batch, active_rows, is_prose, token_chunk_size, model_kwargs, payoff_fraction):
    if batch is None or "labels" not in batch:
        raise ValueError("an enabled pair batch must have labels")
    selected = {}
    for name, value in batch.items():
        if not isinstance(value, Tensor) or value.ndim == 0 or value.shape[0] != active_rows.numel():
            raise ValueError(f"{name} must have one leading row per cell of the 2×2 pair batches")
        selected[name] = value[active_rows.to(value.device)]
    labels = selected.pop("labels")
    payoff_mask = selected.pop("payoff_mask", None)
    if labels.ndim != 2 or labels.shape[1] < 2 or labels.dtype != torch.long:
        raise ValueError("pair batch labels must be a long [4P,T] tensor with T >= 2")
    _validate_payoff_mask(labels, payoff_mask)
    _require_fixed_targets(labels, payoff_mask, is_prose)

    output = model(**selected, **model_kwargs)
    logits = output["logits"] if isinstance(output, Mapping) else output.logits
    return continuation_mean_logp(
        logits, labels.to(logits.device),
        payoff_mask=None if payoff_mask is None else payoff_mask.to(logits.device),
        token_chunk_size=token_chunk_size, payoff_fraction=payoff_fraction,
    ).reshape(-1, 2, 2)


def decision_training_loss(
    model, sft_loss: Tensor, *, plan_batch: Mapping[str, Tensor] | None = None,
    prose_batch: Mapping[str, Tensor] | None = None, valid_pairs: Tensor,
    plan_weight: float, prose_weight: float, temperature: float,
    token_chunk_size: int = 256, model_kwargs: Mapping | None = None, observed_choices: Tensor | None = None,
    prose_payoff_fraction: float = 1.0,
) -> Tensor:
    """Run additional differentiable forwards beside the caller's SFT forward.

    Pass the existing SFT scalar (such as ``model(**sft_batch).loss``) and
    add the returned scalar to the usual backward/optimizer flow in its place.
    Each pair batch holds flattened causal-LM inputs with rows in [00,01,10,11]
    order per pair, plus labels and an optional payoff mask. All batch tensors
    start with ``4 * valid_pairs.numel()`` rows. Use model_kwargs for non-batched
    arguments, such as ``{"use_cache": False}``. Model output exposes logits.
    Only complete, valid pairs enter the model. Each active pair has equal weight.
    Give observed_choices when a pair repeats the same decision or uses off-diagonal labels.
    prose_payoff_fraction=0.5 assigns half the prose score to the whole target
    and half to the author passage's marked realization, as in the local pilot.
    """
    if not _has_active_pairs(sft_loss, valid_pairs, plan_weight, prose_weight, temperature):
        return sft_loss

    active_rows = valid_pairs.reshape(-1).repeat_interleave(4)
    choices = _selected_choices(observed_choices, valid_pairs)
    model_kwargs = {} if model_kwargs is None else model_kwargs
    total = sft_loss
    for batch, weight, is_prose in ((plan_batch, plan_weight, False), (prose_batch, prose_weight, True)):
        if weight == 0:
            continue
        scores = _forward_scores(model, batch, active_rows, is_prose, token_chunk_size, model_kwargs,
                                 prose_payoff_fraction if is_prose else 1.0)
        total = _add_term(total, scores, weight, temperature, choices)
    return total
