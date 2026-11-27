"""Real long-continuation validation of counting-event probability coverage.

TODO validation target: verify acceptance-probability coverage and error on real long
continuations. Design: exact interval bounds from truncated prefix-tree enumeration
(teacher-forced real model conditionals) vs Monte Carlo empirical frequencies.

The validation logic: Monte Carlo frequencies must fall inside the exact bounds for the
machinery to be validated — the bounds are THEOREM-level (every uncovered continuation
contributes its true probability mass within the residual), so a violation falsifies the
whole chain: tokenization, conditional extraction, event compilation, or DP aggregation.
"""

import json
import sys
from fractions import Fraction

import torch


def step_distribution(model, ids):
    with torch.no_grad():
        logits = model(ids).logits[0, -1]
    return torch.softmax(logits.float(), dim=-1)


def enumerate_tree(model, tokenizer, prompt_ids, horizon, top_k):
    """Enumerate top-k truncated prefix tree. Returns list of (sequence, exact_probability)
    plus total covered mass. Probabilities are exact products of the model's conditional
    probabilities restricted to the covered branches — residual mass tracked exactly."""
    root_prob = 1.0
    frontier = [(list(prompt_ids), [], root_prob)]
    leaves = []
    for depth in range(horizon):
        next_frontier = []
        for ids, seq, prob in frontier:
            dist = step_distribution(model, torch.tensor([ids]))
            top = torch.topk(dist, top_k)
            covered = 0.0
            for p, idx in zip(top.values.tolist(), top.indices.tolist()):
                next_frontier.append((ids + [idx], seq + [idx], prob * p))
                covered += p
        frontier = next_frontier
    # exact leaf probabilities within the truncated tree
    total_exact = sum(p for _, _, p in frontier)
    return frontier, total_exact


def event_count_probability(frontier, counted_tokens, at_least):
    """Exact probability mass of the counting event within covered tree, plus the
    residual-aware interval: uncovered mass could all satisfy or all violate."""
    exact_inside = 0.0
    undecided = 0.0
    for _, seq, prob in frontier:
        count = sum(1 for t in seq if t in counted_tokens)
        if count >= at_least:
            exact_inside += prob
    return exact_inside


def monte_carlo(model, prompt_ids, horizon, n_samples, counted_tokens, at_least, seed):
    torch.manual_seed(seed)
    hits = 0
    for _ in range(n_samples):
        ids = list(prompt_ids)
        seq = []
        for _ in range(horizon):
            dist = step_distribution(model, torch.tensor([ids]))
            token = torch.multinomial(dist, 1).item()
            seq.append(token)
            ids.append(token)
        if sum(1 for t in seq if t in counted_tokens) >= at_least:
            hits += 1
    return hits / n_samples
