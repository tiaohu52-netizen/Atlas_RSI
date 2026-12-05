"""Finite source interventions and normalized full-vocabulary outline withdrawal."""
import math
from statistics import fmean

import torch

from atlas_runtime.specimens.linear_model import save_definition


CELLS = ("00", "01", "10", "11")


def factorial(table):
    """The two bits indicate availability of genuine past text and supplied outline."""
    h0 = table["10"] - table["00"]
    h1 = table["11"] - table["01"]
    return {"history_without_outline": h0, "history_given_outline": h1,
            "outline_without_history": table["01"] - table["00"],
            "outline_given_history": table["11"] - table["10"], "interaction": h1 - h0}


def plan_effect(log00, log01, family):
    effect = log01 - log00
    if family == "odds":
        return effect
    if family == "bounded":
        return 2 * (effect / 2).tanh()
    raise ValueError(f"Unknown source-effect family: {family}")


def apply_effect(log11, effect, strength):
    if not math.isfinite(strength) or strength < 0:
        raise ValueError("The withdrawal strength must be finite and nonnegative")
    if strength == 0:
        return log11
    return (log11 - strength * effect).log_softmax(dim=-1)


def withdraw_outline(logits00, logits01, logits11, *, family, strength):
    """Predict H-only log probabilities from three same-prefix, same-vocabulary logits.

    Caller supplies finite parent logits at corresponding positions. A zero-
    support event in a mathematical specimen needs a separate reachability test.
    The API never takes the H-only distribution as an input.
    """
    inputs = (logits00, logits01, logits11)
    if any(x.shape != logits11.shape or not x.is_floating_point() for x in inputs):
        raise ValueError("Expected aligned floating-point logits of equal shape")
    if not all(torch.isfinite(x).all() for x in inputs):
        raise ValueError("Log-odds withdrawal needs finite logits on the common support")
    logs = [(x if x.dtype == torch.float64 else x.float()).log_softmax(dim=-1) for x in inputs]
    return apply_effect(logs[2], plan_effect(logs[0], logs[1], family), strength)


def named_predictions(logs, versions):
    """Streaming iterator so a study need not retain every dense candidate."""
    effects = {}
    for name in versions:
        if name == "keep_joint":
            yield name, logs["11"]
        elif name == "unconditioned":
            yield name, logs["00"]
        else:
            family, strength = name.split("@")
            if family not in effects:
                effects[family] = plan_effect(logs["00"], logs["01"], family)
            yield name, apply_effect(logs["11"], effects[family], float(strength))


def save_source_model(directory, measurements, source):
    """Export a separately executable Atlas model, initially at full visibility."""
    if set(measurements) != set(CELLS):
        raise ValueError("Mark the source of all four cells, including a virtual fourth cell")
    actions = {"hide_history": (0, "0"), "show_history": (0, "1"),
               "hide_outline": (1, "0"), "show_outline": (1, "1")}
    transitions = {}
    for name, (axis, value) in actions.items():
        matrix = []
        for cell in CELLS:
            state = list(cell)
            state[axis] = value
            next_index = CELLS.index("".join(state))
            matrix.append([int(i == next_index) for i in range(len(CELLS))])
        transitions[name] = matrix
    coordinates = list(measurements["00"])
    if not coordinates or any(set(v) != set(coordinates) for v in measurements.values()):
        raise ValueError("All source conditions must expose the same named readout")
    definition = {"initial": {"joint": [0, 0, 0, 1]}, "transitions": transitions,
                  "readout": {k: [measurements[s][k] for s in CELLS] for k in coordinates}}
    return save_definition(directory, definition, source)


def scores_against_parent(predicted, actual, target_ids):
    p = actual.exp()
    kl = ((actual - predicted) * p).sum(-1, dtype=torch.float64).clamp_min(0)
    tv = .5 * (p - predicted.exp()).abs().sum(-1, dtype=torch.float64)
    index = target_ids[:, None]
    signed = (predicted - actual).gather(1, index).flatten().tolist()
    return {"kl": kl.mean().item(), "tv": tv.mean().item(),
            "reference_logp_mae": fmean(map(abs, signed)), "reference_mean_error": fmean(signed),
            "same_argmax": (predicted.argmax(-1) == actual.argmax(-1)).double().mean().item()}
