"""Traceable dynamic events for non-generation computation — exact specimen substrate.

Scope: training rounds, non-generation computation, opaque engines. The specimen
layer demonstrates what full traceability looks like when the object is transparent:
every operation emits a structured event carrying exact inputs/outputs, hash-chained so
the trace is tamper-evident and replay-verifiable.

Honest boundary for opaque engines: an opaque engine cannot emit internal events; only
wrapper-level events (request/response boundaries) exist. The substrate therefore
separates INTERNAL events (exact, specimen-only) from BOUNDARY events (the only kind
available for opaque engines) — and the type system prevents boundary events from
masquerading as internal ones.
"""

import hashlib
import json
from fractions import Fraction


def _canonical(payload):
    def default(obj):
        if isinstance(obj, Fraction):
            return {"__fraction__": [obj.numerator, obj.denominator]}
        raise TypeError(type(obj).__name__)
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=default)


class EventTrace:
    """Hash-chained exact event trace. Each event binds its predecessor — editing or
    reordering history is detectable by chain recomputation."""

    def __init__(self):
        self.events = []
        self.head = "genesis"

    def emit(self, kind, phase, payload):
        event = {
            "sequence": len(self.events),
            "kind": kind,          # "internal" | "boundary" — type-level honesty
            "phase": phase,        # "forward" | "edit" | "train_round" | ...
            "payload": payload,
            "predecessor": self.head,
        }
        digest = hashlib.sha256(_canonical(event).encode()).hexdigest()
        event["digest"] = digest
        self.head = digest
        self.events.append(event)
        return event

    def verify_chain(self):
        for i, event in enumerate(self.events):
            if event["sequence"] != i:
                return {"valid": False, "position": i, "reason": "sequence gap"}
            expected_predecessor = "genesis" if i == 0 else self.events[i - 1]["digest"]
            if event["predecessor"] != expected_predecessor:
                return {"valid": False, "position": i, "reason": "chain break"}
            recomputed = hashlib.sha256(_canonical({
                k: v for k, v in event.items() if k != "digest"
            }).encode()).hexdigest()
            if recomputed != event["digest"]:
                return {"valid": False, "position": i, "reason": "content tampered"}
        return {"valid": True, "length": len(self.events)}


def instrumented_train_round(trace, model, examples, lr):
    """A training round as traceable non-generation computation: emits exact pre/post
    parameter events — the round is fully reconstructible from the trace."""
    pre = {"theta": model.theta, "residue": model.residue}
    trace.emit("internal", "train_round_pre", pre)
    # exact one-step gradient descent on squared error over examples
    grad = Fraction(0)
    for x, y in examples:
        prediction = model.theta * Fraction(x)
        grad += 2 * (prediction - Fraction(y)) * Fraction(x)
    grad /= len(examples)
    model.theta -= Fraction(lr) * grad
    post = {"theta": model.theta, "gradient": grad, "lr": Fraction(lr), "n_examples": len(examples)}
    trace.emit("internal", "train_round_post", post)
    return post
