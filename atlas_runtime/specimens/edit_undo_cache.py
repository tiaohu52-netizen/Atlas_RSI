"""Two-call one-parameter model: online edit vs undo vs cache-replay mismatch analysis.

Experimental design: a small model whose behavior is controlled by a single
parameter θ, called twice in sequence. Three operator strategies for the interval
between calls:

  * online edit — θ is overwritten to θ' before the second call; second response uses θ'.
  * undo — θ overwritten then restored before the second call; nominally the second call
    reproduces the first-call behavior. The GAP: restoration may be incomplete when the
    edit leaves residue in non-weight state (here modeled exactly).
  * cache replay — the second response is the cached first response instead of
    recomputation. The GAP: replay is stale whenever recomputation would differ.

The shortest mismatch sequence: the minimal-length observation trace distinguishing two
strategies. On the exact specimen, mismatch is decidable bit-exactly, and the witness is
the trace itself. Replication: the same gaps measured through a checkpoint mechanism
(save bytes / restore bytes) instead of direct undo — testing whether the gap is
mechanism-dependent.
"""

from fractions import Fraction


class OneParameterModel:
    """Minimal exact specimen: output(x) = θ·x + residue_effect.

    residue is non-weight state (e.g. running statistics) mutated by forward calls and
    by edits — modeling the realistic fact that edits touch more than the weight itself."""

    def __init__(self, theta, residue=Fraction(0)):
        self.theta = Fraction(theta)
        self.residue = Fraction(residue)
        self.forward_count = 0

    def forward(self, x):
        self.forward_count += 1
        # forward contaminates residue: exact deterministic dynamics
        self.residue += Fraction(1, 10) * self.theta
        return self.theta * Fraction(x) + self.residue

    def edit(self, new_theta):
        self.theta = Fraction(new_theta)
        # edit leaves residue contamination: realistic non-weight side effect
        self.residue += Fraction(1, 100)

    def undo_edit(self, original_theta):
        """Undo restores the weight but NOT the residue — the modeled gap source."""
        self.theta = Fraction(original_theta)

    def checkpoint(self):
        return {"theta": self.theta, "residue": self.residue, "forward_count": self.forward_count}

    def restore(self, snapshot):
        """Checkpoint restore captures everything — no gap by construction."""
        self.theta = snapshot["theta"]
        self.residue = snapshot["residue"]
        self.forward_count = snapshot["forward_count"]


def trace_two_calls(make_model, strategy, x1, x2, theta_prime):
    """Execute the two-call protocol under a strategy; return the observable trace."""
    model = make_model()
    r1 = model.forward(x1)
    theta_original = model.theta
    if strategy == "baseline":
        r2 = model.forward(x2)
    elif strategy == "edit":
        model.edit(theta_prime)
        r2 = model.forward(x2)
    elif strategy == "undo":
        snapshot = model.checkpoint()
        model.edit(theta_prime)
        model.undo_edit(theta_original)  # weight restored, residue NOT
        r2 = model.forward(x2)
    elif strategy == "checkpoint_restore":
        snapshot = model.checkpoint()
        model.edit(theta_prime)
        model.restore(snapshot)  # full restore — residue included
        r2 = model.forward(x2)
    elif strategy == "cache_replay":
        model.edit(theta_prime)
        r2 = r1 if x2 == x1 else model.forward(x2)  # replay only valid for identical input
    else:
        raise ValueError(strategy)
    return {"responses": [r1, r2], "theta_final": model.theta, "residue_final": model.residue}


def shortest_mismatch(trace_a, trace_b):
    """The shortest prefix of response traces distinguishing two strategies (exact)."""
    for i, (a, b) in enumerate(zip(trace_a["responses"], trace_b["responses"])):
        if a != b:
            return {"length": i + 1, "witness_position": i, "values": [a, b]}
    if trace_a["residue_final"] != trace_b["residue_final"] or trace_a["theta_final"] != trace_b["theta_final"]:
        return {"length": len(trace_a["responses"]) + 1, "witness_position": "internal_state",
                "values": ["responses identical — divergence in non-observable state only"]}
    return None
