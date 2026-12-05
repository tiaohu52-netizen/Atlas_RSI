"""Forward-only commitment chain for frozen predictions and query order.

Each trial row is hashed *before* the surface is observed: the digest binds
the chronological query sequence and everything predicted up front, and it
deliberately excludes post-observation fields. Recomputing the chain from a
record therefore detects any later edit of a frozen forecast, while leaving
the recorded observations free to disagree with them — which is exactly the
property a falsifiable audit needs. The chain orders commitments; it does
not by itself prove wall-clock priority without an external timestamp.
"""

import hashlib
import json
import math

ALGORITHM = "sha256-json-v1"

# Fields written after the observation is read. They must not enter the
# commitment: a frozen forecast stays frozen even when it is refuted.
POST_OBSERVATION = frozenset({
    "observed", "max_abs_error", "error", "revised",
    "previous_error", "trend_error", "commitment",
})

FORECAST_KEYS = ("hypothesis", "value")


def _freeze(value):
    """Serialize deterministically, keeping nonfinite predictions on record."""
    if isinstance(value, float) and not math.isfinite(value):
        return "nonfinite:%r" % value
    if isinstance(value, (list, tuple)):
        return [_freeze(v) for v in value]
    if isinstance(value, dict):
        return {k: _freeze(v) for k, v in value.items()}
    return value


def canonical(row):
    body = {key: _freeze(value) for key, value in sorted(row.items()) if key not in POST_OBSERVATION}
    if "forecasts" in body:
        body["forecasts"] = [
            {key: _freeze(forecast[key]) for key in FORECAST_KEYS if key in forecast}
            for forecast in body["forecasts"]
        ]
    return body


def step(previous, row):
    payload = {"prev": previous, "row": canonical(row)}
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


class Chain:
    """Append-only commitment state shared by every stage of one study."""

    def __init__(self, previous="", count=0):
        self.head = previous
        self.count = count

    def commit(self, row):
        self.head = step(self.head, row)
        row["commitment"] = self.head
        self.count += 1
        return self.head

    def report(self):
        return dict(algorithm=ALGORITHM, observation_independent=True,
                    count=self.count, head=self.head)


def check(rows, previous=""):
    """Recompute the chain over rows that carry a commitment.

    Returns ``(ok, checked)``. Rows without a commitment (older records)
    are skipped rather than reported as broken.
    """
    head = previous
    checked = 0
    for row in rows:
        stored = row.get("commitment")
        if stored is None:
            continue
        head = step(head, row)
        checked += 1
        if head != stored:
            return False, checked
    return True, checked
