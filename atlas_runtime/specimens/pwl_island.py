"""Second decidability island: exact bounded-horizon equivalence of piecewise-linear systems.

The first island (monomial lift) covered linear transitions with polynomial readouts.
The second island: PIECEWISE-linear transitions — the state update itself branches on
linear guards. General equivalence is undecidable (piecewise-linear systems simulate
counter machines), but BOUNDED-horizon exact equivalence is decidable by exhaustive
region enumeration: the input sequence space is finite for finite alphabets, and each
branch decision is exact rational arithmetic — no approximation anywhere.

This is not a weakened theorem — it is the exact boundary statement: horizon-h
equivalence is decidable for every finite h, unbounded equivalence is undecidable in
general, and the decidability frontier is the horizon itself. The certificate carries
the horizon explicitly, honestly.
"""

from fractions import Fraction
from itertools import product


class PiecewiseLinearSystem:
    """State x (vector of rationals). Transition: if guard·x >= c then x' = A1·x else A2·x.
    Readout: r·x. Everything exact rational."""

    def __init__(self, dim, guard, threshold, branches, readout, initial):
        self.dim = dim
        self.guard = [Fraction(g) for g in guard]
        self.threshold = Fraction(threshold)
        self.branches = [[[Fraction(v) for v in row] for row in A] for A in branches]
        self.readout = [Fraction(v) for v in readout]
        self.initial = [Fraction(v) for v in initial]

    def _matvec(self, A, x):
        return [sum(A[i][j] * x[j] for j in range(self.dim)) for i in range(self.dim)]

    def step(self, x):
        g = sum(self.guard[j] * x[j] for j in range(self.dim))
        A = self.branches[0] if g >= self.threshold else self.branches[1]
        return self._matvec(A, x), g >= self.threshold

    def output(self, x):
        return sum(self.readout[j] * x[j] for j in range(self.dim))

    def run(self, inputs):
        """inputs: sequence of input scalars added to state[0] before each transition."""
        x = list(self.initial)
        outputs = []
        region_trace = []
        for u in inputs:
            x[0] += Fraction(u)
            x, region = self.step(x)
            outputs.append(self.output(x))
            region_trace.append(region)
        return outputs, region_trace


def bounded_equivalence(sys_a, sys_b, alphabet, horizon):
    """Exact equivalence over all input sequences up to horizon. Returns either
    confirmation (with the horizon bound honestly attached) or the shortest witness."""
    for length in range(1, horizon + 1):
        for seq in product(alphabet, repeat=length):
            out_a, trace_a = sys_a.run(seq)
            out_b, trace_b = sys_b.run(seq)
            if out_a != out_b:
                position = next(i for i in range(length) if out_a[i] != out_b[i])
                return {"equivalent": False,
                        "witness": {"inputs": list(seq), "position": position,
                                    "values": [out_a[position], out_b[position]]},
                        "semantics": "exact counterexample — the systems differ observably"}
    return {"equivalent": True, "horizon": horizon,
            "semantics": f"exact equivalence up to horizon {horizon} — bounded certificate, "
                         "unbounded equivalence is undecidable in general and not claimed"}


def region_divergence(sys_a, sys_b, alphabet, horizon):
    """Whether the two systems ever take different branch decisions on the same inputs —
    structural (not just observational) comparison, exact."""
    for length in range(1, horizon + 1):
        for seq in product(alphabet, repeat=length):
            _, trace_a = sys_a.run(seq)
            _, trace_b = sys_b.run(seq)
            if trace_a != trace_b:
                return {"diverge": True, "witness_inputs": list(seq),
                        "regions": [trace_a, trace_b]}
    return {"diverge": False, "horizon": horizon}
