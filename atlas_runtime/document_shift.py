"""Exact two-sided random-partition rank for differences between paired document panels."""
from bisect import bisect_left, bisect_right
from collections.abc import Mapping
from fractions import Fraction
import math


from atlas_runtime.contract.generated import schema_id


DOCUMENT_SHIFT_SCHEMA = schema_id("document_shift")


def _number(value):
    if type(value) is int:
        return Fraction(value)
    if type(value) is float and math.isfinite(value):
        return Fraction(*value.as_integer_ratio())
    raise ValueError("group weights and paired differences must be finite numbers")


def _required(n, k):
    if k >= n:
        return 1 << n
    term = total = 1
    for size in range(1, k+1):
        term = term * (n-size+1) // size
        total += term
    return total


def _half_sums(values, k):
    sums = [[] for _ in range(min(len(values),k)+1)]
    sums[0] = [0]
    for i, value in enumerate(values):
        for size in range(min(k,i+1),0,-1):
            sums[size].extend(t + value for t in sums[size-1])
    return sums


def document_shift(development, audit, prior, max_half_subsets):
    """Compare audit minus development, keeping a document's entire group vector together.

    Documents have equal weight within panels. Fixed group weights are normalized
    exactly from their submitted bits. Every reassignment of the two panel sizes
    is equally weighted, including the observed assignment and all ties. The
    count has a randomization p-value interpretation under exchangeable panel
    labels. The budget counts both lists of subset sums, including the two
    empty subsets. A zero observed contrast determines the rank without enumeration.
    observed_difference_exact also covers contrasts outside the binary64 range.
    """
    if type(max_half_subsets) is not int or max_half_subsets < 0:
        raise ValueError("supply a nonnegative integer max_half_subsets")
    if not all(isinstance(panel,Mapping) and panel for panel in (development,audit,prior)):
        raise ValueError("supply two nonempty document mappings and an explicit group prior")
    if set(development).intersection(audit):
        raise ValueError("development and audit document IDs must be disjoint")
    weights = {g:_number(w) for g,w in prior.items()}
    mass = sum(weights.values())
    if any(w < 0 for w in weights.values()) or abs(mass - 1) > Fraction(1,10**14):
        raise ValueError("the explicit group prior must be nonnegative and normalized")
    scores = []
    for panel in (development,audit):
        for doc, row in panel.items():
            if not isinstance(row,Mapping) or row.keys() != weights.keys():
                raise ValueError(f"document {doc!r} requires the same groups as the prior")
            scores.append(sum(w * _number(row[g]) for g,w in weights.items()))
    # Group weights and readings are integers or binary64. Their unnormalized
    # sums have power-of-two denominators; the largest denominator is a common unit.
    scale = max(v.denominator for v in scores)
    values = [v.numerator * (scale // v.denominator) for v in scores]
    n_dev, n_audit = len(development), len(audit)
    n, k = len(values), min(n_dev,n_audit)
    total = sum(values)
    observed = n * sum(values[n_dev:]) - n_audit * total
    difference = Fraction(observed, n_dev*n_audit*scale) / mass
    total_assignments = math.comb(n,k)
    half = n//2
    extreme, enumerated = total_assignments, 0
    if observed:
        required = _required(half,k) + _required(n-half,k)
        if required > max_half_subsets:
            exact = str(required) if required.bit_length() < 13_000 else hex(required)
            raise ValueError(f"exact document rank requires {exact} half subsets, max_half_subsets={max_half_subsets}")
        sums_left = _half_sums(values[:half],k)
        sums_right = _half_sums(values[half:],k)
        enumerated = sum(map(len,sums_left)) + sum(map(len,sums_right))
        # For |n*s-k*total| >= |observed|, the two integer tails are disjoint.
        lower = (k*total - abs(observed)) // n
        upper = (k*total + abs(observed) + n-1) // n
        extreme = 0
        for size,left in enumerate(sums_left):
            right = sums_right[k-size]
            right.sort()
            for value in left:
                extreme += bisect_right(right,lower-value) + len(right) - bisect_left(right,upper-value)
    try:
        measured = float(difference)
    except OverflowError:
        measured = None
    return dict(contrast="audit minus development", development_documents=n_dev, audit_documents=n_audit,
                observed_difference=measured, observed_difference_exact=str(difference),
                extreme_assignments=extreme, total_assignments=total_assignments,
                p_value=float(Fraction(extreme,total_assignments)), enumerated_half_subsets=enumerated)
