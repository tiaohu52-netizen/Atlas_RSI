"""Adaptive group screening of switch axes before corner enumeration.

When a declared surface exposes more axes than the observation budget can
enumerate corner-by-corner, binary-split group testing identifies which
axes move the readout. Every group query is one real observation of the
declared surface. A group whose response equals the empty-set reference
within tolerance is pruned under the explicitly recorded assumption that
independent axis effects cannot exactly cancel inside a tested group.
"""

from .active import error


def screen(surface, keep, budget, tolerance):
    """Return (kept_axes, report, seeded) for a high-dimensional switch surface.

    ``kept_axes`` are the detected active axis names plus, when the budget
    ran out before all groups were resolved, a bounded number of unresolved
    suspects. ``seeded`` maps masks on the reduced (kept) axis list to the
    exact observations of group queries that only touched kept axes, so
    screening calls double as corner measurements instead of being spent
    twice.
    """
    axes = tuple(surface.axes)
    info = dict(method="binary_split_group_testing",
                assumption="no_exact_group_cancellation",
                budget=budget, queries=[], complete=False,
                active_axes=[], unresolved_axes=[])
    if budget < 1 or not axes:
        if not axes:
            info["complete"] = True
            return (), info, {}
        info["limitation"] = "axis screening needs at least one observation"
        return (), info, {}
    calls = 0
    unresolved = []
    actives = []
    pairs = []

    def observe(group):
        nonlocal calls
        calls += 1
        names = [axes[i] for i in group]
        row = dict(changed=names, reason="axis_screening")
        info["queries"].append(row)
        try:
            value = tuple(float(x) for x in surface.observe(names))
            if not value:
                raise ValueError("observation has no numeric output")
        except (OSError, RuntimeError, TypeError, ValueError, IndexError, AttributeError) as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
            return None
        row["observed"] = list(value)
        return value

    base = observe(())
    if base is None:
        info["limitation"] = "the empty-input reference observation failed"
        return (), info, {}

    def bisect_member(candidates, fixed):
        """Binary-search one interacting member inside ``candidates``, while
        the whole ``fixed`` side stays switched on in every probe."""
        candidates = list(candidates)
        while len(candidates) > 1:
            if calls >= budget:
                return None
            probe = candidates[:len(candidates) // 2]
            value = observe(tuple(probe) + tuple(fixed))
            if value is None:
                return None
            row = info["queries"][-1]
            if error(value, base) <= tolerance:
                row["decision"] = "pair_probe_out"
                candidates = candidates[len(probe):]
            else:
                row["decision"] = "pair_probe_in"
                candidates = probe
        return candidates[0]

    def bisect_partner(member, candidates):
        """Once an endpoint ``member`` is known, binary-search ITS partner:
        probes keep only ``member`` on the other side, so members of other
        pairs cannot fire and the search cannot match across pairs."""
        candidates = list(candidates)
        while len(candidates) > 1:
            if calls >= budget:
                return None
            probe = candidates[:len(candidates) // 2]
            value = observe((member,) + tuple(probe))
            if value is None:
                return None
            row = info["queries"][-1]
            if error(value, base) <= tolerance:
                row["decision"] = "partner_probe_out"
                candidates = candidates[len(probe):]
            else:
                row["decision"] = "partner_probe_in"
                candidates = probe
        return candidates[0]

    def straddling_pair(left, right):
        """A group that differs while both halves are flat carries its effect
        across the split. Under a pairwise interaction one endpoint sits on
        each side, so holding one side on and bisecting the other recovers
        the pair in about 2*log2(n) probes, then verifies it directly."""
        a = bisect_member(left, right)
        if a is None:
            return None
        b = bisect_partner(a, right)
        if b is None or calls >= budget:
            return None
        value = observe((a, b))
        if value is None or error(value, base) <= tolerance:
            return None
        return (a, b)

    def visit(group):
        if calls >= budget:
            unresolved.append(group)
            return "open"
        value = observe(group)
        if value is None:
            unresolved.append(group)
            return "open"
        row = info["queries"][-1]
        if error(value, base) <= tolerance:
            row["decision"] = "pruned"
            return "flat"
        if len(group) == 1:
            row["decision"] = "active"
            actives.append(group[0])
            return "resolved"
        row["decision"] = "split"
        half = len(group) // 2
        left, right = group[:half], group[half:]
        left_status = visit(left)
        right_status = visit(right)
        if left_status == "flat" and right_status == "flat":
            rest_l, rest_r = list(left), list(right)
            residual_flat = False
            while rest_l and rest_r:
                pair = straddling_pair(rest_l, rest_r)
                if pair is None:
                    break
                pairs.append(pair)
                rest_l.remove(pair[0])
                rest_r.remove(pair[1])
                if not rest_l or not rest_r:
                    residual_flat = True
                    break
                if calls >= budget:
                    break
                value = observe(tuple(rest_l) + tuple(rest_r))
                if value is None:
                    break
                residual_flat = error(value, base) <= tolerance
                info["queries"][-1]["decision"] = ("pair_residual_flat"
                                                 if residual_flat else "pair_residual_differs")
                if residual_flat:
                    break
            if residual_flat and pairs:
                row["decision"] = "pair_resolved"
                return "resolved"
            unresolved.append(group)
            return "open"

    visit(tuple(range(len(axes))))
    info["complete"] = not unresolved
    info["active_axes"] = [axes[i] for i in sorted(actives)]
    info["pair_axes"] = [[axes[a], axes[b]] for a, b in pairs]
    if not actives and not pairs and len(info["queries"]) > 1 and "observed" in info["queries"][1]:
        root_delta = error(tuple(info["queries"][1]["observed"]), base)
        info["root_response_delta"] = root_delta
        if root_delta > tolerance:
            info["limitation"] = (
                "the full set differs from the empty reference but no group, "
                "singleton or cross-split pair resolved the difference within "
                "budget; the mechanism needs a richer interaction model")
    if (actives or pairs) and unresolved:
        info["limitation"] = ("screening budget ended before all groups were resolved; "
                              "unresolved suspects are included up to the keep limit")
    kept = sorted(set(actives) | {u for pair in pairs for u in pair})
    if unresolved:
        suspects = sorted(set(u for group in unresolved for u in group) - set(kept))
        info["unresolved_axes"] = [axes[i] for i in suspects]
        room = max(0, keep - len(kept))
        kept.extend(suspects[:room])
    kept_names = tuple(axes[i] for i in kept)
    seeded = {}
    for row in info["queries"]:
        if "observed" not in row:
            continue
        touched = set(row["changed"])
        if touched <= set(kept_names):
            mask = sum(1 << kept_names.index(a) for a in touched)
            seeded[mask] = tuple(row["observed"])
    return kept_names, info, seeded
