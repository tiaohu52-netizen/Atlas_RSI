"""Paired external-target losses with the sampling unit and task mixture kept explicit."""

from collections import defaultdict
import hashlib
import math
import numpy as np


def interval(draws, confidence):
    tail = (1 - confidence) / 2
    lo, hi = np.quantile(draws, [tail, 1 - tail])
    return dict(
        lower=float(lo),
        upper=float(hi),
        confidence=confidence,
        status="lower_reference_loss"
        if hi < 0
        else "higher_reference_loss"
        if lo > 0
        else "undetermined",
    )


def position_bins(losses, count):
    result = []
    for i in range(count):
        start = i * len(losses) // count
        end = (i + 1) * len(losses) // count
        total = math.fsum(losses[start:end])
        result.append(
            dict(
                start=start,
                end=end,
                sum_nll_nats=total,
                mean_nll_nats=total / (end - start) if end > start else None,
            )
        )
    return result


def position_contrasts(rows, count, protocol):
    by_position = []
    for i in range(count):
        selected = []
        for row in rows:
            bins = row["position_bins"]
            once, twice = (bins[f"compact@{n}"][i] for n in (1, 2))
            if once["end"] > once["start"]:
                selected.append(
                    dict(
                        row,
                        target_tokens=once["end"] - once["start"],
                        scores={"one": once, "two": twice},
                    )
                )
        panels = (
            summarize(selected, dict(protocol, reference_version="one", candidate_version="two"))
            if selected
            else {}
        )
        by_position.append(
            dict(bin=i, units=len(selected), empty_units=len(rows) - len(selected), panels=panels)
        )
    return by_position


def summarize(rows, protocol):
    reference, candidate = protocol["reference_version"], protocol["candidate_version"]
    n_draws, conf = protocol["bootstrap_draws"], protocol["confidence"]
    panels = defaultdict(lambda: defaultdict(list))
    for r in rows:
        panels[r["panel"]][r["group"]].append(r)
    result = {}
    for panel, groups in panels.items():
        strata = {}
        combined = np.zeros(n_draws, dtype=np.float64)
        total_loss = {reference: 0.0, candidate: 0.0}
        supported = True
        for name, items in sorted(groups.items()):
            delta = np.array(
                [
                    v["scores"][candidate]["mean_nll_nats"]
                    - v["scores"][reference]["mean_nll_nats"]
                    for v in items
                ]
            )
            means = {
                s: math.fsum(v["scores"][s]["mean_nll_nats"] for v in items) / len(items)
                for s in total_loss
            }
            for s in total_loss:
                total_loss[s] += math.fsum(v["scores"][s]["sum_nll_nats"] for v in items)
            summary = dict(
                units=len(items),
                target_tokens=sum(v["target_tokens"] for v in items),
                mean_nll_nats=means,
                delta_nats=float(delta.mean()),
                candidate_lower=int(np.count_nonzero(delta < 0)),
                tied=int(np.count_nonzero(delta == 0)),
            )
            if len(items) < 2:
                summary["interval"] = dict(
                    status="undetermined",
                    lower=None,
                    upper=None,
                    reason="need at least two independent units in this stratum",
                )
                supported = False
            else:
                seed = int.from_bytes(
                    hashlib.sha256(
                        f"{protocol['bootstrap_seed']}|{panel}|{name}".encode()
                    ).digest()[:16],
                    "big",
                )
                rng = np.random.Generator(np.random.PCG64(seed))
                draws = np.empty(n_draws)
                for start in range(0, n_draws, 128):
                    stop = min(start + 128, n_draws)
                    indices = rng.integers(0, len(items), size=(stop - start, len(items)))
                    draws[start:stop] = delta[indices].mean(axis=1)
                combined += draws / len(groups)
                summary["interval"] = interval(draws, conf)
            strata[name] = summary
        total = sum(v["target_tokens"] for v in strata.values())
        result[panel] = dict(
            units=sum(v["units"] for v in strata.values()),
            target_tokens=total,
            mean_nll_nats={
                s: math.fsum(v["mean_nll_nats"][s] for v in strata.values()) / len(strata)
                for s in total_loss
            },
            delta_nats=math.fsum(v["delta_nats"] for v in strata.values()) / len(strata),
            token_weighted_nll_nats={s: loss / total for s, loss in total_loss.items()},
            candidate_lower=sum(v["candidate_lower"] for v in strata.values()),
            tied=sum(v["tied"] for v in strata.values()),
            interval=interval(combined, conf)
            if supported
            else dict(
                status="undetermined",
                lower=None,
                upper=None,
                reason="at least one stratum has insufficient independent units",
            ),
            strata=strata,
        )
    return result
