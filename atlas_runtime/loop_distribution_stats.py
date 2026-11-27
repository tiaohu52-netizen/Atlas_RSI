"""Finite-panel calibration of hidden drift against directly measured output divergence."""

import math

ESTIMANDS = ("final_preservation", "loop_shortening")


def fit_bounds(rows, versions, threshold):
    if not rows or any(r["split"] != "fit" for r in rows):
        raise ValueError("bounds can only be fitted on the declared fit windows")
    bounds = {}
    for name in versions:
        eligible = [
            r
            for r in rows
            if (d := r["versions"][name]["final_drift"]) is not None and d <= threshold
        ]
        bounds[name] = {}
        for metric in ESTIMANDS:
            if not eligible:
                bounds[name][metric] = dict(
                    status="undetermined",
                    upper_nats=None,
                    fit_windows=0,
                    reason="no fit window satisfied the hidden-drift condition",
                )
                continue
            worst = max(eligible, key=lambda r: r["versions"][name][metric]["mean_kl_nats"])
            bounds[name][metric] = dict(
                status="fitted",
                fit_windows=len(eligible),
                upper_nats=worst["versions"][name][metric]["mean_kl_nats"],
                attained_on=worst["id"],
            )
    return dict(threshold=threshold, fit_ids=[r["id"] for r in rows], bounds=bounds)


def check_bound(rows, name, metric, fit, threshold):
    within = [
        (r["id"], r["versions"][name][metric]["mean_kl_nats"])
        for r in rows
        if (d := r["versions"][name]["final_drift"]) is not None and d <= threshold
    ]
    outside = [
        r["versions"][name][metric]["mean_kl_nats"]
        for r in rows
        if (d := r["versions"][name]["final_drift"]) is not None and d > threshold
    ]
    limit = fit["upper_nats"]
    result = dict(
        in_band=len(within),
        out_of_band=len(outside),
        fit_upper_nats=limit,
        observed_in_band_max_nats=max((v for _, v in within), default=None),
        observed_out_of_band_max_nats=max(outside, default=None),
    )
    if len(within) + len(outside) < len(rows):
        result["hidden_undetermined_windows"] = len(rows) - len(within) - len(outside)
    if limit is None or not within:
        return dict(
            result,
            status="undetermined",
            violations=None,
            reason="no fitted bound" if limit is None else "no in-band window on this panel",
        )
    over = [dict(id=i, observed_nats=v, excess_nats=v - limit) for i, v in within if v > limit]
    return dict(result, status="violated_on_panel" if over else "held_on_panel", violations=over)


def panels(rows, names, frozen):
    result = {}
    for split in dict.fromkeys(r["split"] for r in rows):
        cohort = [r for r in rows if r["split"] == split]
        summary = {}
        for name in names:
            arm = [r["versions"][name] for r in cohort]
            means = {
                k: math.fsum(v[k]["mean_kl_nats"] for v in arm) / len(arm)
                for k in (*ESTIMANDS, "first_to_teacher")
            }
            checks = (
                {
                    m: check_bound(cohort, name, m, frozen["bounds"][name][m], frozen["threshold"])
                    for m in ESTIMANDS
                }
                if split != "fit"
                else {}
            )
            defined = [
                v for v in arm if v["first_gap"] is not None and v["final_drift"] is not None
            ]
            summary[name] = dict(
                window_means_nats=means,
                mean_first_gap=math.fsum(v["first_gap"] for v in defined) / len(defined)
                if defined
                else None,
                max_final_drift=max((v["final_drift"] for v in defined), default=None),
                conditional_bounds=checks,
            )
        contrasts = []
        for index, name in enumerate(names):
            if not index:
                continue
            for reference in dict.fromkeys((names[0], names[index - 1])):
                old = [r["versions"][reference] for r in cohort]
                new = [r["versions"][name] for r in cohort]
                ha = [
                    a["first_gap"] < b["first_gap"]
                    if a["first_gap"] is not None and b["first_gap"] is not None
                    else None
                    for a, b in zip(new, old, strict=True)
                ]
                kb = [
                    a["first_to_teacher"]["mean_kl_nats"] < b["first_to_teacher"]["mean_kl_nats"]
                    for a, b in zip(new, old, strict=True)
                ]
                contrasts.append(
                    dict(
                        version=name,
                        reference=reference,
                        first_gap_lower=sum(v is True for v in ha),
                        first_to_teacher_kl_lower=sum(kb),
                        both_lower=sum(a is True and b for a, b in zip(ha, kb, strict=True)),
                        delta_mean_first_to_teacher_kl_nats=summary[name]["window_means_nats"][
                            "first_to_teacher"
                        ]
                        - summary[reference]["window_means_nats"]["first_to_teacher"],
                    )
                )
                if None in ha:
                    contrasts[-1]["comparable_hidden_windows"] = sum(v is not None for v in ha)
        result[split] = dict(
            windows=len(cohort),
            input_positions=sum(r["input_positions"] for r in cohort),
            versions=summary,
            paired_contrasts=contrasts,
        )
    return result
