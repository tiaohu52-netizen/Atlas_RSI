"""Reload a measured specimen through the adapter registry and compare the same reads.

Nothing measured is not the same as nothing wrong: with no readout at all the
consistency verdict is unknown (None), not "consistent".
"""

from .. import adapters
from .active import error


def verify(path, experiment):
    loaded = adapters.load(str(path), device="cpu")
    axes = experiment["axes"]
    fit = []
    frozen = []
    calls = 0
    try:
        def compare(row, reference):
            nonlocal calls
            inputs = dict(zip(axes, row["levels"], strict=True)) if "levels" in row else row["changed"]
            calls += 1
            return error(tuple(loaded.forward(inputs)), row[reference])
        for row in [*experiment["trials"], *experiment.get("interior_trials", ())]:
            if "observed" in row:
                fit.append(compare(row, "observed"))
        for row in experiment.get("audit", {}).get("trials", ()):
            if "prediction" in row:
                frozen.append(compare(row, "prediction"))
        measured = [*fit, *frozen]
        worst = max(measured) if measured else None
        from .commitment import check
        committed = [*experiment["trials"], *experiment.get("interior_trials", ()),
                     *experiment.get("audit", {}).get("trials", ()),
                     *experiment.get("reference_trajectory", ())]
        chain_ok, chain_checked = check(committed)
        return dict(specimen_forward_calls=calls, fitting_readouts=len(fit), frozen_forecasts=len(frozen),
                    max_fitting_error=max(fit, default=None), max_forecast_difference=max(frozen, default=None),
                    max_readout_error=worst,
                    consistent=None if worst is None else worst <= experiment["tolerance"],
                    commit_chain_valid=(chain_ok if chain_checked else None),
                    committed_rows=chain_checked)
    finally:
        loaded.close()
