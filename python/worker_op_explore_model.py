"""Native Agent entry for model-led experiments on available model surfaces."""

operation_effect = "write"  # Specimen and memory destinations are supplied by the caller.
operation_required = ["model"]
operation_port_gap = "The returned report depends on which executable, weight-only or opaque surface can be reached."


def op_explore_model(worker, req):
    from atlas_runtime.model_exploration import explore

    report = explore(worker, req)
    experiment = report.get("experiment", {})
    recursion = report.get("recursive_study", {})
    failed = [row for attempt in report.get("unavailable_readouts", ()) for row in attempt["trials"]]
    trials = [*report.get("input_search", []), *failed,
              *experiment.get("trials", []), *experiment.get("reference_trajectory", []),
              *experiment.get("interior_trials", []), *experiment.get("audit", {}).get("trials", []),
              *recursion.get("rounds", []), *recursion.get("audit", [])]
    done = dict(output={"schema": "application/json", "value": report}, device=worker.device,
                n_rows=len(trials), n_errors=sum("error" in row for row in trials))
    if "model_forward_calls" in report and report.get("model_forward_calls_complete", True):
        done["n_forward"] = report["model_forward_calls"]
    return [{"done": done}]
