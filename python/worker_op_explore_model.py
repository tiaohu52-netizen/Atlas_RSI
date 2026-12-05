"""Native Agent entry for model-led experiments on available model surfaces."""

operation_description = "面向陌生模型的原生 Agent 入口：在可用模型面上自主安排实验。"
operation_when_not = "模型不可读或没有可用执行面时不要用；改用 open_compute 声明提供者。"

operation_effect = "write"  # Specimen and memory destinations are supplied by the caller.
operation_required = ["model"]
operation_goals = [
   "在可用模型面上跑模型主导的实验", "模型探索与递归研究", "run model led experiments on available model surfaces",
   "recursive model exploration report", "模型主导实验探索"]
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
