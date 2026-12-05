"""Execute a goal-led investigation in a dedicated Atlas Worker."""
import time

operation_description = "在专用 Atlas Worker 里执行一次目标驱动的研究。"
operation_when_not = "它按预算自主跑多轮；只要一次读数时用 measure。"

operation_effect = "mutate"
operation_required = ["study", "id", "goal"]
operation_goals = [
   "在专用 worker 里执行目标导向的模型调查", "多轮模型研究", "execute a goal led model investigation in a dedicated worker",
   "multi round model research report", "目标导向模型调查"]
operation_port_gap = "The dedicated model investigation returns a multi-round report in done.research."


def op_model_research(worker, req):
    from atlas_runtime.live_generation import LiveGeneration
    from atlas_runtime.model_research import Design, investigate
    from atlas_runtime.cooperative_study import text
    from worker_inputs import same_execution_device

    raw = req["study"]
    design = Design(raw)
    goal, ident = text(req.get("goal"), "goal"), text(req.get("id"), "id")
    if not same_execution_device(raw["device"], worker.device):
        raise ValueError("investigation device differs from the Worker device")
    if getattr(worker, "_live_generation", None) is not None:
        raise ValueError("a dedicated research worker is required while a live session is active")
    model = raw["model"]
    started = time.perf_counter()
    loaded = worker.load(model)
    try:
        live = LiveGeneration(ident, model, loaded, worker.device, list(design.panels["fit"].cases[0].prefix),
                              None, True)
        report = investigate(live, design, goal)
        return [{"done": {"research": report, "n_forward": live.forward_calls, "n_rows": len(report["rounds"]),
                          "n_errors": 0, "n_skipped": 0, "device": worker.device,
                          "elapsed_sec": time.perf_counter() - started}}]
    finally:
        worker.unload(model)
