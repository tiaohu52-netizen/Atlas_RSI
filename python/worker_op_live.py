"""Drive a resident editable model through serial, token-boundary requests."""
from __future__ import annotations

operation_description = "驱动一个常驻可编辑模型的串行会话：open/peek/step/edit/research/probe/handoff/cooperate/adopt/restore/close 每步都要对上修订号与 token 边界。"
operation_when_not = "一个 worker 同时只持有一个驻留会话，每步还要带上会话 id 与期望修订号；权重回滚失败会抛 LiveSessionLost 并要求弃用该 worker；批量单点读数请改用 forward 或 measure 系列。"

operation_entry = "live"
operation_port_gap = "Resident actions inspect, advance, edit or close a named session. Each action has its own result shape."
operation_goals = [
   "驱动常驻可编辑模型的串行请求会话", "打开推进编辑并关闭驻留会话", "drive a resident editable model session",
   "open step edit and close a live model session", "常驻可编辑模型会话"]

import time
from typing import Any

from worker_inputs import int_ids, optional_int


class LiveSessionLost(RuntimeError):
    """The owner must discard this worker because its model state is uncertain."""


def _boolean(req: dict, key: str, default: bool) -> bool:
    value = req.get(key)
    if value is None:
        return default
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be a boolean")
    return value


def _open(worker: Any, req: dict, session: str):
    from atlas_runtime.live_generation import LiveGeneration

    spec = req.get("model")
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("open requires a model")
    tokens = int_ids(req.get("input_ids"), "input_ids")
    eos = optional_int(req.get("eos_token_id"), "eos_token_id")
    if any(token < 0 for token in tokens) or (eos is not None and eos < 0):
        raise ValueError("token ids must be nonnegative")
    if req.get("device") not in (None, "auto", worker.device):
        raise ValueError(f"requested device differs from worker device {worker.device}")
    use_cache = _boolean(req, "use_cache", True)
    chunk = optional_int(req.get("fingerprint_chunk_bytes"), "fingerprint_chunk_bytes")
    if chunk is not None and chunk <= 0:
        raise ValueError("fingerprint_chunk_bytes must be a positive integer")
    loaded = worker.load(spec)
    try:
        return LiveGeneration(session, spec, loaded, worker.device, tokens, eos, use_cache,
                              req.get("observe"), chunk)
    except BaseException:
        worker.unload(spec)
        raise


def _edit(live: Any, req: dict) -> dict:
    from atlas_runtime.parameter_edit import ParameterEditSpec

    entries = req.get("edits")
    if not isinstance(entries, list) or not entries:
        raise ValueError("edit requires a nonempty edits array")
    specs = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("each edit must be an object")
        spec = ParameterEditSpec(**entry)
        if not isinstance(spec.parameter, str) or not spec.parameter:
            raise ValueError("each edit requires a parameter name")
        optional_int(spec.start, "start")
        optional_int(spec.stop, "stop")
        specs.append(spec)
    return live.edit(specs, req.get("metric_inline_limit"), req.get("journal_chunk_bytes"))


def op_live(worker: Any, req: dict) -> list[dict]:
    start = time.perf_counter()
    action = req.get("action")
    session = req.get("session")
    if not isinstance(session, str) or not session:
        raise ValueError("live requires a session id")
    live = getattr(worker, "_live_generation", None)
    if action == "open":
        if live is not None:
            raise ValueError("this worker already owns a live session")
        live = _open(worker, req, session)
        worker._live_generation = live
    elif live is None or live.session != session:
        raise ValueError("unknown live session")

    previous_calls = live.forward_calls
    values = {}
    if action in ("peek", "step", "edit", "research", "probe", "handoff", "cooperate", "adopt", "restore", "close"):
        live.check_boundary(req.get("expected_revision"), req.get("expected_position"))
    if action in ("peek","step") and req.get("expected_readout_revision") is not None:
        expected=req["expected_readout_revision"]
        if type(expected) is not int or expected!=live._readout_revision:
            raise ValueError(f"expected_readout_revision={expected!r}, current readout revision={live._readout_revision}")
    if action == "peek":
        values = live.peek(_boolean(req, "include_logits", False), optional_int(req.get("reference_token"),"reference_token"),
                           _boolean(req, "hash_logits", False), req.get("distribution_reference"))
    elif action == "step":
        values = live.step(_boolean(req, "include_logits", False),optional_int(req.get("reference_token"),"reference_token"),
                           _boolean(req,"hash_logits",False))
    elif action in ("edit", "research", "probe", "handoff", "cooperate", "adopt", "restore"):
        from atlas_runtime.parameter_edit import ParameterEditRestoreError
        try:
            if action == "probe":
                from atlas_runtime.live_probes import run_live_probe
                if not isinstance(req.get("probe"), dict):
                    raise ValueError("resident probe requires a probe object")
                probe_res = run_live_probe(live, req["probe"])
                values = {"probe": probe_res, "mechanism": probe_res.get("mechanism")}
            elif action == "research":
                from atlas_runtime.resident_research import research
                if live.finished:
                    raise ValueError("generation is finished")
                if not isinstance(req.get("study"), dict):
                    raise ValueError("resident research requires a study object")
                values = research(live, req["study"])
            elif action=="handoff":
                if "program" not in req:
                    raise ValueError("handoff requires a program or an explicit null to restore the provider")
                values=live.handoff(req["program"])
            elif action == "cooperate":
                values = live.cooperate(req.get("study"))
            elif action == "adopt":
                values = live.adopt(req.get("proposal"), _boolean(req, "save_patch", False))
            elif action == "restore":
                values = live.restore(req.get("patch"), req.get("max_bytes"))
            else:
                values = _edit(live, req)
            readout=live._readout
            if readout is not None and (readout.chain!=live.weight_chain or readout.program!=live.execution_program_id):
                values["invalidated_readout_rows"]=readout.handle
                live._readout=None
                live._readout_pending={}
                live._readout_revision+=1
            controller=getattr(live,"_state_controller",None)
            if controller is not None and not controller.matches(live):
                from atlas_runtime.live_state_controller import release_journal
                values["invalidated_state_controller"]=controller.id
                release_journal(live)
        except ParameterEditRestoreError as error:
            worker._live_generation = None
            try:
                try:
                    if getattr(live,"_state_controller",None) is not None:
                        from atlas_runtime.live_state_controller import release_journal
                        release_journal(live)
                finally:
                    worker.unload(live.spec)
            except Exception as cleanup:
                raise LiveSessionLost(f"{error}; unloading also failed: {cleanup}") from cleanup
            raise LiveSessionLost(str(error)) from error
    elif action == "close":
        try:
            try:
                if getattr(live,"_state_controller",None) is not None:
                    from atlas_runtime.live_state_controller import release_journal
                    release_journal(live,restore=True)
            finally:
                worker.unload(live.spec)
        except Exception as exc:
            raise LiveSessionLost(f"could not release the live model: {exc}") from exc
        finally:
            worker._live_generation = None
        values = {"closed": True}
    elif action == "parameters":
        values = {"parameters": live.parameters()}
    elif action not in ("open", "status"):
        raise ValueError(f"unknown live session action {action!r}")
    return [{"done": {"live": {**live.state(), **values}, "n_rows": 1, "n_errors": 0,
                      "n_skipped": 0, "n_forward": live.forward_calls - previous_calls,
                      "device": live.device, "elapsed_sec": time.perf_counter() - start}}]
