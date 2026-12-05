"""Execute a caller-defined sequence in one Worker, keeping only requested result projections."""
from collections import Counter, defaultdict
from copy import deepcopy
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import tempfile
from atlas_runtime.json_pointer import parts as _parts, get as _get, index as _index

operation_description = "在同一个 worker 里跑调用方定义的步骤序列，只保留被点名的结果投影，并留下逐步的执行轨迹。"
operation_when_not = "它自己不定义步骤语义：嵌套的 compute_sequence 不允许，序列运行中除 live 外不能碰别的操作；某一步失败整条序列报错。"

operation_effect = "mutate"  # Steps can mutate a live model or run other effectful operations.
operation_required = ["steps"]
operation_goals = [
   "在同一个 worker 里执行调用方定义的步骤序列", "只保留被请求的步骤结果投影", "run a caller defined step sequence inside one worker",
   "project selected step results from a compute sequence", "步骤序列与结果投影"]
operation_port_gap = "The operation returns caller-selected projections of the submitted step results and frames."


def _key(ref):
    return ref["step"], ref.get("record","done"), ref.get("pointer","")


def _memory():
    from atlas_runtime.process_memory import process_memory
    result = process_memory()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        result["cuda_allocator"] = {str(i):dict(allocated=torch.cuda.memory_allocated(i),
                    peak_allocated=torch.cuda.max_memory_allocated(i),reserved=torch.cuda.memory_reserved(i))
                    for i in range(torch.cuda.device_count())}
    return result


def op_compute_sequence(worker, req, emit_observation=None):
    steps = req["steps"]
    if not isinstance(steps,list) or not steps or getattr(worker,"_live_generation",None) is not None:
        raise ValueError("start the sequence in a worker without an open generation session")
    outputs = req.get("outputs",{"result":{"step":steps[-1]["id"]}})
    remaining, needed, known = Counter(), defaultdict(set), set()
    def register(ref):
        step, record, pointer = _key(ref)
        if step not in known or record not in ("done","frames"):
            raise ValueError("references must select earlier results or frames")
        _parts(pointer)
        remaining[(step,record,pointer)] += 1
        needed[step].add((record,pointer))
    for step in steps:
        if not isinstance(step["id"],str) or not step["id"] or step["id"] in known:
            raise ValueError("supply unique step names")
        for target,ref in step.get("bindings",{}).items():
            if not _parts(target):
                raise ValueError("bind a named request field")
            register(ref)
        known.add(step["id"])
    for ref in outputs.values():
        register(ref)
    storage = req.get("projection_storage","memory")
    if storage not in ("memory","disk"):
        raise ValueError("projection_storage must be memory or disk")
    scope, held = ExitStack(), {}
    directory = None
    serial = used_bytes = peak_bytes = 0
    def retain(key,value):
        nonlocal serial, directory, used_bytes, peak_bytes
        if storage=="memory":
            held[key] = value
            return
        if directory is None:
            from atlas_runtime.paths import project_root
            parent = Path(os.environ.get("ATLAS_TMPDIR") or Path(os.environ.get("ATLAS_WORK") or project_root()/"work")/"tmp")
            parent.mkdir(parents=True,exist_ok=True)
            directory = Path(scope.enter_context(tempfile.TemporaryDirectory(dir=parent)))
        path = directory/str(serial)
        serial += 1
        with path.open("w",encoding="utf8") as f:
            json.dump(value,f,ensure_ascii=False,allow_nan=False,separators=(",",":"))
        length = path.stat().st_size
        held[key] = path,length
        used_bytes += length
        peak_bytes = max(peak_bytes,used_bytes)
    def consume(ref):
        nonlocal used_bytes
        key = _key(ref)
        remaining[key] -= 1
        if storage=="disk":
            path,length = held[key]
            with path.open(encoding="utf8") as f:
                value = json.load(f)
            if not remaining[key]:
                held.pop(key)
                path.unlink()
                used_bytes -= length
            return value
        return deepcopy(held[key]) if remaining[key] else held.pop(key)

    limit = req.get("preload_limit")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("preload_limit must be positive")
    baseline = worker.load_counts.copy()
    initial_limit = worker._models.preload_limit
    initial_memory = _memory()
    worker._models.preload_limit = limit
    trace, entries = [], 0
    try:
        for step in steps:
            call = deepcopy(step["request"])
            for target,ref in step.get("bindings",{}).items():
                path = _parts(target)
                owner = _get(call,path[:-1])
                owner[_index(path[-1]) if isinstance(owner,list) else path[-1]] = consume(ref)
                del owner
            op = call["op"]
            live = getattr(worker,"_live_generation",None)
            if op=="compute_sequence":
                raise ValueError("express nested dependencies as steps in this sequence")
            if live is not None:
                if op!="live":
                    raise ValueError("use a live research action to access an open revision, or close it before the next ordinary operation")
                call.setdefault("session",live.session)
                call.setdefault("expected_position",live.position)
                call.setdefault("expected_revision",live.revision)
            if live is not None and call.get("action")=="research" and emit_observation:
                def forward_event(event):
                    emit_observation({"observe":{"node":"resident_research","status":"ok","unit":"event",
                                                 "meta":{"step":step["id"],**event}}})
                live.research_observation = forward_event
            try:
                frames = worker.handle(call,emit_observation=emit_observation)
            finally:
                if live is not None:
                    vars(live).pop("research_observation",None)
            if not frames or any("error" in r for r in frames) or "done" not in frames[-1]:
                raise ValueError(f"step {step['id']} did not finish successfully: {frames[-1:]!r}"[:1500])
            done = frames[-1]["done"]
            for record,pointer in needed[step["id"]]:
                retain((step["id"],record,pointer),_get(done if record=="done" else frames,_parts(pointer)))
            entries = max(entries,len(held))
            boundary = done.get("live",{})
            event = dict(step=step["id"], op=op, action=call.get("action"), forwards=done.get("n_forward"),
                         revision=boundary.get("revision"), position=boundary.get("position"),
                         load_counts=worker.load_counts.copy(), memory=_memory())
            trace.append(event)
            if emit_observation:
                emit_observation({"observe":{"node":"compute_sequence","status":"ok","value":len(trace),
                                             "unit":"step","meta":event}})
            del frames, done, boundary, call
        values = {k:consume(ref) for k,ref in outputs.items()}
    finally:
        try:
            scope.close()
        finally:
            worker._models.preload_limit = initial_limit
            live = getattr(worker,"_live_generation",None)
            if live is not None:
                worker._live_generation = None
                try:
                    if getattr(live,"_state_controller",None) is not None:
                        from atlas_runtime.live_state_controller import release_journal
                        release_journal(live,restore=True)
                finally:
                    worker.unload(live.spec)
    report = dict(outputs=values, steps=trace, load_counts={k:v-baseline[k] for k,v in worker.load_counts.items()},
                  peak_retained_projections=entries, projection_storage=storage, peak_spilled_bytes=peak_bytes,
                  initial_memory=initial_memory, final_memory=_memory())
    done = {"output":{"schema":"application/json","value":report}}
    if all(type(s["forwards"]) is int for s in trace):
        done["n_forward"] = sum(s["forwards"] for s in trace)
    return [{"done":done}]
