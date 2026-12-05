"""Explore whatever an artifact exposes, then keep a replayable model of the observations."""

import json
from pathlib import Path
import sqlite3
import struct
from typing import Any, Dict

from . import adapters
from .extensions import installed
from .specimens.active import magnitude, research
from .specimens.history import exchange


#: 这次探索的状态词（与运行时 compute provider 的 result status 词表同源：
#: ``ready`` / ``needs_input`` / ``needs_backend`` / ``undetermined`` / ``error``）。
#: **不导入**那一份模块：那个目录由并行批次提供，worker 不该因为它改名而挂掉。
_RESULT_STATUSES = ("ready", "needs_input", "needs_backend", "undetermined", "error")


def _discovery_options(options, budget):
    """When axis screening is on, declare a wider pool than the keep limit."""
    if not options.get("screen_axes"):
        return options, max(1, budget.bit_length())
    wide = dict(options)
    wide["max_axes"] = max(1, int(options.get("axis_pool", 4 * max(1, budget.bit_length()))))
    return wide, wide["max_axes"]


def _surface(loaded, options, device, trials, report):
    own = getattr(loaded.model, "atlas_experiment_surface", None)
    if callable(own):
        try:
            surface = own(options)
        except NotImplementedError as exc:
            report.setdefault("extension_errors", []).append(dict(method="model observation surface", error=str(exc)))
        else:
            if surface is not None:
                return surface
    matches = []
    for entry in installed("atlas.experiment_surfaces").values():
        try:
            surface = entry.load()(loaded, options)
        except (ImportError, OSError, NotImplementedError) as exc:
            report.setdefault("extension_errors", []).append(dict(method=entry.name, error=str(exc)))
            continue
        if surface is not None:
            matches.append((entry.name, surface))
    if len(matches) > 1:
        raise ValueError(f"multiple applicable experiment surfaces: {[name for name, _ in matches]}")
    if matches:
        return matches[0][1]
    from .specimens.surfaces import discover
    wide, pool = _discovery_options(options, trials)
    return discover(loaded, wide, device, axis_budget=pool)


def _inspect_file(location, report):
    from .weights import source_from_path, resolve_structure
    path = Path(location)
    if not path.exists():
        return
    report["artifact"] = {"path": str(path), "size_bytes": path.stat().st_size} if path.is_file() else {"path": str(path)}
    try:
        source = source_from_path(str(path))
        report["weights"] = dict(format=source.kind, tensors=len(source.tensors), stored_elements=source.n_params)
    except (OSError, ValueError, KeyError, EOFError, IndexError, TypeError, AttributeError, struct.error) as exc:
        report["artifact"]["weight_index_reading"] = str(exc)
        return
    if source.meta.get("missing_shards"):
        report["weights"]["missing_shards"] = source.meta["missing_shards"]
    try:
        report["weights"]["structure"] = resolve_structure(source)
    except (OSError, RuntimeError, ValueError) as exc:
        report["weights"]["structure_error"] = str(exc)
    return source


def _storage(loaded):
    # Inventory the loaded tensors, without promoting or copying their values.
    groups = {}
    for kind, method in (("parameters", "parameters"), ("buffers", "buffers")):
        iterator = getattr(loaded.model, method, None)
        if not callable(iterator):
            continue
        for tensor in iterator():
            group = groups.setdefault(str(tensor.dtype), {})
            group[kind] = group.get(kind, 0) + 1
            group["elements"] = group.get("elements", 0) + tensor.numel()
    return groups


def _save(directory, declaration):
    from .specimens.files import save_bytes
    data = (json.dumps(declaration, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode()
    return save_bytes(directory, data, ".json")


def _measure(report, surface, request, options, budget):
    if "recursion" in options:
        from .specimens.recursive_surface import run
        counter = getattr(surface, "forward_calls", None)
        previous = counter() if callable(counter) else None
        result = run(surface, request, options, budget, report["observation_target"])
        report["recursive_study"] = result
        if report["observation_target"] == "fitted_specimen":
            result["independent_original_model_calls"] = 0
        if previous is not None:
            report["model_forward_calls"] = report.get("model_forward_calls", 0) + counter() - previous
        elif result["parent_calls"]:
            report["model_forward_calls_complete"] = False
        if result.get("specimen_path"):
            report["specimen_path"] = result["specimen_path"]
        return report
    hints = []
    memory = request.get("memory")
    task = request["id"]
    source = report.get("artifact", {}).get("path", request["model"])
    try:
        hints = exchange(memory, task, source, surface)
    except (OSError, sqlite3.Error, ValueError) as exc:
        report["history_error"] = str(exc)
    methods = []
    for entry in installed("atlas.specimen_hypotheses").values():
        try:
            methods.append(entry.load())
        except (ImportError, OSError, AttributeError, RuntimeError) as exc:
            report.setdefault("extension_errors", []).append(dict(method=entry.name, error=str(exc)))
    result = research(surface, budget, seed=options.get("seed", 0), tolerance=options.get("tolerance", 1e-6),
                      max_axes=options.get("max_axes"), hints=hints, hypotheses=methods,
                      strategy=options.get("strategy", "disagree"),
                      screen_axes=options.get("screen_axes"))
    report["experiment"] = result
    counter = getattr(surface, "forward_calls", None)
    if callable(counter):
        report["model_forward_calls"] = report.get("model_forward_calls", 0) + counter()
    elif result.get("trials"):
        report["model_forward_calls_complete"] = False
    specimen = result.get("specimen")
    if specimen is None:
        return report
    try:
        from .specimens.interpret import explain
        report["explanation"] = explain(specimen, result=result)
    except (ArithmeticError, ValueError, KeyError, TypeError) as exc:
        report["explanation_error"] = str(exc)
    specimen["scope"] = dict(target=report["observation_target"], corner_inputs=result["possible_inputs"],
                             observed_corners=result["observed_inputs"], audit=result.get("audit", {}).get("within_tolerance"))
    if request.get("specimen_dir"):
        from .specimens.replay import verify

        report["specimen_path"] = _save(request["specimen_dir"], specimen)
        report["replay"] = verify(report["specimen_path"], result)
        if not report["replay"]["consistent"]:
            return report
    outcomes = {tuple(term["axes"]): True for term in specimen["terms"] if len(term["axes"]) >= 2
                and term["subcube_measured"] and magnitude(term["coefficient"]) > result["tolerance"]}
    if result.get("tested_hint"):
        tested = result["tested_hint"]
        outcomes[tuple(tested["axes"])] = tested["present"]
    try:
        if report["observation_target"] == "model":
            exchange(memory, task, source, surface, outcomes)
    except (OSError, sqlite3.Error) as exc:
        report["history_error"] = str(exc)
    return report


def _loaded_surface(loaded, report, worker, options, budget):
    from .specimens.active import InputsUnavailable
    try:
        return _surface(loaded, options, worker.device, budget, report)
    except InputsUnavailable as exc:
        from .specimens.input_discovery import find_inputs
        from .specimens.surfaces import discover

        limit = options.get("input_trials", max(1, budget // 3))
        if type(limit) is not int or limit < 0:
            raise ValueError("input_trials must be a nonnegative integer")
        pair, attempts = find_inputs(loaded.model, worker.device, min(budget, limit),
                                     options.get("max_input_elements", 65536))
        report["input_search"] = attempts
        report["model_forward_calls"] = sum(bool(a.get("forward_started")) for a in attempts)
        if pair is None:
            report["access"]["observation_error"] = str(exc)
            return None
        budget -= len(attempts)
        wide, pool = _discovery_options(options, budget)
        return discover(loaded, wide, worker.device, axis_budget=pool, pair=pair)


def _status(report: Dict[str, Any]) -> str:
    """这次探索的**诚实状态**：没测出东西就不许说成测过了。

    词表见本模块 `_RESULT_STATUSES`（与运行时 compute provider 的 result status 同源）：
      * ``ready`` —— 真的观测到了输入/输出配对（有 specimen 的读数）；
      * ``needs_backend`` —— 缺执行后端/可观测面（原因带 ``needs_backend`` 标记，
        或适配器的依赖在本机坏了）；
      * ``undetermined`` —— 跑完了但一个读数也没有。
    """
    experiment = report.get("experiment") or {}
    if experiment.get("observed_inputs"):
        status = "ready"
    else:
        access = report.get("access") or {}
        status = "undetermined"
        if access.get("status") == "unavailable":
            status = "needs_backend"
        else:
            for key in ("observation_error", "reason", "internal_observation_error"):
                if str(access.get(key) or "").startswith("needs_backend"):
                    status = "needs_backend"
                    break
    return status if status in _RESULT_STATUSES else "undetermined"


def explore(worker, request):
    """探索工件暴露出来的结构，并**如实报告**这次到底测没测出来。

    回执里写三件事：状态（``ready`` / ``needs_backend`` / ``undetermined``）、实际用的
    设备、以及设备是怎么协商出来的（请求的 / 适配器声明的 / 最终采用的 / 试过哪几次）。
    """
    report = _explore(worker, request)
    report["status"] = _status(report)
    negotiation = (getattr(worker, "device_negotiations", None) or {}).get(str(request.get("model")))
    if negotiation:
        report["device"] = negotiation.get("selected")
        report["device_negotiation"] = negotiation
    return report


def _explore(worker, request):
    spec = request["model"]
    options = request.get("experiment", {})
    trials = request.get("trials", 24)
    if type(trials) is not int or trials < 0 or not isinstance(options, dict):
        raise ValueError("invalid experiment settings")
    report = dict(model=spec, goal=request.get("goal"), observation_budget=trials)
    try:
        resolution = adapters.adapter_for(spec)
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, ImportError, EOFError, struct.error) as exc:
        resolution = None
        report["access"] = dict(status="resolution_failed", reason=f"{type(exc).__name__}: {exc}")
    else:
        report["access"] = dict(status=resolution.status)
    location = resolution.location if resolution and resolution.location else spec
    source = _inspect_file(location, report)
    if not trials:
        report["model_forward_calls"] = 0
        return report
    if resolution is not None and resolution.adapter is None:
        report["access"]["reason"] = resolution.reason
    elif resolution is not None:
        report["access"]["adapter"] = resolution.adapter.name
        resident = getattr(worker, "resident", None)
        was_resident = callable(resident) and spec in resident()
        try:
            loaded = worker.load(spec)
        except (OSError, RuntimeError, ImportError, ValueError, TypeError, KeyError) as exc:
            report["access"].update(status="load_failed", reason=f"{type(exc).__name__}: {exc}")
        else:
            try:
                report["model_declaration"] = {k: loaded.manifest[k] for k in
                    ("name", "class", "n_params", "forward_schema", "capabilities", "external_files",
                     "initializers", "checkpoint_precision") if k in loaded.manifest}
                storage = _storage(loaded)
                if storage:
                    report["model_declaration"]["storage_dtypes"] = storage
                try:
                    surface = _loaded_surface(loaded, report, worker, options, trials)
                except (OSError, RuntimeError, TypeError, ValueError, AttributeError, ImportError) as exc:
                    report["access"]["observation_error"] = str(exc)
                else:
                    remaining = trials - len(report.get("input_search", ()))
                    while surface is not None and remaining > 0:
                        report["observation_target"] = ("module_output" if "module" in surface.reference else
                            "fitted_specimen" if loaded.meta.get("fitted_specimen") else "model")
                        _measure(report, surface, request, options, remaining)
                        if "recursive_study" in report:
                            return report
                        if report["experiment"]["observed_inputs"]:
                            return report
                        attempt = report.pop("experiment")
                        report.setdefault("unavailable_readouts", []).append(attempt)
                        report["access"]["observation_error"] = attempt["limitation"]
                        remaining -= len(attempt["trials"])
                        alternative = getattr(surface, "alternative", None)
                        if remaining == 0 or not callable(alternative):
                            break
                        try:
                            surface = alternative()
                        except (OSError, RuntimeError, TypeError, ValueError, AttributeError) as exc:
                            report["access"]["internal_observation_error"] = str(exc)
                            break
            finally:
                if not was_resident:
                    worker.unload(spec)
    from .specimens.weight_experiment import weight_surface
    report.setdefault("model_forward_calls", 0)
    remaining = trials - len(report.get("input_search", ())) - sum(
        len(attempt["trials"]) for attempt in report.get("unavailable_readouts", ()))
    if source is not None and remaining > 0:
        try:
            surface = weight_surface(source, options, remaining)
        except (OSError, RuntimeError, TypeError, ValueError, ImportError) as exc:
            report["weights"]["experiment_error"] = str(exc)
        else:
            if surface is not None:
                report["observation_target"] = "stored_matrix_block"
                return _measure(report, surface, request, options, remaining)
    report.pop("observation_target", None)
    report["outcome"] = "undetermined"
    report["next"] = report["access"].get("observation_error") or report["access"].get("reason") or (
        "An executable adapter or a declared observation surface would allow paired input/output measurements.")
    return report
