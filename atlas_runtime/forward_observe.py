"""Share selected input and output observations from one callable forward."""
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from functools import partial
import json
from pathlib import Path

from .capture_taps import _select
from .forward_observe_cache import ObservationCache, _save_names
from .forward_observe_values import byte_payload, plain_json, summarize, tensor_bytes, tensor_values, write_safetensors
from .forward_projections import projection_key


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _tensor_inputs(value, device):
    import torch

    if isinstance(value, dict):
        if set(value) == {"$tuple"}:
            if not isinstance(value["$tuple"], list):
                raise ValueError("$tuple requires an array")
            return tuple(_tensor_inputs(child, device) for child in value["$tuple"])
        if "$tensor" not in value:
            return {key: _tensor_inputs(child, device) for key, child in value.items()}
        spec = value["$tensor"]
        if set(value) != {"$tensor"} or not isinstance(spec, dict) or not {"dtype", "values"} <= spec.keys() or (
                spec.keys() - {"dtype", "values", "shape"}):
            raise ValueError("$tensor requires dtype, values and optional shape")
        name = spec["dtype"]
        dtype = getattr(torch, name.removeprefix("torch."), None) if isinstance(name, str) else None
        if not isinstance(dtype, torch.dtype):
            raise ValueError(f"unknown torch input dtype: {name!r}")
        tensor = torch.tensor(spec["values"], dtype=dtype, device=device)
        if "shape" in spec:
            shape = spec["shape"]
            if not isinstance(shape, list) or any(type(size) is not int or size < 0 for size in shape):
                raise ValueError("$tensor.shape must list nonnegative dimensions")
            tensor = tensor.reshape(shape)
        return tensor
    if isinstance(value, list):
        return [_tensor_inputs(child, device) for child in value]
    return value


def _frame(request):
    if "input_ids" in request:
        if "args" in request or "kwargs" in request:
            raise ValueError("use input_ids or explicit args/kwargs")
        ids = request["input_ids"]
        if not isinstance(ids, list) or not ids or any(type(token) is not int or token < 0 for token in ids):
            raise ValueError("input_ids must be a nonempty list of nonnegative integers")
        return [], {"input_ids": {"$tensor": {"dtype": "int64", "values": [ids]}}}
    args, kwargs = request.get("args", []), request.get("kwargs", {})
    if not isinstance(args, list) or not isinstance(kwargs, dict):
        raise ValueError("args must be an array and kwargs must be an object")
    return args, kwargs


def _validate_selectors(selectors):
    if not isinstance(selectors, list):
        raise ValueError("selectors must be an array")
    for selector in selectors:
        if not isinstance(selector, dict) or set(selector) != {"axis", "index"} or type(selector["axis"]) not in (int, str):
            raise ValueError("a selector requires an axis and index")
        index = selector["index"]
        if not isinstance(index, dict):
            raise ValueError("selector index must contain at or range")
        if set(index) == {"at"} and type(index["at"]) is int:
            continue
        bounds = index.get("range")
        if set(index) != {"range"} or not isinstance(bounds, dict) or set(bounds) != {"start", "end"} or (
                any(type(value) is not int for value in bounds.values())):
            raise ValueError("selector index must be an integer at or range with integer start/end")


def _normalize_consumers(request):
    projection_budget=request.get("max_projection_bytes")
    if projection_budget is not None and (type(projection_budget) is not int or projection_budget<0):
        raise ValueError("max_projection_bytes must be a nonnegative integer")
    consumers = request.get("consumers")
    if not isinstance(consumers, dict) or not consumers or any(not isinstance(name, str) or not name for name in consumers):
        raise ValueError("supply a nonempty consumers object with named requests")
    normalized, saved_names = {}, set()
    for name, source in sorted(consumers.items()):
        if not isinstance(source, dict) or source.keys() - {"module", "source", "path", "shape", "visit", "selectors",
                                                          "summary", "retain", "name", "project"}:
            raise ValueError(f"invalid observation fields for consumer {name!r}")
        module, direction = source.get("module", ""), source.get("source", "output")
        path, visit, selectors = source.get("path", []), source.get("visit", 1), source.get("selectors", [])
        if not isinstance(module, str) or direction not in ("input", "output"):
            raise ValueError(f"consumer {name!r} requires a module path and an input or output source")
        if type(visit) is not int or visit < 1 or not isinstance(path, list) or any(type(key) not in (str, int) for key in path):
            raise ValueError(f"consumer {name!r} requires a positive visit and a path of fields or indices")
        _validate_selectors(selectors)
        if "shape" in source and (not isinstance(source["shape"], list) or
                any(n is not None and (type(n) is not int or n<0) for n in source["shape"])):
            raise ValueError("shape must be a list of dimensions or null wildcards")
        names = source.get("summary", [])
        if not isinstance(names, list) or any(not isinstance(key, str) or not key for key in names):
            raise ValueError(f"consumer {name!r} requires summary names as an array")
        retain = source.get("retain")
        if retain not in (None, "values", "bytes", "safetensors") or "name" in source and retain != "safetensors":
            raise ValueError(f"invalid retain or safetensors name for consumer {name!r}")
        tensor_name = source.get("name", name) if retain == "safetensors" else None
        if tensor_name is not None:
            if not isinstance(tensor_name, str) or not tensor_name or tensor_name == "__metadata__" or tensor_name in saved_names:
                raise ValueError("safetensors names must be distinct nonempty strings")
            saved_names.add(tensor_name)
        project = source.get("project")
        if "project" in source and (not isinstance(project, dict) or project.keys() - {"name", "options"} or
            not isinstance(project.get("name"), str) or not project["name"] or not isinstance(project.get("options", {}), dict)):
            raise ValueError(f"invalid project for consumer {name!r}; supply a name and optional options object")
        if project is not None:
            project = {"name": project["name"], "options": project.get("options", {})}
            projection_key(project)
        normalized[name] = {"address": {"module": module, "source": direction, "path": path,
                                         **({"shape": source["shape"]} if "shape" in source else {}),
                                         "visit": visit, "selectors": selectors}, "summary": names,
                            "retain": retain, "name": tensor_name, "project": project}
    budget = request.get("max_retained_bytes", 0)
    if type(budget) is not int or budget < 0 or any(entry["retain"] for entry in normalized.values()) and budget == 0:
        raise ValueError("retained values require a positive max_retained_bytes budget")
    if saved_names:
        path = request.get("safetensors")
        if not isinstance(path, str) or not path or Path(path).exists():
            raise ValueError("safetensors retention requires a new destination path")
    elif "safetensors" in request:
        raise ValueError("safetensors destination requires a safetensors consumer")
    return normalized, budget


def _groups(model, consumers):
    lookup, groups, routes = {}, {}, {}
    for name, consumer in consumers.items():
        address = consumer["address"]
        module_path = address["module"]
        if module_path not in lookup:
            find = getattr(model, "get_submodule", None)
            try:
                if module_path and callable(find):
                    lookup[module_path] = find(module_path)
                elif module_path:
                    lookup[module_path] = dict(model.named_modules()).get(module_path)
                else:
                    lookup[module_path] = model
            except AttributeError:
                lookup[module_path] = None
        target = lookup[module_path]
        key = (id(target) if target is not None else module_path,
               _canonical({k: v for k, v in address.items() if k != "module"}))
        group = groups.setdefault(key, {"id": name, "address": address, "target": target, "consumers": {}})
        group["consumers"][name] = consumer
        routes[name] = group
    return list(groups.values()), routes


def _missing(status, reason):
    return {"status": status, "reason": str(reason)}


def _project(selected, specification):
    import torch
    from .forward_projections import resolve

    try:
        projector = resolve(specification["name"])
        # An installed projector owns its working copy. In-place arithmetic cannot alter the model or another consumer.
        working = selected.detach()
        working = working.clone(memory_format=torch.contiguous_format) if working.layout == torch.strided else working.clone()
        result = projector(working, deepcopy(specification["options"]))
        plain_json(result)
        return {"status": "observed", "value": result}
    except NotImplementedError as exc:
        return _missing("needs_backend", exc)
    except Exception as exc:
        return _missing("error", exc)


class _Capture:
    def __init__(self, budget):
        self.budget = budget
        self.retained_bytes = 0
        self.results = {}
        self.saved = {}
        self.hooks = 0
        self.reads = 0
        self.projections = 0
        self.visits = defaultdict(int)
        self.sites = defaultdict(list)

    def observe(self, site, raw):
        self.visits[site] += 1
        for group in self.sites.get((*site, self.visits[site]), ()):
            self.results[group["id"]] = self._read(group, raw)

    def _read(self, group, raw):
        import numpy as np
        import torch
        from .specimens.readouts import child, leaves

        address = group["address"]
        try:
            for key in address["path"]:
                raw = child(raw, key)
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            return _missing("missing", f"tensor path {address['path']!r}: {exc}")
        observed_path = address["path"]
        if "shape" in address:
            shape = address["shape"]
            matches = [(path, tensor) for path,tensor in leaves(raw) if torch.is_tensor(tensor)
                       and len(shape)==tensor.ndim and all(n is None or n==v for n,v in zip(shape,tensor.shape))]
            if len(matches) != 1:
                return _missing("missing" if not matches else "ambiguous",
                                f"shape {shape} has {len(matches)} matches at {[p for p,_ in matches]}")
            path,raw=matches[0]
            observed_path=[*observed_path,*path]
        if isinstance(raw, np.ndarray):
            try:
                if not raw.flags.writeable or any(step < 0 for step in raw.strides):
                    raw = raw.copy()
                raw = torch.from_numpy(raw)
            except (TypeError, ValueError) as exc:
                return _missing("needs_backend", exc)
        if not torch.is_tensor(raw):
            return _missing("needs_backend", f"selected leaf has type {type(raw).__name__}; a tensor is required")
        try:
            selected = _select(raw, address["selectors"])
        except (ValueError, IndexError, RuntimeError) as exc:
            return _missing("error", exc)
        self.reads += 1
        result = self.consume(group, selected)
        if "shape" in address:
            result["matched_path"]=observed_path
        return result

    def consume(self, group, selected):
        result = self.results.get(group["id"], {})
        result.update(status="observed", shape=list(selected.shape), dtype=str(selected.dtype),
                      device=str(selected.device), selection_bytes=selected.numel() * selected.element_size())
        requests = group["consumers"].values()
        names = {name for consumer in requests for name in consumer["summary"]} - result.get("summary", {}).keys()
        if names:
            result.setdefault("summary", {}).update(summarize(selected, sorted(names)))
        for consumer in requests:
            project = consumer["project"]
            if project is not None:
                key = projection_key(project)
                projections = result.setdefault("projections", {})
                if key not in projections:
                    self.projections += 1
                    projections[key] = _project(selected, project)
        modes = {consumer["retain"] for consumer in requests} - {None}
        size = result["selection_bytes"]
        if modes:
            if size > self.budget - self.retained_bytes:
                reason = f"selection needs {size} bytes; {self.budget - self.retained_bytes} remain"
                result["retention"] = {mode: _missing("budget_exceeded", reason) for mode in modes}
            else:
                result["retention"] = {mode: self._retain(group, selected, mode) for mode in sorted(modes)}
                if any(item["status"] == "observed" for item in result["retention"].values()):
                    self.retained_bytes += size
        return result

    def _retain(self, group, selected, mode):
        import torch

        try:
            if mode == "values":
                value = tensor_values(selected)
            elif mode == "bytes":
                value = byte_payload(tensor_bytes(selected))
            else:
                value = None
                if selected.layout != torch.strided or selected.is_quantized:
                    raise NotImplementedError("safetensors needs a dense nonquantized selection")
                snapshot = selected.detach().to(device="cpu", copy=True, memory_format=torch.contiguous_format)
                self.saved[_save_names(group)] = snapshot
            return {"status": "observed", "value": value}
        except (NotImplementedError, RuntimeError, TypeError, ValueError) as exc:
            return _missing("needs_backend", exc)

    @contextmanager
    def attach(self, model, groups):
        attachments = {}
        for group in groups:
            address = group["address"]
            target = group["target"]
            if target is None:
                self.results[group["id"]] = _missing("missing", f"module {address['module']!r} is absent")
            else:
                site = (id(target), address["source"])
                self.sites[(*site, address["visit"])].append(group)
                attachments[site] = target

        def pre(site, module, positions, keywords):
            self.observe(site, {"args": positions, "kwargs": keywords})

        def post(site, module, positions, output):
            self.observe(site, output)

        with ExitStack() as scope:
            for site, module in attachments.items():
                if module is model:
                    continue
                try:
                    if site[1] == "input":
                        handle = module.register_forward_pre_hook(partial(pre, site), with_kwargs=True)
                    else:
                        handle = module.register_forward_hook(partial(post, site))
                except (AttributeError, RuntimeError, TypeError, NotImplementedError) as exc:
                    for key, affected in self.sites.items():
                        if key[:2] == site:
                            for group in affected:
                                self.results[group["id"]] = _missing("needs_backend", exc)
                    continue
                self.hooks += 1
                scope.callback(handle.remove)
            yield

    def run(self, model, call, args, kwargs, groups):
        import torch

        with self.attach(model, groups), torch.no_grad():
            self.observe((id(model), "input"), {"args": args, "kwargs": kwargs})
            output = call(*args, **kwargs)
            self.observe((id(model), "output"), output)
        return output


def _report(consumers, routes, capture, cache):
    observations, results = {}, {}
    for name, consumer in consumers.items():
        group = routes[name]
        key = group["id"]
        captured = capture.results.get(key) or _missing("missing", "selected hook visit did not occur")
        facts = {k: v for k, v in captured.items() if k not in {"summary", "retention", "projections"}}
        if captured["status"] == "observed":
            facts["origin"] = "cache" if key in cache.hits else "forward"
        observations.setdefault(key, {"address": group["address"], **facts})
        product_hits = cache.product_hits.get(key, {})
        summary = {metric: {**captured["summary"][metric], "origin": (
            "cache" if metric in product_hits.get("summary", ()) else "retained" if key in cache.replayed else "forward")}
            for metric in consumer["summary"]} if "summary" in captured else {}
        project = consumer["project"]
        project_key = projection_key(project) if project is not None else None
        projection = captured.get("projections", {}).get(project_key)
        retention = captured.get("retention", {}).get(consumer["retain"])
        row = {"observation": key, "address": consumer["address"], **facts}
        outcomes = list(summary.values())
        if summary:
            row["summary"] = summary
        if projection is not None:
            outcomes.append(projection)
            if projection["status"] == "observed":
                row["projection"] = projection["value"]
                row["projection_origin"] = ("cache" if project_key in product_hits.get("projections", ()) else
                                            "retained" if key in cache.replayed else "forward")
            else:
                row["projection_status"] = projection
        if retention is not None:
            outcomes.append(retention)
            if retention["status"] == "observed":
                if consumer["retain"] == "safetensors":
                    row["tensor_name"] = _save_names(group)
                else:
                    row[consumer["retain"]] = retention["value"]
            else:
                row["retention_status"] = retention
        if row["status"] == "observed" and any(item["status"] != "observed" for item in outcomes):
            row["status"] = "partial"
        results[name] = row
    return observations, results


def _finish(request, consumers, groups, routes, capture, cache, forwards, training):
    projected_bytes=0
    projection_limit=request.get("max_projection_bytes")
    for group in groups:
        products=capture.results.get(group["id"],{}).get("projections",{})
        requested=dict.fromkeys(projection_key(c["project"]) for c in group["consumers"].values() if c["project"])
        for key in requested:
            product=products.get(key,{})
            if product.get("status")!="observed":
                continue
            value=product["value"]
            size=value.get("numeric_payload_bytes") if isinstance(value,dict) else None
            if type(size) is not int or size<0:
                size=len(_canonical(value).encode("utf8"))
            if projection_limit is not None and projected_bytes+size>projection_limit:
                products[key]=_missing("budget_exceeded",f"projection needs {size} bytes; {projection_limit-projected_bytes} remain")
            else:
                projected_bytes+=size
    artifact = None
    if capture.saved:
        try:
            artifact = write_safetensors(request["safetensors"], capture.saved)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            for result in capture.results.values():
                if "safetensors" in result.get("retention", {}):
                    result["retention"]["safetensors"] = _missing("error", exc)
    for group in groups:
        cache.remember(group, capture)
    observations, results = _report(consumers, routes, capture, cache)
    report = {"model_forward_calls": forwards, "observations": observations, "consumers": results,
              "projected_payload_bytes": projected_bytes, "max_projection_bytes": projection_limit,
              "retained_tensor_bytes": capture.retained_bytes, "max_retained_bytes": capture.budget,
              "hook_registrations": capture.hooks, "tensor_reads": capture.reads, "projection_calls": capture.projections,
              "cache": cache.report(), "training": training}
    if artifact is not None:
        report["safetensors"] = artifact
    return report


class AttachedObservation:
    """Attach consumers around a legacy runner's already selected model call."""

    def __init__(self, model, request):
        if not isinstance(request, dict) or request.keys() - {"consumers", "max_retained_bytes", "max_projection_bytes", "safetensors"}:
            raise ValueError("forward_observe attachment requires consumers and optional retention fields")
        self.request = request
        self.model = model
        self.consumers, budget = _normalize_consumers(request)
        self.groups, self.routes = _groups(model, self.consumers)
        self.capture = _Capture(budget)
        self.cache = ObservationCache({}, None, None, [], {}, self.groups)
        self.forwards = 0
        self.training = None
        self.watched_calls = 0
        self.watch_error = None

    def run(self, *args, **kwargs):
        if self.forwards:
            raise ValueError("an observation attachment owns one physical forward")
        self.forwards = 1
        self.training = getattr(self.model, "training", None)
        return self.capture.run(self.model, self.model, args, kwargs, self.groups)

    @contextmanager
    def watch(self, visit):
        """Subscribe to one root call from a runner that already owns the forward."""
        stack = []
        with ExitStack() as scope, ExitStack() as selected:
            def before(module, args, kwargs):
                self.watched_calls += 1
                active = self.watched_calls == visit
                stack.append(active)
                if active:
                    self.forwards = 1
                    self.training = getattr(module, "training", None)
                    selected.enter_context(self.capture.attach(module, self.groups))
                    self.capture.observe((id(module), "input"), {"args": args, "kwargs": kwargs})

            def after(module, args, kwargs, output):
                if stack and stack.pop():
                    try:
                        self.capture.observe((id(module), "output"), output)
                    finally:
                        selected.close()

            try:
                scope.callback(self.model.register_forward_pre_hook(before, with_kwargs=True).remove)
                scope.callback(self.model.register_forward_hook(after, with_kwargs=True, always_call=True).remove)
            except (AttributeError, RuntimeError, TypeError, NotImplementedError) as exc:
                self.watch_error = str(exc)
                scope.close()
            yield

    def report(self):
        return _finish(self.request, self.consumers, self.groups, self.routes, self.capture,
                       self.cache, self.forwards, self.training)


def run_observation(loaded, request, device):
    consumers, budget = _normalize_consumers(request)
    raw_args, raw_kwargs = _frame(request)
    model = loaded.model
    call = model if callable(model) else getattr(model, "forward", None)
    if not callable(call):
        raise NotImplementedError("needs_backend: this model has no callable forward surface")
    training = getattr(model, "training", None)
    groups, routes = _groups(model, consumers)
    capture = _Capture(budget)
    cache = ObservationCache(request, loaded, device, raw_args, raw_kwargs, groups)
    cold = cache.lookup(groups, capture)
    if cold:
        args, kwargs = _tensor_inputs(raw_args, device), _tensor_inputs(raw_kwargs, device)
        capture.run(model, call, args, kwargs, cold)
    return _finish(request, consumers, groups, routes, capture, cache, int(bool(cold)), training)

