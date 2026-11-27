"""Identify the Python execution surfaces actually bound to a cache study."""
import functools
import hashlib
import inspect
import dis
import sys
import types
from pathlib import Path

from .cooperative_lineage import digest
from .model_identity import _byte_chunks, state_sha256


def resolve_factory(study, default):
    name = study.get("provider")
    if name is None:
        return default
    from .extensions import installed
    entries = installed("atlas.cache_experiments")
    if name not in entries:
        raise NotImplementedError(f"needs_backend: install cache experiment provider {name!r}")
    return entries[name].load()


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _literal_tree(value, path=()):
    if value is None or type(value) in (bool, int, float, complex, str, bytes):
        return True
    if id(value) in path or type(value) not in (tuple, list, set, frozenset, dict):
        return False
    trail = (*path, id(value))
    if type(value) is dict:
        return all(_literal_tree(k, trail) and _literal_tree(v, trail) for k,v in value.items())
    return all(_literal_tree(v, trail) for v in value)


class Bindings:
    """File names and source line numbers are not part of the executed Python program identity."""

    def __init__(self, model, chunk):
        self.chunk = chunk
        self.owners = {id(m): ["model", name] for name, m in model.named_modules()}
        self.files, self.codes, self.unresolved = {}, {}, set()

    def source(self, obj):
        try:
            path = inspect.getsourcefile(obj)
        except (TypeError, OSError):
            path = None
        if path not in self.files:
            try:
                self.files[path] = (_sha(Path(path).read_bytes().replace(b"\r\n", b"\n"))
                                    if path and Path(path).is_file() else None)
            except OSError:
                self.files[path] = None
        return self.files[path]

    def code(self, co):
        if co not in self.codes:
            constants = [self.code(x) if isinstance(x, types.CodeType) else self.value(x, (), "constant")
                         for x in co.co_consts]
            keys = ("co_argcount", "co_posonlyargcount", "co_kwonlyargcount", "co_flags",
                    "co_names", "co_varnames", "co_freevars", "co_cellvars")
            self.codes[co] = digest([co.co_code.hex(), getattr(co, "co_exceptiontable", b"").hex(),
                                     [getattr(co, k) for k in keys], constants])
        return self.codes[co]

    @staticmethod
    def declared(obj):
        if inspect.getattr_static(obj, "atlas_execution_identity", None) is None:
            return None
        hook = getattr(obj, "atlas_execution_identity", None)
        if hook is None:
            return None
        # An ordinary instance method on a factory class is evaluated on the constructed provider.
        if isinstance(obj, type) and inspect.isfunction(inspect.getattr_static(obj, "atlas_execution_identity")):
            return None
        result = hook() if callable(hook) else hook
        if result is None:
            return None
        return digest(result)

    def value(self, obj, stack, role, *, globals_=False):
        if obj is None or type(obj) in (bool, int, str):
            return obj
        if isinstance(obj, float):
            return ["float", obj.hex()]
        if isinstance(obj, complex):
            return ["complex", obj.real.hex(), obj.imag.hex()]
        if isinstance(obj, bytes):
            return ["bytes", _sha(obj)]
        if isinstance(obj, Path):
            if obj.is_file():
                h = hashlib.sha256()
                try:
                    with obj.open("rb") as stream:
                        for block in iter(lambda: stream.read(self.chunk), b""):
                            h.update(block)
                except OSError:
                    self.unresolved.add(role + ": captured file cannot be read")
                    return ["unreadable_captured_file"]
                return ["captured_file_contents", h.hexdigest()]
            self.unresolved.add(role + ": captured path has no single readable file")
            return ["path_without_file"]
        if obj is Ellipsis or obj is NotImplemented:
            return [type(obj).__name__]
        if id(obj) in self.owners:
            return self.owners[id(obj)]
        if id(obj) in stack:
            return ["recursive_reference", len(stack)-stack.index(id(obj))]
        trail = (*stack, id(obj))
        if type(obj) in (tuple, list, set, frozenset, dict):
            if type(obj) is dict:
                values = [[self.value(k, trail, role), self.value(v, trail, role)] for k, v in obj.items()]
                values.sort(key=lambda item: digest(item[0]))
            else:
                values = [self.value(v, trail, role) for v in obj]
                if type(obj) in (set, frozenset):
                    values.sort(key=digest)
            return [type(obj).__name__, values]
        if isinstance(obj, (slice, range)):
            return [type(obj).__name__, *[self.value(v, trail, role) for v in (obj.start, obj.stop, obj.step)]]
        if isinstance(obj, types.ModuleType):
            return ["module_dependency", obj.__name__, self.source(obj), str(getattr(obj, "__version__", ""))]
        if isinstance(obj, type):
            return ["type", obj.__qualname__, self.source(obj) or obj.__module__, self.declared(obj)]
        import torch
        if torch.is_tensor(obj):
            if obj.is_meta or obj.layout != torch.strided or obj.is_quantized:
                self.unresolved.add(role + ": opaque captured tensor")
                return ["opaque_tensor", str(obj.dtype), list(obj.shape)]
            h = hashlib.sha256()
            for block in _byte_chunks(obj.detach(), self.chunk):
                h.update(block)
            return ["tensor", str(obj.dtype), list(obj.shape), h.hexdigest()]
        if isinstance(obj, (torch.dtype, torch.device)):
            return [type(obj).__name__, str(obj)]
        if callable(obj):
            return self.call(obj, stack, role, direct_globals=globals_)
        claim = self.declared(obj)
        if claim is not None:
            return ["declared_binding", type(obj).__qualname__, claim]
        if self.source(type(obj)) and (hasattr(obj, "__dict__") or hasattr(type(obj), "__slots__")):
            return ["python_object", type(obj).__qualname__, self.source(type(obj)),
                    self.object_state(obj, trail, role)]
        self.unresolved.add(role + ": opaque " + type(obj).__qualname__)
        return ["opaque", type(obj).__module__, type(obj).__qualname__]

    def object_state(self, obj, trail, role):
        fields = dict(getattr(obj, "__dict__", {}))
        for cls in type(obj).__mro__:
            for name, attr in vars(cls).items():
                if isinstance(attr, types.MemberDescriptorType) and hasattr(obj, name):
                    fields[name] = getattr(obj, name)
        return self.value(fields, trail, role)

    def global_binding(self, obj, trail, role):
        if isinstance(obj, (types.FunctionType, types.MethodType, functools.partial)):
            return self.value(obj, trail, role)
        if isinstance(obj, (types.ModuleType, type, Path)) or _literal_tree(obj):
            return self.value(obj, trail, role)
        # A registry, extension, logger or other process-global object can dispatch dynamically.
        # Its *contents* are outside the direct Python binding scope unless its owner declares them.
        return ["external_global", type(obj).__module__, type(obj).__qualname__, self.declared(obj)]

    def call(self, fn, stack, role, *, direct_globals=True):
        if id(fn) in stack:
            return ["recursive_callable", len(stack)-stack.index(id(fn))]
        trail = (*stack, id(fn))
        claim = self.declared(fn)
        if isinstance(fn, functools.partial):
            return ["partial", self.call(fn.func, trail, role), self.value(fn.args, trail, role),
                    self.value(fn.keywords, trail, role), claim]
        if inspect.ismethod(fn):
            return ["method", self.call(fn.__func__, trail, role, direct_globals=direct_globals),
                    self.value(fn.__self__, trail, role), claim]
        if inspect.isfunction(fn):
            closure = []
            for name, cell in zip(fn.__code__.co_freevars, fn.__closure__ or ()):
                try:
                    bound = cell.cell_contents
                except ValueError:
                    closure.append([name, "empty_cell"])
                    continue
                closure.append([name, self.value(bound, trail, role + "." + name)])
            deps = {n: self.global_binding(fn.__globals__[n], trail, role + "." + n)
                    for n in fn.__code__.co_names if direct_globals and n in fn.__globals__}
            return ["python", fn.__qualname__, self.source(fn), self.code(fn.__code__),
                    self.value(fn.__defaults__, trail, role), self.value(fn.__kwdefaults__, trail, role),
                    closure, deps, claim]
        if isinstance(fn, type):
            return ["factory_class", fn.__qualname__, self.source(fn),
                    self.call(fn.__init__, trail, role + ".__init__"), claim]
        if inspect.isbuiltin(fn) or inspect.ismethoddescriptor(fn):
            module = getattr(fn, "__module__", None) or getattr(getattr(fn, "__objclass__", None), "__module__", None)
            if direct_globals and module != "builtins" and claim is None:
                self.unresolved.add(role + ": native symbol " + str(getattr(fn, "__qualname__", "")))
            return ["native_symbol", module, getattr(fn, "__qualname__", None), claim]
        entry = type(fn).__call__
        if inspect.isfunction(entry):
            state = claim if claim is not None else self.object_state(fn, trail, role)
            if claim is None and not (hasattr(fn, "__dict__") or hasattr(type(fn), "__slots__")):
                self.unresolved.add(role + ": callable instance state")
            return ["python_callable", self.call(entry, trail, role), state]
        graph = getattr(fn, "code", None)
        if isinstance(graph, str):
            return ["exposed_program", type(fn).__qualname__, _sha(graph.encode()), claim]
        if not claim:
            self.unresolved.add(role + ": opaque callable " + type(fn).__qualname__)
        return ["declared_callable" if claim else "opaque_callable", type(fn).__qualname__, claim]

    def surface(self, fn, role):
        # A self-report can bind opaque native code or captured state without discarding observable code.
        prior = self.unresolved
        self.unresolved = set()
        description = self.call(fn, (), role)
        claim = self.declared(fn)
        owner = getattr(fn, "__self__", None)
        if claim is None and owner is not None:
            claim = self.declared(owner)
        missing = sorted(self.unresolved)
        self.unresolved = prior
        if claim is None:
            self.unresolved.update(missing)
        record = dict(sha256=digest(description), kind=description[0], declared=claim,
                      declared_covers=missing if claim else [])
        target = fn.__func__ if inspect.ismethod(fn) else fn
        if inspect.isfunction(target):
            record.update(qualified_name=target.__qualname__, source_sha256=self.source(target),
                          code_sha256=self.code(target.__code__))
        return record

    def direct_attributes(self, module, fn):
        """Record direct self.attr reads, including instance replacements of helper methods."""
        fn = getattr(fn, "__func__", fn)
        seen = {}
        for target in (fn, inspect.unwrap(fn)):
            if not inspect.isfunction(target) or not target.__code__.co_argcount:
                continue
            first = target.__code__.co_varnames[0]
            instructions = list(dis.get_instructions(target))
            written = {i.argval for i in instructions if i.opname in ("STORE_ATTR", "DELETE_ATTR")}
            for lhs, rhs in zip(instructions, instructions[1:]):
                name = rhs.argval
                if (lhs.opname != "LOAD_FAST" or lhs.argval != first or rhs.opname not in ("LOAD_ATTR", "LOAD_METHOD")
                        or name in seen or name in written):
                    continue
                static = inspect.getattr_static(module, name, None)
                if isinstance(static, property):
                    seen[name] = ["property", self.surface(static.fget, "property." + name)]
                elif static is not None:
                    bound = getattr(module, name)
                    if name == "config" and callable(getattr(bound, "to_dict", None)):
                        seen[name] = ["model_config"]
                    elif id(bound) in self.owners:
                        seen[name] = self.owners[id(bound)]
                    elif callable(bound):
                        seen[name] = ["callable", self.surface(bound, "self." + name)]
                    elif type(bound) in (str, bytes, int, float, bool, tuple, list) or bound is None:
                        seen[name] = ["value", digest(self.value(bound, (), "self." + name))]
        return seen


def model_identity(model, chunk, factory, *, include_nonpersistent=False):
    import torch

    config = getattr(model, "config", None)
    config = config.to_dict() if callable(getattr(config, "to_dict", None)) else None
    if config is not None:
        config = {k:v for k,v in config.items() if k != "_name_or_path"}
    seen = Bindings(model, chunk)
    modules = []
    # Distinct modules frequently share an implementation. Cache only default class-method bindings.
    defaults = {}
    for name, layer in model.named_modules():
        bound = layer.forward
        func = getattr(bound, "__func__", None)
        if func is not None and "forward" not in vars(layer) and seen.declared(layer) is None:
            if func not in defaults:
                defaults[func] = seen.surface(func, "module.forward")
            forward = defaults[func]
        else:
            forward = seen.surface(bound, "forward:" + name)
        hooks = []
        for key in ("_forward_pre_hooks", "_forward_hooks"):
            for handle, fn in getattr(layer, key, {}).items():
                hooks.append([key, handle in getattr(layer, key + "_with_kwargs", {}),
                              handle in getattr(layer, key + "_always_called", {}),
                              seen.surface(fn, "forward hook:" + name)])
        dispatch = {}
        if type(layer).__call__ is not torch.nn.Module.__call__:
            dispatch["__call__"] = seen.surface(type(layer).__call__, name + ".__call__")
        if callable(getattr(layer, "_call_impl", None)) and (
                "_call_impl" in vars(layer) or getattr(type(layer), "_call_impl", None) is not torch.nn.Module._call_impl):
            dispatch["_call_impl"] = seen.surface(layer._call_impl, name + "._call_impl")
        compiled = getattr(layer, "_compiled_call_impl", None)
        modules.append([name, type(layer).__qualname__, forward, seen.direct_attributes(layer, bound), hooks, dispatch,
                        seen.surface(compiled, "compiled:" + name) if compiled is not None else None])
    provider = seen.surface(factory, "provider_factory")
    return dict(state=state_sha256(model, chunk, include_nonpersistent=include_nonpersistent),
                config=digest(config), model_class=type(model).__qualname__,
                modules=digest(modules), root_forward=modules[0][2], factory=provider,
                torch=str(torch.__version__), python=sys.implementation.cache_tag,
                identity_version=2, unresolved=sorted(seen.unresolved),
                scope="stored model state, config, effective Python forward, direct self bindings, instance hooks and factory, with reported runtime versions")


def experiment_identity(model, prepared, chunk):
    seen = Bindings(model, chunk)
    variants = {}
    for _, exp in prepared:
        previous = seen.unresolved
        seen.unresolved = set()
        seen.owners[id(exp)] = ["experiment_instance", type(exp).__qualname__]
        roles = {"measure": exp.measure}
        for attr in ("_forward", "_layout", "_fork", "_codec", "_suffix"):
            method = getattr(exp, attr, None)
            if callable(method):
                roles[attr] = method
        observed = {name:seen.surface(fn, name) for name, fn in roles.items()}
        claim = seen.declared(exp)
        record = dict(methods=observed, provider_declared=claim, declared_covers=sorted(seen.unresolved) if claim else [])
        missing = seen.unresolved
        seen.unresolved = previous
        if not claim:
            seen.unresolved.update(missing)
        variants[digest(record)] = record
    return dict(variants=[variants[k] for k in sorted(variants)], unresolved=sorted(seen.unresolved),
                scope="bound measurement and exposed cache operations plus explicit provider claims, excluding unreported native kernels and external dispatch state")


def check_frozen_model(payload, current, model, chunk, allow_historical=False):
    """Compare the evidence actually present in a historical or current calibration record."""
    recorded = payload["model"]
    if recorded.get("identity_version") == 2:
        if "experiment_implementation" not in payload:
            raise ValueError("incomplete v2 freeze: the bound experiment identity is missing")
        if recorded != current:
            raise ValueError("frozen cache decision differs in model, executed forward or provider factory")
        return "matched recorded execution bindings"
    fields = {"state", "config", "modules", "model_class", "torch"}
    if set(recorded) != fields or "experiment_implementation" in payload:
        raise ValueError("unrecognized cache freeze identity format")
    if allow_historical is not True:
        raise ValueError("legacy freeze lacks the executed cache implementation identity, use an explicit historical coordinate replay or repeat fit")
    reader = Bindings(model, chunk)
    classes = sorted({type(m) for m in model.modules()}, key=lambda c: (c.__qualname__, c.__module__))
    old_module_index = digest([[c.__qualname__, reader.source(c)] for c in classes])
    available = {k:current[k] for k in fields}
    available["modules"] = old_module_index
    changed = sorted(k for k in fields if recorded[k] != available[k])
    if changed:
        raise ValueError(f"historical cache model evidence differs for {changed}")
    return "historical implementation unavailable"
