"""One weighted SGD direction and reversible candidate measurements on a resident model."""
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import threading
import weakref

import torch

from .model_identity import _byte_chunks
from .parameter_edit import ParameterEditRestoreError
from .stream_training_loss import AffineControlMismatch, causal_objective, linear_causal_objective
from .tensor_alias import _starts, shares_elements


_locks = weakref.WeakKeyDictionary()
_lock_guard = threading.Lock()


def _lock(model):
    with _lock_guard:
        return _locks.setdefault(model, threading.RLock())


def _tensor_digest(tensor, chunk):
    h = hashlib.sha256()
    for part in _byte_chunks(tensor, chunk):
        h.update(part)
    return "sha256:" + h.hexdigest()


def _hash_row(h, value, chunk):
    if torch.is_tensor(value):
        h.update(b"T")
        _hash_row(h, str(value.dtype), chunk)
        _hash_row(h, tuple(value.shape), chunk)
        for part in _byte_chunks(value, chunk):
            h.update(part)
    elif isinstance(value, dict):
        h.update(b"M"+len(value).to_bytes(8,"little"))
        for k in sorted(value):
            _hash_row(h,k,chunk)
            _hash_row(h,value[k],chunk)
    elif isinstance(value,(tuple,list)):
        h.update((b"R" if isinstance(value,tuple) else b"L")+len(value).to_bytes(8,"little"))
        for item in value:
            _hash_row(h,item,chunk)
    else:
        raw = json.dumps(value,allow_nan=False,ensure_ascii=False).encode("utf8")
        h.update(b"V"+len(raw).to_bytes(8,"little"))
        h.update(raw)


def _batches(source):
    return iter(source() if callable(source) else source)


def _tiles(tensor, chunk):
    """Return views bound by the update's working-byte budget, including strided parameters."""
    if tensor.numel() * max(8, tensor.element_size()) <= chunk:
        yield ()
        return
    axis = max(range(tensor.ndim), key=tensor.size)
    mid = tensor.size(axis) // 2
    for start, stop in ((0, mid), (mid, tensor.size(axis))):
        part = (slice(None),)*axis + (slice(start, stop),)
        for suffix in _tiles(tensor[part], chunk):
            yield (part, *suffix)


def _view(t, path):
    for index in path:
        t = t[index]
    return t


def _internal_overlap(p):
    status = torch._debug_has_internal_overlap(p)
    if status != 2:
        return bool(status)
    axes = sorted((s,n) for s,n in zip(p.stride(),p.shape) if n>1)
    span = 1
    for stride, size in axes:
        if stride < span:
            previous = None
            for start in _starts(0,axes):
                if start == previous:
                    return True
                previous = start
            return False
        span += stride*(size-1)
    return False


def _select(model, names):
    named = dict(model.named_parameters(remove_duplicate=False))
    if not names or isinstance(names, str):
        raise ValueError("select one or more named parameters")
    selected, aliases, seen = {}, {}, set()
    for name in names:
        if name not in named:
            raise ValueError(f"unknown trainable target {name!r}")
        p = named[name]
        if id(p) in seen:
            continue
        if not p.is_floating_point() or p.is_meta or p.layout != torch.strided or not p.numel():
            raise ValueError(f"{name!r} requires a nonempty resident floating parameter")
        if _internal_overlap(p):
            raise ValueError(f"{name!r} has internally overlapping writable coordinates")
        selected[name] = p
        aliases[name] = [n for n,q in named.items() if q is p]
        seen.add(id(p))
    # Shared Parameter objects have one physical gradient. Distinct overlapping leaves may have two.
    indexed = defaultdict(list)
    for n,q in [*named.items(), *model.named_buffers(remove_duplicate=False)]:
        if q.layout == torch.strided and not q.is_meta and q.numel():
            indexed[q.device, q.untyped_storage().data_ptr()].append((n,q))
    for name,p in selected.items():
        for other,q in indexed[p.device, p.untyped_storage().data_ptr()]:
            if q is not p and shares_elements(p,q):
                raise NotImplementedError(f"needs_backend: simultaneous gradient/update semantics for overlapping {name} and {other}")
    return selected, aliases, set(indexed)


@contextmanager
def _differentiable_eval(model, params):
    flags = [(m, m.training) for m in model.modules()]
    original = [(p, p.requires_grad) for p in model.parameters()]
    active = {id(p) for p in params}
    try:
        for m, _ in flags:
            m.training = False
        for p, old in original:
            desired = id(p) in active
            if desired != old:
                p.requires_grad_(desired)
        yield
    finally:
        for p, old in original:
            if p.requires_grad != old:
                p.requires_grad_(old)
        for m, old in flags:
            m.training = old


class _Tape:
    def __init__(self, resident, policy):
        self.resident = resident
        self.policy = policy
        self.nonresident = {}
        self.saved = 0
        self.offloaded = 0

    def pack(self, value):
        stack = value.detach()
        self.saved += stack.nbytes
        if stack.layout == torch.strided and stack.numel():
            storage = stack.untyped_storage()
            key = stack.device, storage.data_ptr()
            if key not in self.resident:
                self.nonresident[key] = storage.nbytes()
                if self.policy == "cpu" and stack.device.type != "cpu":
                    stack = stack.cpu()
                    self.offloaded += stack.nbytes
        return value.device, stack

    @staticmethod
    def unpack(item):
        device, value = item
        return value.to(device)


class _Gradients:
    """Move each completed leaf gradient into its accumulator before the next leaf is visited."""
    def __init__(self, targets, accumulators, storage, chunk, counters, scope, in_backward, sink=None):
        self.targets, self.accumulators = targets, accumulators
        self.storage, self.chunk, self.counters = storage, chunk, counters
        self.sink = sink
        self.release = in_backward and all(callable(getattr(p,"register_post_accumulate_grad_hook",None))
                                           and not getattr(p,"_post_accumulate_grad_hooks",None)
                                           for p in targets.values())
        counters["gradient_collection"] = "release_after_leaf" if self.release else "autograd_grad"
        if self.release:
            for name,p in targets.items():
                scope.callback(setattr,p,"grad",p.grad)
                p.grad = None
                def take(leaf, name=name):
                    grad = leaf.grad
                    self.counters["peak_microbatch_gradient_bytes"] = max(
                        self.counters["peak_microbatch_gradient_bytes"],grad.nbytes)
                    self.add(name,grad)
                    leaf.grad = None
                scope.callback(p.register_post_accumulate_grad_hook(take).remove)

    def add(self, name, grad):
        if grad.layout != torch.strided:
            raise NotImplementedError("needs_backend: sparse gradient accumulator")
        if self.sink is not None:
            self.sink(name, grad.detach())
            return
        if name not in self.accumulators:
            p = self.targets[name]
            dtype = torch.float64 if p.dtype == torch.float64 else torch.float32
            self.accumulators[name] = torch.zeros_like(p,dtype=dtype,device=self.storage)
        acc = self.accumulators[name]
        for tile in _tiles(acc,self.chunk):
            dest = _view(acc,tile)
            dest.add_(_view(grad.detach(),tile).to(device=dest.device,dtype=dest.dtype))

    def collect(self, loss):
        params = tuple(self.targets.values())
        if self.release:
            loss.backward(inputs=params)
        else:
            grads = torch.autograd.grad(loss,params,allow_unused=True)
            self.counters["peak_microbatch_gradient_bytes"] = max(
                self.counters["peak_microbatch_gradient_bytes"],sum(g.nbytes for g in grads if g is not None))
            for name,g in zip(self.targets,grads):
                if g is not None:
                    self.add(name,g)
        self.counters["backward_calls"] += 1


def _objective(model, batch, objective, counter):
    counter["objective_calls"] += 1
    loss, mass = objective(model, batch)
    mass = float(mass)
    if not torch.is_tensor(loss) or loss.ndim != 0 or not math.isfinite(mass) or mass < 0:
        raise ValueError("an objective must return a scalar loss sum and nonnegative finite mass")
    value = float(loss.detach())
    if not math.isfinite(value) or mass == 0 and value != 0:
        raise FloatingPointError("nonfinite summed loss or nonzero loss at zero mass")
    return loss, value, mass


def _record_tape(tape, counters):
    counters["peak_nonparameter_saved_storage_bytes"] = max(
        counters["peak_nonparameter_saved_storage_bytes"],sum(tape.nonresident.values()))
    counters["peak_saved_tensor_logical_bytes"] = max(counters["peak_saved_tensor_logical_bytes"],tape.saved)
    counters["activation_offload_bytes"] += tape.offloaded


def _score(model, source, objective, counters, chunk, key, collector=None, tape_options=None):
    total, mass, groups = 0., 0., defaultdict(lambda: [0.,0.])
    count = 0
    signature = hashlib.sha256()
    for batch in _batches(source):
        _hash_row(signature, key(batch) if key is not None else batch, chunk)
        with torch.set_grad_enabled(collector is not None):
            if collector is None:
                _, value, weight = _objective(model,batch,objective,counters)
            else:
                tape = _Tape(*tape_options)
                with torch.autograd.graph.saved_tensors_hooks(tape.pack,tape.unpack):
                    loss, value, weight = _objective(model,batch,objective,counters)
                if weight and loss.requires_grad:
                    collector.collect(loss)
                    counters["validation_backward_calls"] += 1
                _record_tape(tape,counters)
                del loss
        count += 1
        total += value
        mass += weight
        if isinstance(batch, dict) and "source" in batch:
            group = groups[batch["source"]]
            group[0] += value
            group[1] += weight
    if not math.isfinite(mass) or not math.isfinite(total) or mass <= 0:
        raise ValueError("validation needs a positive finite total mass and finite loss")
    return dict(loss=total/mass, mass=mass, batches=count, panel_digest=signature.hexdigest(),
                by_source={n:v/w for n,(v,w) in groups.items() if w})


def stream_step(model, train, *, parameters, objective=causal_objective, validation=None, step_sizes=(),
                commit=False, clip_norm=None, storage_device="cpu", chunk_bytes=1<<20,
                activation_storage="native", on_event=None, validation_tolerances=None, batch_key=None,
                release_leaf_gradients=True, backtrack=None, validation_tangent=False):
    """Differentiate the deterministic evaluation program on one microbatch at a time.

    An objective returns (sum of weighted losses, sum of weights) and must leave the
    model state unchanged. Call under the resident session's own exclusion boundary.
    Trials share a replayable validation source. With one fixed step, validation is optional.
    `commit` explicitly applies the winning direction to the original Parameter objects.
    """
    if type(chunk_bytes) is not int or chunk_bytes < 8 or activation_storage not in ("native","cpu"):
        raise ValueError("supply chunk_bytes >= 8 and activation_storage='native' or 'cpu'")
    steps = list(map(float, step_sizes))
    if backtrack is not None:
        if steps or validation is None:
            raise ValueError("adaptive backtracking needs validation and supplies its own step sizes")
        initial, ratio, trials = float(backtrack["initial_step"]),float(backtrack["shrink"]),backtrack["max_trials"]
        armijo = float(backtrack.get("armijo",0))
        if not 0 < ratio < 1 or type(trials) is not int or trials < 1 or not 0 <= armijo < 1:
            raise ValueError("invalid backtracking budget, shrink factor or Armijo coefficient")
        steps = [initial * ratio**index for index in range(trials)]
    if validation_tangent and validation is None:
        raise ValueError("a validation tangent needs a validation panel")
    if any(not math.isfinite(s) or s <= 0 for s in steps) or len(set(steps)) != len(steps):
        raise ValueError("candidate learning rates must be distinct positive finite numbers")
    if clip_norm is not None and (not math.isfinite(clip_norm) or clip_norm < 0):
        raise ValueError("clip_norm must be nonnegative and finite")
    bounds = dict(validation_tolerances or {})
    if any(not math.isfinite(v) or v < 0 for v in bounds.values()):
        raise ValueError("source loss tolerances must be nonnegative and finite")
    if validation is None and (len(steps) > 1 or bounds):
        raise ValueError("step selection or protected sources need a replayable validation panel")
    if steps and validation is not None and not callable(validation) and iter(validation) is validation:
        raise ValueError("supply a factory to reopen the validation iterator for each candidate")
    if type(commit) is not bool or type(release_leaf_gradients) is not bool:
        raise ValueError("commit and release_leaf_gradients must be boolean")
    with _lock(model), torch.inference_mode(False), torch.enable_grad():
        targets, aliases, resident = _select(model, parameters)
        with _differentiable_eval(model, targets.values()):
            return _run(model, train, objective, targets, aliases, resident, validation, steps, commit,
                        clip_norm, storage_device, chunk_bytes, activation_storage, on_event, bounds, batch_key,
                        release_leaf_gradients, backtrack, validation_tangent)


def _run(model, train, objective, targets, aliases, resident, validation, steps, commit, clip, storage,
         chunk, activations, callback, bounds, key, release, backtrack, validation_tangent):
    counters = dict(objective_calls=0, forward_calls=0, backward_calls=0, validation_backward_calls=0, train_microbatches=0,
                    peak_saved_tensor_logical_bytes=0, peak_nonparameter_saved_storage_bytes=0,
                    activation_offload_bytes=0, peak_microbatch_gradient_bytes=0, snapshot_bytes=0)
    def count_forward(module, args):
        counters["forward_calls"] += 1
    def event(name, **entry):
        if callback is not None:
            callback({"event":name, **entry})
    counted = getattr(objective, "atlas_forward_root", model)
    hook = counted.register_forward_pre_hook(count_forward)
    counters["forward_scope"] = "model root" if counted is model else "declared objective backbone"
    acc, snapshots, before, trials = {}, {}, {}, []
    total, mass, success = 0., 0., False
    @torch.no_grad()
    def apply(step):
        nonlocal changed
        changed = True
        for n,base in snapshots.items():
            p = targets[n]
            if step == 0:
                p.copy_(base)
            else:
                for tile in _tiles(base, chunk):
                    g = _view(acc[n], tile)
                    new = _view(base,tile).to(g.dtype).add(g, alpha=-step*factor)
                    dest = _view(p,tile)
                    dest.copy_(new)
                    if not torch.isfinite(dest).all():
                        raise FloatingPointError(f"nonfinite stored update at {n}")
    changed = False
    gradient_scope = ExitStack()
    try:
        for field in getattr(objective,"atlas_tile_ledger",{}):
            objective.atlas_tile_ledger[field] = 0
        collector = _Gradients(targets,acc,storage,chunk,counters,gradient_scope,release)
        try:
            control = objective.atlas_calibrate() if callable(getattr(objective, "atlas_calibrate", None)) else None
        except AffineControlMismatch as exc:
            exc.forward_calls = counters["forward_calls"]
            raise
        for batch in _batches(train):
            tape = _Tape(resident, activations)
            with torch.autograd.graph.saved_tensors_hooks(tape.pack,tape.unpack):
                loss, value, weight = _objective(model, batch, objective, counters)
            if weight and loss.requires_grad:
                collector.collect(loss)
            del loss
            total += value
            mass += weight
            counters["train_microbatches"] += 1
            _record_tape(tape,counters)
            event("train_microbatch", index=counters["train_microbatches"], mass=weight, loss_sum=value)
        gradient_scope.close()
        if mass <= 0 or not math.isfinite(mass) or not math.isfinite(total):
            raise ValueError("training needs a positive finite total mass and finite loss")
        norm = 0.
        for a in acc.values():
            a.div_(mass)
            for tile in _tiles(a, chunk):
                norm = math.hypot(norm, float(torch.linalg.vector_norm(_view(a,tile),dtype=torch.float64)))
        if not math.isfinite(norm):
            raise FloatingPointError("nonfinite accumulated gradient")
        factor = min(1., clip/norm) if clip is not None and norm else 1.
        counters["gradient_accumulator_bytes"] = sum(t.nbytes for t in acc.values())
        counters["selected_parameter_bytes"] = sum(t.nbytes for t in targets.values())
        baseline, slope = None, None
        armijo = float(backtrack.get("armijo", 0.)) if backtrack else 0.
        if validation is not None:
            if validation_tangent or armijo:
                slope_sum = 0.
                def add_slope(name, grad):
                    nonlocal slope_sum
                    if name not in acc:
                        return
                    for tile in _tiles(grad,chunk):
                        direction = _view(acc[name],tile)
                        g = _view(grad,tile).to(device=direction.device,dtype=torch.float64)
                        slope_sum -= float((direction * g).sum()) * factor
                with ExitStack() as scope:
                    sink = _Gradients(targets,{},storage,chunk,counters,scope,release,sink=add_slope)
                    baseline = _score(model,validation,objective,counters,chunk,key,sink,(resident,activations))
                slope = slope_sum / baseline["mass"]
                if not math.isfinite(slope):
                    raise FloatingPointError("nonfinite validation directional derivative")
            else:
                baseline = _score(model,validation,objective,counters,chunk,key)
        if baseline is not None and bounds.keys() - baseline["by_source"].keys():
            raise ValueError("a protected validation source has no positive mass")
        best, chosen, candidate_score, edits = baseline, 0., None, []
        def receipts():
            result = []
            for n in snapshots:
                p = targets[n]
                after = _tensor_digest(p,chunk)
                result.append(dict(parameter=n, aliases=aliases[n], shape=list(p.shape), dtype=str(p.dtype),
                                   numel=p.numel(), before_digest=before[n], after_digest=after,
                                   changed=before[n]!=after))
            return result
        if steps and norm and factor:
            for n in acc:
                snapshots[n] = targets[n].detach().to(storage,copy=True)
                before[n] = _tensor_digest(snapshots[n],chunk)
            counters["snapshot_bytes"] = sum(t.nbytes for t in snapshots.values())
            for step in steps:
                try:
                    apply(step)
                    score = _score(model,validation,objective,counters,chunk,key) if validation is not None else None
                except FloatingPointError as error:
                    trial = dict(step=step, valid=False, reason=str(error))
                else:
                    if baseline is not None and (score["panel_digest"] != baseline["panel_digest"] or
                                                 score["mass"] != baseline["mass"]):
                        raise ValueError("validation inputs or weights changed during candidate comparison")
                    valid = score is None or all(score["by_source"].get(s, math.inf)-baseline["by_source"][s] <= t
                                                 for s,t in bounds.items())
                    if armijo:
                        valid = valid and slope < 0 and score["loss"] <= baseline["loss"] + armijo * step * slope
                    trial = dict(step=step, valid=valid, validation=score)
                    if slope is not None:
                        trial["linearized_validation_loss"] = baseline["loss"] + step*slope
                        trial["validation_taylor_residual"] = score["loss"] - trial["linearized_validation_loss"]
                    if valid and (score is None or score["loss"] < best["loss"]):
                        best, chosen = score, step
                        edits = receipts()
                trials.append(trial)
                apply(0)
                event("trial", **trial)
                if backtrack and chosen:
                    break
        if chosen:
            if commit:
                apply(chosen)
                if receipts() != edits:
                    raise RuntimeError("selected update differs from the candidate tested on validation")
            candidate_score = best["loss"] if best is not None else None
        adopted = bool(commit and chosen and any(x["changed"] for x in edits))
        event("decision", chosen_step=chosen, committed=adopted)
        report = dict(committed=adopted, chosen_step=chosen, train_loss=total/mass, train_mass=mass,
                      gradient_norm=norm, gradient_scale=factor, edits=edits,
                      validation_directional_derivative=slope,
                      validation_before=baseline["loss"] if baseline else None,
                      validation_after=(candidate_score if adopted else baseline["loss"]) if baseline else None,
                      candidate_validation_loss=candidate_score, validation_baseline=baseline,
                      trials=trials, resources=counters, unconnected_parameters=[n for n in targets if n not in acc],
                      scope="weighted SGD on the deterministic evaluation forward; parameter-only transaction")
        if control is not None:
            report["readout_control"] = control
            counters["vocabulary_tiles"] = dict(objective.atlas_tile_ledger)
        success = adopted
        return report
    finally:
        gradient_scope.close()
        hook.remove()
        if changed and not success:
            try:
                apply(0)
                if any(_tensor_digest(targets[n],chunk) != before[n] for n in snapshots):
                    raise RuntimeError("restored bytes differ")
            except BaseException as exc:
                raise ParameterEditRestoreError("failed to restore resident SGD parameters") from exc


def rows_source(value):
    if isinstance(value, (str, Path)) or isinstance(value, dict) and "path" in value:
        path = Path(value["path"] if isinstance(value, dict) else value)
        expected = value.get("sha256") if isinstance(value, dict) else None
        if expected is not None and (not isinstance(expected,str) or len(expected.removeprefix("sha256:")) != 64):
            raise ValueError("expected a SHA-256 digest for the JSONL source")
        def records():
            sha = hashlib.sha256() if expected is not None else None
            with path.open("rb") as source:
                for line in source:
                    if sha is not None:
                        sha.update(line)
                    if line.strip():
                        yield json.loads(line)
            if sha is not None and sha.hexdigest() != expected.removeprefix("sha256:"):
                raise ValueError("training or validation file differs from its submitted SHA-256")
        return records
    return value


def stream_request(model, req, *, on_event=None):
    """Run a JSON study. An installed atlas.training_objectives function takes
    (resident model, microbatch, objective configuration) and returns (loss sum, mass).
    """
    options = {k:req[k] for k in ("parameters", "step_sizes", "commit", "clip_norm", "storage_device",
                                   "chunk_bytes", "activation_storage", "validation_tolerances",
                                   "release_leaf_gradients", "backtrack", "validation_tangent") if k in req}
    def run(objective):
        return stream_step(model, rows_source(req["train"]), objective=objective, validation=rows_source(req.get("validation")),
                           on_event=on_event, **options)
    declaration = req.get("linear_readout")
    target = req.get("objective")
    if target is not None:
        from .extensions import installed
        if declaration is not None:
            raise ValueError("choose one of objective and linear_readout")
        if not isinstance(target, dict) or not isinstance(target.get("kind"), str) or not target["kind"]:
            raise ValueError("objective.kind must name an installed training objective")
        provider = installed("atlas.training_objectives").get(target["kind"])
        if provider is None:
            raise NotImplementedError(f"needs_backend: no training objective {target['kind']!r}")
        read = provider.load()
        if not callable(read):
            raise TypeError(f"training objective {target['kind']!r} must be callable")
        result = run(lambda resident, row: read(resident, row, target))
        result["training_objective"] = {"kind": target["kind"], "entry_point": provider.value}
        return result
    if declaration is None:
        return run(causal_objective)
    declaration = dict(declaration)
    if not declaration.pop("discover", False):
        return run(linear_causal_objective(model, **declaration))
    from .stream_training_discovery import discover_affine
    with _lock(model):
        fallback = declaration.pop("fallback", "native")
        if fallback not in ("native","error"):
            raise ValueError("fallback must be 'native' or 'error'")
        with _differentiable_eval(model, ()):
            discovery = discover_affine(model,declaration["control"],declaration.get("output_path"))
        declaration["output_path"] = discovery["output_path"]
        calls = discovery["n_forward"]
        paths = discovery["affine_paths"]
        if len(paths) == 1:
            try:
                tiled = linear_causal_objective(model, **paths[0], **declaration)
            except NotImplementedError as exc:
                reason = str(exc)
            else:
                try:
                    result = run(tiled)
                except AffineControlMismatch as exc:
                    calls += exc.forward_calls
                    reason = str(exc)
                else:
                    discovery["route"] = "tiled affine"
                    result["readout_discovery"] = discovery
                    result["resources"]["forward_calls"] += calls
                    result["resources"]["discovery_control_calls"] = calls
                    result["resources"]["forward_scope"] += " and native discovery control"
                    return result
        else:
            reason = f"observed {len(paths)} token-callable affine decompositions on the control"
        if fallback == "error":
            raise ValueError(reason)
        result = run(partial(causal_objective, output_path=discovery["output_path"]))
        discovery.update(route="native logits", reason=reason)
        result["readout_discovery"] = discovery
        result["resources"]["forward_calls"] += calls
        result["resources"]["discovery_control_calls"] = calls
        result["resources"]["forward_scope"] += " and discovery controls"
        return result
