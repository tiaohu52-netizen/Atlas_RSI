"""Research one already loaded model at its acknowledged generation boundary."""
import json
import hashlib
import math
import random
from pathlib import Path

import torch

from .cooperative_measure import isolate_torch_rng
from .cooperative_patch import next_chain
from .live_distribution import measure
from .loop_graph_profile import suspend_graph
from .nodes.generation import _call_forward, _call_plain, _last_logits, _split_output
from .parameter_edit import ParameterEditRestoreError
from .weight_coordinates import WeightCoordinates
from .specimens.readouts import child, _take


def _rows(panel):
    if isinstance(panel, dict) and "path" in panel:
        with Path(panel["path"]).open(encoding="utf8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
    else:
        yield from panel


class CheckedRows:
    """Reopen the panel on each pass and verify the exact logical rows before a score is used."""
    def __init__(self, panel):
        self.panel = panel
        self.receipt = None

    def __iter__(self):
        h = hashlib.sha256()
        count = 0
        for row in _rows(self.panel):
            raw = json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False,
                             separators=(",", ":")).encode("utf8")
            h.update(len(raw).to_bytes(8, "little"))
            h.update(raw)
            count += 1
            yield row
        receipt = {"rows": count, "sha256": h.hexdigest()}
        if self.receipt is not None and self.receipt != receipt:
            raise ValueError("reference panel changed between measurements")
        self.receipt = receipt


def token_scores(live, ids):
    if not ids or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("supply an integer prefix")
    ids = torch.tensor([ids], device=live.device, dtype=torch.long)
    def forward():
        if live._cache_kwargs:
            return _call_forward(live.model, ids, use_cache=False, **live._tail)
        return _call_plain(live.model, ids, **live._tail)
    try:
        out = forward()
    except TypeError as exc:
        if not live._tail or "logits_to_keep" not in str(exc) or "unexpected keyword" not in str(exc):
            raise
        live._tail, live._tail_rejection = {}, str(exc)
        out = forward()
    return _last_logits(_split_output(out)[0], live._expected_vocab)[0]


def _token_loss(live, item, chunk):
    token = item["target"]
    row = token_scores(live, item["prefix"])
    if type(token) is not int or not 0 <= token < row.numel():
        raise ValueError("reference token outside the actual output vocabulary")
    if chunk is None:
        chunk = live.observations.vocab_chunk_size or row.numel()
    return measure(row, token, chunk)["selected_nll_nats"]


def _coordinate_mse(live, item, objective):
    from .specimens.input_trees import bind_inputs
    values, _, _, _, bind = bind_inputs(item["inputs"], item["inputs"], live.device, preserve_scalars=False)
    output = live.model(**bind(values), **item.get("constants", {}))
    for key in objective["path"]:
        output = child(output, key)
    coords, targets = objective["coordinates"], item["target"]
    if (not torch.is_tensor(output) or not output.is_floating_point() or not coords or
            any(type(i) is not int or not 0 <= i < output.numel() for i in coords) or len(coords) != len(targets)):
        raise ValueError("supply valid flat output coordinates and a target for each")
    actual = _take(output.detach(), coords).cpu().double()
    desired = torch.as_tensor(targets, dtype=torch.float64)
    if desired.shape != actual.shape:
        raise ValueError("each coordinate needs one scalar target")
    return (actual - desired).square().mean().item()


@torch.no_grad()
def _loss(live, panel, chunk, objective=None, on_row=None):
    objective = objective or {"kind": "token_nll"}
    kind = objective["kind"]
    if kind == "token_nll":
        read = lambda item: _token_loss(live, item, chunk)
    elif kind == "coordinate_mse":
        read = lambda item: _coordinate_mse(live, item, objective)
    else:
        provider = installed("atlas.resident_objectives").get(kind)
        if provider is None:
            raise NotImplementedError(f"needs_backend: no resident objective {kind!r}")
        read = lambda item, fn=provider.load(): fn(live, item, objective)
    total = mass = 0.
    for item in _rows(panel):
        weight = float(item.get("weight", 1))
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("reference weights must be finite and nonnegative")
        if weight:
            value = float(read(item))
            total += weight * value
            mass += weight
            if on_row is not None:
                on_row(item, value, weight)
    if mass<=0:
        raise ValueError("reference panel has no positive mass")
    if not math.isfinite(total) or not math.isfinite(mass):
        raise ValueError("nonfinite reference measure")
    return total / mass


def _screen(live, req):
    """Rank sparse directions by observed perturbations on the fit panel only."""
    policy = req["screen"]
    rng = random.Random(policy["seed"])
    pool = policy.get("parameters")
    params = dict(live.model.named_parameters())
    if pool is None:
        pool = sorted(n for n,p in params.items() if not p.is_meta and p.is_floating_point()
                      and p.is_contiguous() and p.numel())
    if len(set(pool)) != len(pool):
        raise ValueError("repeated screening parameter")
    count, keep, size = (policy[k] for k in ("candidates","keep","block_elements"))
    if any(type(v) is not int or v<1 for v in (count,keep,size)) or keep>min(count,len(pool)):
        raise ValueError("screening budget cannot supply the requested coordinates")
    records = []
    chunk = req.get("vocab_chunk")
    radius = float(policy.get("probe_radius", 1.))
    maximum = float(policy.get("max_probe_radius", radius))
    if not math.isfinite(maximum) or maximum < radius or not math.isfinite(radius) or radius <= 0 or radius / 2 == 0:
        raise ValueError("probe_radius must support distinct finite differences")
    with isolate_torch_rng(live.model):
        baseline = _loss(live,req["fit"],chunk,req.get("objective"))
    for name in rng.sample(pool,min(count,len(pool))):
        p = params[name]
        n = min(size,p.numel())
        start = rng.randrange(p.numel()-n+1)
        axis = dict(parameter=name,start=start,stop=start+n,scale=policy["scale"],seed=rng.getrandbits(64))
        with WeightCoordinates(live.model,[axis],req["tile_elements"],req.get("journal","disk")) as path:
            origin = path.physical_key([0])
            h = radius
            while True:
                levels = (-h, -h/2, h/2, h)
                keys = {v:path.physical_key([v]) for v in levels}
                if len({origin, *keys.values()}) == 5 or h == maximum:
                    break
                h = min(2*h, maximum)
            readings = {origin:baseline}
            for level,key in keys.items():
                if key not in readings:
                    path.apply([level])
                    with isolate_torch_rng(live.model):
                        readings[key] = _loss(live,req["fit"],chunk,req.get("objective"))
            values = {v:readings[k] for v,k in keys.items()}
            coarse = ((values[h] - values[-h])/h)/2
            fine = (values[h/2] - values[-h/2])/h
            # If the resolution was enlarged, one search unit should reach the scale actually observed.
            selected_axis = dict(axis, scale=axis["scale"]*(h/radius)) if h != radius else axis
            records.append(dict(axis=axis,losses={str(k):v for k,v in values.items()},
                                best_reduction=baseline-min(values.values()), coarse_slope=coarse, fine_slope=fine,
                                richardson_slope=(4*fine-coarse)/3 if len(readings)==5 else None,
                                selected_axis=selected_axis, probe_radius=h, distinct_stored_states=len(readings),
                                additional_fit_passes=len(readings)-1))
    winners = sorted(records,key=lambda r:-r["best_reduction"])[:keep]
    return [r["selected_axis"] for r in winners], dict(baseline=baseline,trials=records)


def recursive_edit(live, req, on_event=None):
    from .specimens.recursive import recursive_study
    if "axes" in req and "screen" in req:
        raise ValueError("choose explicit axes or fit-panel screening")
    req = dict(req, fit=CheckedRows(req["fit"]), validation=CheckedRows(req["validation"]))
    axes, screening = (req["axes"],None) if "axes" in req else _screen(live,req)
    chunk = req.get("vocab_chunk")
    if chunk is not None and (type(chunk) is not int or chunk<1):
        raise ValueError("vocab_chunk must be a positive integer")
    zero = (0.,)*len(axes)
    commit = req.get("commit",False)
    margin = float(req.get("min_validation_improvement",0))
    if type(commit) is not bool or not math.isfinite(margin) or margin < 0:
        raise ValueError("invalid commit or validation improvement")
    with WeightCoordinates(live.model,axes,req["tile_elements"],req.get("journal","disk")) as journal:
        def panel_loss(panel):
            with isolate_torch_rng(live.model):
                return _loss(live,panel,chunk,req.get("objective"))
        def observe(point):
            journal.apply(point)
            return panel_loss(req["fit"])
        options = dict(req.get("recursion",{}))
        initial = observe(zero)
        before = panel_loss(req["validation"])
        shift = req.get("shift_guard")
        if shift is not None:
            from .group_shift import group_shift
            limit = float(shift["max_regression"])
            if not math.isfinite(limit):
                raise ValueError("max_regression must be finite")
            groups = {k: CheckedRows(v) for k,v in shift["groups"].items()}
            group_before = {key: panel_loss(panel) for key, panel in groups.items()}
        stamp = getattr(live, "research_revision", None) or (
            lambda: (live.session, live.revision, live.position, live.weight_chain))
        report = recursive_study(observe,req["points"],input_key=journal.physical_key, revision=stamp,
                                 record=on_event, **options)
        candidates = [(initial,zero)]
        if report["status"]=="ready":
            candidates.extend((row["observed"][0],tuple(row["point"])) for row in report["rounds"] if "observed" in row)
        fit, point = min(candidates, key=lambda x:x[0])
        journal.apply(point)
        after = panel_loss(req["validation"])
        edits = journal.receipts()
        eligible = fit < initial and before-after > margin and any(e["changed"] for e in edits)
        shift_result = None
        if shift is not None:
            group_after = {key: panel_loss(panel) for key, panel in groups.items()}
            changes = {k: group_after[k]-v for k,v in group_before.items()}
            shift_result = group_shift(changes, shift["prior"], shift["radius_nats"])
            shift_result.update(before=group_before, after=group_after, changes=changes, max_regression=limit,
                                panels={k:v.receipt for k,v in groups.items()})
            eligible = eligible and shift_result["upper"] <= limit
        journal.kept = commit and eligible
        return dict(method="recursive_edit", committed=journal.kept, eligible=eligible, point=list(point),
                    baseline_fit=initial,candidate_fit=fit,validation_before=before,validation_candidate=after,
                    edits=edits,axes=axes,screening=screening,recursion=report, shift_guard=shift_result,
                    objective=req.get("objective", {"kind": "token_nll"}), journal_storage=journal.journal,
                    panels={k:req[k].receipt for k in ("fit","validation")},
                    journal_bytes=journal.bytes,largest_weight_tile_elements=journal.peak_elements,
                    journal_bytes_read=journal.read_bytes)


def prequential_compare(live, study):
    from .cooperative_lineage import digest
    from .prequential import update
    previous = study.get("previous")
    axes, policies = study["axes"], study["policies"]
    experiment = digest([axes,policies])
    if previous is not None and (previous["session"]!=live.session or previous["position"]+1!=live.position
                                 or previous["next_prefix"]!=digest(live.tokens) or previous["experiment"]!=experiment):
        raise ValueError("prequential scores must follow the same observed token and expert definitions")
    target = study["target"]
    losses = {}
    with WeightCoordinates(live.model,axes,study["tile_elements"],study.get("journal","disk")) as path:
        for name,point in policies.items():
            path.apply(point)
            with isolate_torch_rng(live.model):
                losses[name] = _loss(live,[dict(prefix=live.tokens,target=target)],study["vocab_chunk"])
    score = update(losses,prior=study.get("prior"),state=previous["score"] if previous is not None else None)
    return dict(committed=False,losses=losses,next_token_nll=score["next_token_nll"],
                mixture_nll_upper=score["mixture_nll_upper"],excess_over_best=score["excess_over_best"],
                continuation=dict(session=live.session,revision=live.revision,position=live.position,
                                  next_prefix=digest([*live.tokens,target]),experiment=experiment,score=score["state"]))


def paired_shift(live, study):
    """Measure both fixed interventions per group once, then vary the allowed population shift."""
    from .cooperative_lineage import digest
    from .group_shift import group_shift
    if "expected_weight_chain" in study and study["expected_weight_chain"] != live.weight_chain:
        raise ValueError("paired interventions were frozen against a different weight chain")
    panels = {k: CheckedRows(v) for k,v in study["groups"].items()}
    radii = list(study["radii_nats"])
    if not radii:
        raise ValueError("specify the KL radii to evaluate")
    axes = study["axes"]
    reference = study.get("reference_point", [0.] * len(axes))
    candidate = study["candidate_point"]
    objective = study.get("objective", {"kind": "token_nll"})
    block_key = study.get("block_key")
    def read():
        result, blocks = {}, {}
        for name, panel in panels.items():
            def collect(item, value, weight):
                block = item[block_key]
                if not isinstance(block,str) or not block:
                    raise ValueError("each paired row needs a nonempty string block identity")
                by_group = blocks.setdefault(block,{})
                loss_sum, mass = by_group.get(name, (0.,0.))
                by_group[name] = (loss_sum + weight*value, mass + weight)
            with isolate_torch_rng(live.model):
                if block_key is None:
                    result[name] = _loss(live, panel, study.get("vocab_chunk"), objective)
                else:
                    result[name] = _loss(live, panel, study.get("vocab_chunk"), objective, collect)
        return result, {k:{g:v/m for g,(v,m) in groups.items()} for k,groups in blocks.items()}
    with WeightCoordinates(live.model,axes,study["tile_elements"],study.get("journal","disk")) as path:
        path.apply(reference)
        before, original_blocks = read()
        reference_edits = path.receipts()
        path.apply(candidate)
        candidate_edits = path.receipts()
        candidate_digest = digest(candidate_edits)
        if "expected_candidate_sha256" in study and study["expected_candidate_sha256"] != candidate_digest:
            raise ValueError("candidate weight blocks differ from their frozen edit receipts")
        after, candidate_blocks = read()
        changes = {k: after[k]-v for k,v in before.items()}
        shifts = [group_shift(changes, study["prior"], r) for r in radii]
        details = {}
        if block_key is not None:
            details["block_changes"] = {k:{g:value-original_blocks[k][g] for g,value in row.items()}
                                        for k,row in candidate_blocks.items()}
        return dict(committed=False, before=before, after=after, changes=changes, shifts=shifts, **details,
                    objective=objective, prior=study["prior"], parent_weight_chain=live.weight_chain,
                    axes=axes, reference_point=reference, candidate_point=candidate, reference_edits=reference_edits,
                    panels={k:v.receipt for k,v in panels.items()},
                    journal_bytes=path.bytes, candidate_edits=candidate_edits, candidate_edits_sha256=candidate_digest)


def apply_direction(live, study):
    """Replay the exact physical intervention previously measured by a paired study."""
    from .cooperative_lineage import digest
    commit = study.get("commit", False)
    if type(commit) is not bool or live.weight_digest_kind != "torch_state_sha256":
        raise ValueError("replay requires a boolean commit and a strongly fingerprinted model")
    if study["expected_base_digest"] != live.base_model_digest or study["expected_weight_chain"] != live.weight_chain:
        raise ValueError("the frozen direction belongs to a different physical parent")
    with WeightCoordinates(live.model, study["axes"], study["tile_elements"], study.get("journal", "disk")) as journal:
        journal.apply(study["candidate_point"])
        edits = journal.receipts()
        observed = digest(edits)
        if study["expected_candidate_sha256"] != observed:
            raise ValueError("replayed weights differ from the measured candidate")
        journal.kept = commit and any(row["changed"] for row in edits)
        return dict(committed=journal.kept, edits=edits, candidate_edits_sha256=observed,
                    journal_bytes=journal.bytes)


def research(live, study):
    """A committing method must own rollback and return exact stored-byte edit receipts."""
    if live.finished:
        raise ValueError("generation is finished")
    if "expected_base_digest" in study and study["expected_base_digest"] != live.base_model_digest:
        raise ValueError("research was frozen against a different base model")
    name = study["method"]
    if name=="readout_rows":
        from .live_readout_rows import change
        return change(live,study)
    stream = getattr(live,"research_observation",None)
    event_path = study.get("events_path")
    def publish(row):
        event = dict(session=live.session,revision=live.revision,position=live.position,method=name,reading=row)
        if event_path is not None:
            with Path(event_path).open("a",encoding="utf8") as f:
                f.write(json.dumps(event,ensure_ascii=False,allow_nan=False)+"\n")
        if stream is not None:
            stream(event)
    on_event = publish if stream is not None or event_path is not None else None
    calls = 0
    def count(*unused):
        nonlocal calls
        calls += 1
    hook = live.model.register_forward_pre_hook(count)
    def buffer_state():
        from .model_identity import _byte_chunks
        state = []
        for name, b in live.model.named_buffers():
            if b.is_inference():
                h = hashlib.sha256()
                for block in _byte_chunks(b, live._fingerprint_chunk_bytes or 65536):
                    h.update(block)
                version = (b.shape, b.dtype, h.digest())
            else:
                version = b._version
            state.append((name, id(b), version))
        return state
    try:
        original_buffers = buffer_state()
        with suspend_graph(live.loaded):
            if name=="stream_training":
                from .stream_training import stream_request
                result = stream_request(live.model,study,on_event=on_event)
            elif name=="recursive_edit":
                result = recursive_edit(live,study,on_event=on_event)
            elif name=="prequential_compare":
                result = prequential_compare(live,study)
            elif name=="reference_loss":
                with isolate_torch_rng(live.model):
                    value = _loss(live,study["panel"],study.get("vocab_chunk"),study.get("objective"))
                result = dict(committed=False, value=value, objective=study.get("objective", {"kind":"token_nll"}))
            elif name=="paired_shift":
                result = paired_shift(live, study)
            elif name=="apply_direction":
                result = apply_direction(live, study)
            elif name=="state_controller":
                from .live_state_controller import control
                result = control(live, study)
            elif name=="transfer_mechanism":
                from .transfer_mechanism import run
                result = run(live, study, on_event)
            else:
                from .resident_methods import resolve
                method, read_only = resolve(name)
                if read_only:
                    result = method(live, study)
                    if not isinstance(result, dict) or result.get("committed") is not False:
                        raise ParameterEditRestoreError("read-only resident method returned an invalid commit receipt")
                else:
                    # An external implementation may have changed resident state before failing.
                    try:
                        result = method(live, study)
                    except BaseException as exc:
                        raise ParameterEditRestoreError("extension failed without proving restoration") from exc
    finally:
        hook.remove()
        live.forward_calls += calls
        if "original_buffers" in locals() and buffer_state()!=original_buffers:
            raise ParameterEditRestoreError("research changed registered model buffers outside the parameter transaction")
    try:
        if type(result["committed"]) is not bool:
            raise ValueError("method returned an invalid commit receipt")
        if result["committed"]:
            edits = [e for e in result["edits"] if e["before_digest"]!=e["after_digest"]]
            if not edits:
                raise ValueError("committing research needs actual changed parameter digests")
            live.weight_chain = next_chain(live.weight_chain,edits)
            live.invalidate_predictions()
            live._cooperative_pending = None
            live._refresh_execution({"edits":edits})
            live.revision += 1
        measured = result["resources"]["forward_calls"] if name=="stream_training" else calls
        if name=="state_controller":
            measured += result.get("sensor_backbone_forwards",0)
        live.forward_calls += max(0, measured-calls)
        result.setdefault("method", name)
        result.update(root_forward_calls=calls, measured_forward_calls=max(calls,measured),
                      prediction_invalidated=result["committed"])
        return {"research":result}
    except BaseException as exc:
        raise ParameterEditRestoreError("could not acknowledge the resulting resident weights") from exc
