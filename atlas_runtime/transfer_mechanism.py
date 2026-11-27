"""Controlled weight subtractions and label/context exchanges for an observed log-loss reversal."""
from collections import Counter
from math import fsum, hypot, isfinite

import torch

from .cooperative_lineage import digest
from .cooperative_measure import isolate_torch_rng
from .live_distribution import measure
from .resident_research import CheckedRows, token_scores
from .specimens.recursive import recursive_study
from .weight_coordinates import WeightCoordinates


def _cases(groups):
    cases, receipts = {}, {}
    for name, panel in groups.items():
        checked = CheckedRows(panel)
        rows = list(checked)
        if not rows:
            raise ValueError("each source needs observations")
        for row in rows:
            if not isinstance(row.get("document"), str) or not row["document"] or (
                    type(row["target"]) is not int or row["target"] < 0):
                raise ValueError("supply document identity and integer target")
            if not isfinite(row.get("weight", 1)) or row.get("weight", 1) <= 0:
                raise ValueError("row weights must be finite and positive")
        cases[name], receipts[name] = rows, checked.receipt
    if not cases:
        raise ValueError("supply at least one source")
    return cases, receipts


def _weights(rows):
    total = fsum(r.get("weight", 1.) for r in rows)
    return [r.get("weight", 1.) / total for r in rows]


def _mix(prior, groups):
    if (not prior or set(prior) != set(groups) or any(not isfinite(x) or x <= 0 for x in prior.values())
            or abs(fsum(prior.values()) - 1.) > 1e-14):
        raise ValueError("supply positive source probabilities summing to one")
    return {k: v / fsum(prior.values()) for k, v in prior.items()}


def _weighted(values, weights):
    return fsum(v*w for v,w in zip(values, weights, strict=True))


def _parent(live, request):
    if not live.base_model_digest or request["parent_sha256"] != live.weight_chain or (
            live.weight_digest_kind != "torch_state_sha256" or live.weight_chain != live.base_model_digest):
        raise ValueError("this study requires the declared physical checkpoint at its original revision")


def _verify_original(live, request):
    axes, point = request["axes"], request["point"]
    with WeightCoordinates(live.model, axes, request["tile_elements"], request.get("journal", "disk")) as journal:
        journal.apply(point)
        if request["candidate_edits_sha256"] != digest(journal.receipts()):
            raise ValueError("frozen candidate block receipts differ")


def _subdivide(axes, point, sizes):
    if len(axes) != len(sizes) or len(axes) != len(point):
        raise ValueError("specify a partition for each frozen weight axis")
    blocks, levels = [], []
    for axis, level, widths in zip(axes, point, sizes, strict=True):
        first = axis["start"]
        if not widths or any(type(x) is not int or x < 1 for x in widths) or sum(widths) != axis["stop"] - first:
            raise ValueError("block widths must exactly partition the frozen physical range")
        for width in widths:
            block = dict(axis, start=first, stop=first+width)
            if axis.get("direction") is not None:
                offset = first - axis["start"]
                block["direction"] = axis["direction"][offset:offset+width]
            blocks.append(block)
            levels.append(level)
            first += width
    return blocks, levels


def _observed_losses(live, rows, chunk):
    return [measure(token_scores(live, r["prefix"]), r["target"], chunk)["selected_nll_nats"] for r in rows]


def _summary(changes, weights, partitions):
    by_stratum = {}
    for name in dict.fromkeys(partitions):
        subset = [(v,w) for v,w,s in zip(changes,weights,partitions,strict=True) if s == name]
        by_stratum[name] = fsum(v*w for v,w in subset) / fsum(w for _,w in subset)
    return dict(overall=_weighted(changes,weights), by_stratum=by_stratum, max_stratum_loss=max(by_stratum.values()))


def _design(live, req, emit):
    groups, receipts = _cases(req["development"])
    prior = _mix(req["source_prior"], groups)
    rows, weights = [], []
    for source, entries in groups.items():
        rows.extend(entries)
        weights.extend(prior[source] * w for w in _weights(entries))
    chunk = req["vocab_chunk"]
    blocks, full = _subdivide(req["axes"], req["point"], req["block_widths"])
    measurements = []
    with WeightCoordinates(live.model,blocks,req["tile_elements"],req.get("journal","disk")) as journal:
        base = _observed_losses(live, rows, chunk)
        journal.apply(full)
        anchor = _observed_losses(live, rows, chunk)
        partitions = ["harmed" if new > old else "preserved_or_improved"
                      for old,new in zip(base,anchor,strict=True)]
        def record(point, losses):
            row = _summary([v-b for v,b in zip(losses,base,strict=True)],weights,partitions)
            row["point"] = list(point)
            measurements.append(row)
            return list(row["by_stratum"].values())
        def observe(point):
            journal.apply(point)
            return record(point, _observed_losses(live, rows, chunk))
        record(full, anchor)
        options = dict(req["recursion"])
        recursion = recursive_study(observe,req["points"],input_key=journal.physical_key,
                                    revision=lambda: live.weight_chain, record=emit, **options)
        if recursion["status"] != "ready":
            raise ValueError(f"recursive interventions did not finish: {recursion['status']}")
        unique = {tuple(r["point"]):r for r in measurements}
        fitted = {tuple(row["point"]) for row in recursion["rounds"] if "observed" in row} | {tuple(full)}
        if tuple(full) in {tuple(row["point"]) for row in recursion["audit"]}:
            raise ValueError("the known full intervention cannot be an unseen audit point")
        zero_key = journal.physical_key([0.]*len(full))
        active = [r for p,r in unique.items() if p in fitted and journal.physical_key(p) != zero_key]
        best = min(active,key=lambda r:(r["max_stratum_loss"],r["overall"]))
        selected = best["point"]
        journal.apply(selected)
        selected_digest = digest(journal.receipts())
    handoff = dict(parent_sha256=req["parent_sha256"], axes=req["axes"],point=req["point"],
                   original_edits_sha256=req["candidate_edits_sha256"],blocks=blocks,selected_point=selected,
                   selected_edits_sha256=selected_digest,
                   probed_ranges=[block for block, level in zip(blocks,selected,strict=True) if level],
                   masks=[r for p,r in unique.items() if p in fitted], selected_measurement=best, development=receipts,
                   partition=dict(kind="parent_direction_nll_change",threshold=0.,positive="harmed",
                                  other="preserved_or_improved",counts=dict(Counter(partitions)),
                                  axes=req["axes"],point=req["point"]))
    signature = digest(handoff)
    if emit is not None:
        emit(dict(event="frozen_handoff", handoff_digest=signature, handoff=handoff))
    return dict(committed=False,handoff=handoff,handoff_digest=signature,recursion=recursion)


def _exchange_rows(live, journal, point, rows, targets, chunk):
    """Two forwards per context regardless of how many external target IDs are exchanged."""
    result = []
    zero = [0.]*len(point)
    for r in rows:
        journal.apply(zero)
        base = token_scores(live,r["prefix"]).detach().contiguous().clone()
        journal.apply(point)
        after = token_scores(live,r["prefix"])
        token = r["target"]
        reading = measure(after, token, chunk, reference=base)
        base_reading = measure(base, token, chunk)
        # Center each row separately before subtraction so a common logit shift cancels.
        target_ids = torch.tensor(targets,dtype=torch.long,device=base.device)
        old = base.index_select(0,target_ids).cpu().double() - base_reading["max_logit"]
        new = after.index_select(0,target_ids).cpu().double() - reading["max_logit"]
        delta = (reading["log_partition_minus_max"] - base_reading["log_partition_minus_max"]) - (new-old)
        losses = dict(zip(targets,delta.tolist(), strict=True))
        contributions = []
        for start in range(0, base.numel(), chunk):
            old_tile = base[start:start+chunk].cpu().double() - base_reading["max_logit"]
            new_tile = after[start:start+chunk].cpu().double() - reading["max_logit"]
            probability = (old_tile - base_reading["log_partition_minus_max"]).exp()
            contributions.append(float((probability*(new_tile-old_tile)).sum()))
        centered_gain = float((new-old)[targets.index(token)]) - fsum(contributions)
        result.append(dict(document=r["document"], target=token, kl=reading["kl_reference_to_current_nats"],
                           loss=losses[token], centered_target_gain=centered_gain, losses=losses))
        del base, after
    return result


def cross_decomposition(observed, groups, labels):
    """Exact decomposition of the gap, holding the sampled contexts and sampled labels fixed in turn."""
    a,b = labels
    weights = {k:_weights(rows) for k,rows in groups.items()}
    cells = {x:{y: _weighted([_weighted([row["losses"][r["target"]] for r in groups[y]],weights[y])
                             for row in observed[x]],weights[x]) for y in labels} for x in labels}
    natural = {x:_weighted([r["loss"] for r in observed[x]],weights[x]) for x in labels}
    kl = {x:_weighted([r["kl"] for r in observed[x]],weights[x]) for x in labels}
    context = ((cells[b][a]-cells[a][a])+(cells[b][b]-cells[a][b])) / 2
    target = ((cells[a][b]-cells[a][a])+(cells[b][b]-cells[b][a])) / 2
    coupling = (natural[b]-cells[b][b])-(natural[a]-cells[a][a])
    gap = natural[b]-natural[a]
    gain = {x:_weighted([r["centered_target_gain"] for r in observed[x]],weights[x]) for x in labels}
    return dict(context_by_target_population=cells,natural=natural,mean_kl=kl,mean_centered_target_gain=gain,
                max_log_loss_identity_error=max(abs(r["loss"]-(r["kl"]-r["centered_target_gain"]))
                                                for rows in observed.values() for r in rows),
                gap=gap,context=context,target=target,pairing=coupling,closure_error=gap-fsum([context,target,coupling]))


def witnesses(observed, tolerance):
    """A pair or rectangle proves a lower bound on the best uniform approximation error."""
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError("supply a finite nonnegative log-loss tolerance")
    rows = [(k,r) for k,records in observed.items() for r in records]
    targets = list(rows[0][1]["losses"])
    results = {}

    def evidence(name, contrast, cells):
        bound = abs(contrast)/len(cells)
        if name not in results or bound > results[name]["uniform_error_lower_bound"]:
            results[name] = dict(uniform_error_lower_bound=bound, excluded=bound>tolerance,
                witness=[dict(panel=rows[i][0],document=rows[i][1]["document"],target=t,
                              delta_nll=rows[i][1]["losses"][t]) for i,t in cells])

    for i,(_,r) in enumerate(rows):
        lo,hi = min(targets,key=r["losses"].get),max(targets,key=r["losses"].get)
        evidence("context_only",r["losses"][hi]-r["losses"][lo],[(i,hi),(i,lo)])
    for t in targets:
        metric = lambda i: rows[i][1]["losses"][t]
        lo,hi = min(range(len(rows)),key=metric),max(range(len(rows)),key=metric)
        evidence("target_only",metric(hi)-metric(lo),[(hi,t),(lo,t)])
    for i,(_,r) in enumerate(rows):
        for j in range(i,len(rows)):
            other = rows[j][1]["losses"]
            difference = lambda t: r["losses"][t]-other[t]
            lo,hi = min(targets,key=difference),max(targets,key=difference)
            evidence("context_plus_target",difference(hi)-difference(lo),[(i,hi),(j,hi),(i,lo),(j,lo)])
    return results


def prediction_transfer(observed, groups, labels):
    """Predict a held-out natural pair using values sampled on the development contexts."""
    first, second = labels
    training, audit = observed[first], observed[second]
    weights, held_weights = _weights(groups[first]), _weights(groups[second])
    position_mean = _weighted([r["loss"] for r in training],weights)
    natural_lookup = {}
    for row,w in zip(training,weights,strict=True):
        total,mass = natural_lookup.get(row["target"],(0.,0.))
        natural_lookup[row["target"]] = total+w*row["loss"],mass+w
    predictions = {"position_mean":[], "observed_token_mean":[], "crossed_token_mean":[]}
    for r in audit:
        t = r["target"]
        total,mass = natural_lookup.get(t,(position_mean,1.))
        predictions["position_mean"].append(position_mean)
        predictions["observed_token_mean"].append(total/mass)
        predictions["crossed_token_mean"].append(_weighted([row["losses"][t] for row in training],weights))
    truth = [r["loss"] for r in audit]
    result = {}
    for method, forecast in predictions.items():
        correct = [(v>0)==(y>0) for v,y in zip(forecast,truth,strict=True)]
        result[method] = dict(correct=sum(correct), total=len(audit), weighted_accuracy=_weighted(correct,held_weights),
                              mean_absolute_error=_weighted([abs(v-y) for v,y in zip(forecast,truth,strict=True)],held_weights))
    return dict(predictions=result, naturally_seen_targets=sum(r["target"] in natural_lookup for r in audit))


def _displacement(journal):
    norm = 0.
    for block in journal.blocks:
        for part, original in journal.tiles(block, 0.):
            diff = part.detach().to(device="cpu",dtype=torch.float64)-original.double()
            norm = hypot(norm, float(torch.linalg.vector_norm(diff)))
    return norm


def match_original_norm(live, req, original, candidate):
    """Calibrate solely on stored coefficients before opening any model readouts."""
    control = req["norm_control"]
    args = req["tile_elements"], req.get("journal","disk")
    tol, maximum, limit = control["relative_tolerance"], control["maximum_scale"], control["iterations"]
    if not isfinite(tol) or tol < 0 or not isfinite(maximum) or maximum<=0 or type(limit) is not int or limit<=0:
        raise ValueError("invalid weight norm calibration limits")
    with WeightCoordinates(live.model,candidate[1],*args) as path:
        path.apply(candidate[2])
        if digest(path.receipts()) != candidate[3]:
            raise ValueError("candidate differs before norm calibration")
        target = _displacement(path)
    with WeightCoordinates(live.model,original[1],*args) as path:
        attempts = []
        def read(scale):
            point = [x*scale for x in original[2]]
            path.apply(point)
            norm = _displacement(path)
            attempts.append((abs(norm-target),scale))
            return norm
        lo,hi=0.,min(1.,maximum)
        read(0.)
        value = read(hi)
        for _ in range(limit):
            if min(attempts)[0] <= tol*target:
                break
            if value < target and hi < maximum:
                lo,hi=hi,min(maximum,hi*2)
                value=read(hi)
                continue
            mid=(lo+hi)*.5
            if mid in (lo,hi):
                break
            if read(mid) < target:
                lo=mid
            else:
                hi=mid
                value=target
        error,scale = min(attempts)
        if error > tol*target:
            raise ValueError("stored weights did not attain requested norm tolerance")
        point=[v*scale for v in original[2]]
        path.apply(point)
        record=dict(target_arm=candidate[0],target_norm=target,matched_norm=_displacement(path),scale=scale,
                    probes=len(attempts),absolute_error=error,relative_tolerance=tol)
        return ("norm_matched_original",original[1],point,digest(path.receipts())),record


def _exchange(live, req):
    h = req["handoff"]
    if req["handoff_digest"] != digest(h) or h["parent_sha256"] != req["parent_sha256"] or (
            (h["axes"],h["point"],h["original_edits_sha256"]) !=
            (req["axes"],req["point"],req["candidate_edits_sha256"])):
        raise ValueError("frozen mechanism handoff differs")
    labels = req["panel_order"]
    if len(labels) != 2 or len(set(labels)) != 2 or set(labels) != set(req["panels"]):
        raise ValueError("give two distinct panels in the specified contrast order")
    panels, receipts = {}, {}
    for label in labels:
        panels[label],receipts[label] = _cases(req["panels"][label])
    a,b = labels
    if receipts[a] != h["development"] or set(panels[a]) != set(panels[b]):
        raise ValueError("development observations or source definitions differ from the fitted handoff")
    documents = [{r["document"] for values in panels[label].values() for r in values} for label in labels]
    if documents[0] & documents[1]:
        raise ValueError("document panels overlap")
    prior = _mix(req["source_prior"],panels[a])
    output = {}
    arms = [
            ("original",req["axes"],req["point"],req["candidate_edits_sha256"]),
            ("selected",h["blocks"],h["selected_point"],h["selected_edits_sha256"])]
    for name, item in req.get("frozen_arms",{}).items():
        if name=="norm_matched_original" or any(name==registered[0] for registered in arms):
            raise ValueError("duplicate frozen intervention name")
        arms.append((name,item["axes"],item["point"],item["edits_sha256"]))
    norm_control = None
    if "norm_control" in req:
        choices = {arm[0]:arm for arm in arms}
        matched,norm_control = match_original_norm(live,req,arms[0],choices[req["norm_control"]["for_arm"]])
        arms.append(matched)
    if "measure_arms" in req:
        names = req["measure_arms"]
        choices = {arm[0]:arm for arm in arms}
        if not names or len(set(names)) != len(names) or set(names)-choices.keys():
            raise ValueError("select distinct declared interventions")
        arms = [choices[name] for name in names]
    for arm, axes, point, signature in arms:
        sources = {}
        with WeightCoordinates(live.model,axes,req["tile_elements"],req.get("journal","disk")) as journal:
            journal.apply(point)
            if digest(journal.receipts()) != signature:
                raise ValueError("physical candidate differs from the request")
            displacement = _displacement(journal)
            for name in prior:
                groups = {key:panels[key][name] for key in labels}
                targets = sorted({r["target"] for rows in groups.values() for r in rows})
                readings = {key:_exchange_rows(live,journal,point,rows,targets,req["vocab_chunk"])
                            for key,rows in groups.items()}
                sources[name] = cross_decomposition(readings,groups,labels)
                sources[name]["hypotheses"] = witnesses(readings,req["hypothesis_tolerance_nats"])
                sources[name]["holdout_prediction"] = prediction_transfer(readings,groups,labels)
                # Compact natural pairs allow document-level reanalysis without retaining vocabulary scores.
                sources[name]["natural_rows"] = {key:[{k:v for k,v in row.items() if k != "losses"} for row in rows]
                                                  for key,rows in readings.items()}
        avg = {field:fsum(w*sources[s][field] for s,w in prior.items())
               for field in ("gap","context","target","pairing","closure_error")}
        for field in ("mean_kl","natural","mean_centered_target_gain"):
            avg[field] = {k:fsum(w*sources[s][field][k] for s,w in prior.items()) for k in labels}
        avg["largest_absolute_component"] = max(("context","target","pairing"), key=lambda k:abs(avg[k]))
        output[arm] = dict(sources=sources, average=avg, axes=axes,point=point,edits_sha256=signature,
                           displacement_norm=displacement)
    return dict(committed=False,arms=output,panels=receipts,panel_order=labels,source_prior=prior,
                norm_control=norm_control,handoff_digest=req["handoff_digest"])


@torch.no_grad()
def run(live, request, on_event=None):
    _parent(live,request)
    with isolate_torch_rng(live.model):
        if request["phase"] == "amplitude":
            from .intervention_amplitude import run as amplitude_study
            return amplitude_study(live,request,on_event)
        _verify_original(live,request)
        if request["phase"] == "design":
            return _design(live,request,on_event)
        if request["phase"] == "exchange":
            return _exchange(live,request)
    raise ValueError("unknown transfer mechanism phase")
