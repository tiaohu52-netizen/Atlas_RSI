"""Use fitted children to propose disagreements, then test and correct them on the original surface."""
import json
import math
import random
from pathlib import Path

from ..cooperative_lineage import digest
from .active import error
from .envelope import EnvelopeModel, declaration, distance, interval, midpoint, slope, vector
from .files import save_bytes


def _check_count(value, name):
    if type(value) is not int or value<0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _raise_slope(anchors, point, value, initial):
    constant = initial
    witness = None
    for x,y in anchors.items():
        observed = slope(point,value,x,y)
        if observed>constant:
            constant, witness = observed, x
    if not math.isfinite(constant):
        raise ArithmeticError("the witnessed slope exceeds finite binary64")
    return constant, witness


def _seek(objective, points, constant, depth, budget, context, parent=None):
    """Plan on a child of the previous model. Only explicit oracle calls consume the virtual-query budget."""
    calls = context["calls"]
    start = calls[0]
    observations = {}
    nodes = context["nodes"]
    node = dict(id=len(nodes), parent=parent, level=1 if parent is None else nodes[parent]["level"]+1,
                objective=context["objective"] if parent is None else "upper prediction of parent objective",
                relayed_predictions=[])
    nodes.append(node)
    first = points[0]
    chosen = first
    empirical_constant = constant
    relay = None
    while calls[0]-start < budget:
        calls[0] += 1
        value = vector([objective(chosen)])
        if relay is not None:
            relay.update(parent_value=value[0], prediction_error=abs(value[0]-relay["upper_prediction"]))
            node["relayed_predictions"].append(relay)
            relay = None
        empirical_constant,_ = _raise_slope(observations,chosen,value,empirical_constant)
        observations[chosen] = value
        remaining = [p for p in points if p not in observations]
        left = budget-(calls[0]-start)
        if not remaining or not left:
            break
        def upper(p):
            context["cone_visits"] += len(observations)
            return interval(observations,empirical_constant,p)[1][0]
        if depth>1 and left>=2:
            # Reserve a call for the immediate parent to test the grandchild's proposed point.
            next_id=len(nodes)
            chosen = _seek(upper,remaining,empirical_constant,depth-1,left//2,context,node["id"])
            relay=dict(child=next_id, point=list(chosen), upper_prediction=upper(chosen))
        else:
            chosen = max(remaining,key=upper)
    best = max(observations,key=lambda p:observations[p][0])
    child = declaration(observations,empirical_constant,context["axes"],context["domain"],{},role="upper")
    node.update(candidate=list(best), specimen=child)
    return best


def recursive_study(observe, points, *, trials, depth=2, virtual_trials=3, seed=0, tolerance=0.0,
                    lipschitz=None, audit_points=(), directory=None, axes=None, input_key=None,
                    revision=None, record=None, readout=None, check_repeat=True, source=None, prior=None):
    """Observe points in physical coordinates with one resident callable.

    Repeat observations use exact equality unless the caller supplies a tolerance in readout units.
    The final audit is charged to trials and never enters fitting or point selection. virtual_trials
    caps queries to derived objectives per physical proposal (analytic scans of stored cones are
    counted separately). Lipschitz constants refer to the sup norm at both ends.
    """
    for value, name in ((trials,"trials"),(depth,"depth"),(virtual_trials,"virtual_trials")):
        _check_count(value,name)
    tolerance=float(tolerance)
    declared = None if lipschitz is None else float(lipschitz)
    if not math.isfinite(tolerance) or tolerance<0 or (declared is not None and
                                                       (not math.isfinite(declared) or declared<0)):
        raise ValueError("supply finite nonnegative tolerance and slope")
    points = list(dict.fromkeys(vector(p) for p in points))
    audit = [vector(p) for p in audit_points]
    if not points:
        raise ValueError("supply at least one intervention")
    dim = len(points[0])
    axes = tuple(str(i) for i in range(dim)) if axes is None else tuple(axes)
    if len(axes)!=dim or len(set(axes))!=dim or any(not isinstance(a,str) or not a for a in axes):
        raise ValueError("coordinate axes must be distinct names")
    if any(len(p)!=dim for p in points+audit):
        raise ValueError("intervention coordinate dimensions differ")
    key = input_key or (lambda p:p)
    distinct = {}
    for p in points:
        distinct.setdefault(key(p),p)
    points=list(distinct.values())
    audit_keys={key(p) for p in audit}
    if len(audit_keys)!=len(audit) or audit_keys.intersection(distinct):
        raise ValueError("holdout interventions must be physically distinct and disjoint from fitting")
    if audit and trials <= len(audit):
        raise ValueError("the budget must cover the audit and at least one physical anchor")
    domain = [(min(col),max(col)) for col in zip(*points,*audit)]
    if isinstance(prior,(str,Path)):
        prior = json.loads(Path(prior).read_bytes())
    if isinstance(prior,dict):
        prior = EnvelopeModel(prior)
    prior_status = "absent"
    prior_digest = None
    if prior is not None:
        if not isinstance(prior,EnvelopeModel):
            raise TypeError("prior must be an envelope specimen, its declaration, or its artifact path")
        prior_digest = digest(declaration(prior.samples,prior.constant,prior.axes,prior.domain,
                                          prior.readout,role=prior.role))
        if set(prior.axes)!=set(axes):
            prior_status,prior = "prior coordinates differ",None
        elif any(lo < left or hi > right for (lo,hi),(left,right) in
                 zip(domain,(prior.domain[prior.axes.index(axis)] for axis in axes))):
            prior_status,prior = "prior does not cover this coordinate box",None
        else:
            prior_status = "prediction only"
    rng = random.Random(seed)
    rng.shuffle(points)
    anchors = {}
    constant = declared or 0.
    def stamp():
        return json.loads(json.dumps(revision(),allow_nan=False)) if revision else None
    original = stamp()
    report = dict(parent_calls=0, virtual_calls=0, analytic_cone_visits=0, geometric_distance_evaluations=0,
                  rounds=[], audit=[],
                  audit_points=[list(p) for p in audit], input_count=len(points), revision=original,
                  source=source, parent_budget=trials, virtual_budget_per_proposal=virtual_trials,
                  requested_depth=depth,prior_status=prior_status,prior_sha256=prior_digest,prior_calls=0,
                  root_repeat_error=None, declared_lipschitz=declared,
                  slope_violations=[], tolerance=tolerance, status="ready")
    def emit(row):
        if record is not None:
            record(json.loads(json.dumps(row, allow_nan=False)))
    def prior_value(p):
        report["prior_calls"]+=1
        return prior.forward(dict(zip(axes,p,strict=True)))
    def measure(p, row):
        if revision and stamp()!=original:
            report["status"]="revision_changed"
            return None
        # The caller can persist these predictions before any physical access.
        emit(dict(event="forecast", **row))
        if revision and stamp()!=original:
            report["status"]="revision_changed"
            return None
        report["parent_calls"]+=1
        try:
            y = vector(observe(p))
            if anchors and len(y)!=len(next(iter(anchors.values()))):
                raise ValueError("parent observation changed output dimension")
        except (OSError, RuntimeError, TypeError, ValueError, KeyError, IndexError, ArithmeticError) as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
            report["status"]="observation_failed"
            emit(dict(event="observation_failed",**row))
            return None
        if revision and stamp()!=original:
            report["status"]="revision_changed"
            row["error"]="parent revision changed during measurement"
            return None
        row["observed"]=list(y)
        emit(dict(event="observed", point=list(p), value=list(y), phase=row["phase"]))
        return y
    fit_budget=trials-len(audit)
    while report["parent_calls"] < fit_budget and report["status"]=="ready":
        remaining = [p for p in points if p not in anchors]
        context=dict(calls=[0], cone_visits=0, nodes=[], axes=axes, domain=domain)
        if not anchors:
            p, phase = points[0], "anchor"
        elif check_repeat and report["root_repeat_error"] is None:
            p, phase = next(iter(anchors)), "repeat"
        elif not remaining:
            break
        elif (constant or prior is not None) and depth and virtual_trials:
            def width(point):
                context["cone_visits"] += len(anchors)
                lo,hi=interval(anchors,constant,point)
                spread=distance(lo,hi)
                return max(spread, error(midpoint(lo,hi),prior_value(point))) if prior is not None else spread
            context["objective"] = ("maximum of envelope width and prior discrepancy" if prior is not None
                                    else "width of root envelopes")
            bound = max(2*constant,constant+prior.constant) if prior is not None else 2*constant
            p = _seek(width, remaining, bound, depth, virtual_trials, context)
            phase = "child_proposal"
        else:
            # A constant fitted on sparse data need not predict a constant physical function.
            p = max(remaining,key=lambda x:min(distance(x,a) for a in anchors))
            report["geometric_distance_evaluations"]+=len(remaining)*len(anchors)
            phase = "coverage"
        row = dict(point=list(p),phase=phase,virtual_nodes=context["nodes"])
        report["rounds"].append(row)
        report["virtual_calls"]+=context["calls"][0]
        report["analytic_cone_visits"]+=context["cone_visits"]
        if anchors:
            lo,hi = interval(anchors,constant,p)
            row.update(lower=list(lo), upper=list(hi), prediction=list(midpoint(lo,hi)), lipschitz=constant)
        if prior is not None:
            row["prior_prediction"]=list(prior_value(p))
        y = measure(p,row)
        if y is None:
            break
        if prior is not None:
            if len(y)!=len(row["prior_prediction"]) or (readout and prior.readout and prior.readout!=readout):
                prior=None
                report["prior_status"]="prior readout differs"
            else:
                row["prior_error"]=error(y,row["prior_prediction"])
        if anchors:
            row["prediction_error"] = error(y,row["prediction"])
            row["interval_excess"] = max(0.,*(a-v for a,v in zip(lo,y)),*(v-b for v,b in zip(y,hi)))
        if phase=="repeat":
            report["root_repeat_error"] = error(y,anchors[p])
            if report["root_repeat_error"]>tolerance:
                report["status"]="non_reproducible_root"
            continue
        new, witness = _raise_slope(anchors,p,y,constant)
        if witness is not None:
            row["slope_update"] = dict(previous=constant, updated=new, witness=list(witness))
            if declared is not None and new>declared:
                report["slope_violations"].append(dict(witness=list(witness),point=list(p),required=new))
        constant = new
        anchors[p]=y
    report["fit_parent_calls"]=report["parent_calls"]
    report["audit_parent_calls"]=0
    if not anchors and report["status"]=="ready":
        report["status"]="no_parent_observations"
    if not anchors or report["status"] in ("revision_changed","non_reproducible_root"):
        return report
    doc=declaration(anchors,constant,axes,domain,readout or {})
    doc["reference"] = dict(origin="root observations",source=source,revision=original,declared_lipschitz=declared)
    report.update(specimen=doc,fit_points=len(anchors),fitted_lipschitz=constant)
    if directory is not None:
        def save(specimen):
            encoded=(json.dumps(specimen,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n").encode()
            return save_bytes(directory,encoded,".json")
        report["specimen_path"]=save(doc)
        for row in report["rounds"]:
            for node in row["virtual_nodes"]:
                child=node["specimen"]
                child["reference"]=dict(origin="derived virtual objective",root_source=source,
                                        root_revision=original,objective=node["objective"])
                node["specimen_path"]=save(child)
    if report["status"]=="ready":
        for p in audit:
            lo,hi=interval(anchors,constant,p)
            row=dict(phase="audit",point=list(p),lower=list(lo),upper=list(hi),prediction=list(midpoint(lo,hi)))
            if prior is not None:
                row["prior_prediction"]=list(prior_value(p))
            report["audit"].append(row)
            y=measure(p,row)
            if y is None:
                break
            row["prediction_error"]=error(y,row["prediction"])
            if prior is not None:
                row["prior_error"]=error(y,row["prior_prediction"])
            row["interval_excess"]=max(0.,*(a-v for a,v in zip(lo,y)),*(v-b for v,b in zip(y,hi)))
    report["audit_parent_calls"]=report["parent_calls"]-report["fit_parent_calls"]
    report["envelope_scope"] = ("conditional on supplied global Lipschitz bound" if report["status"]=="ready" and declared is not None and
        report["root_repeat_error"] in (None, 0.) and
        not report["slope_violations"] and all("interval_excess" in r for r in report["audit"]) and not any(r["interval_excess"] > 0 for r in report["audit"])
        else "empirical slope, unobserved inputs require validation")
    return report
