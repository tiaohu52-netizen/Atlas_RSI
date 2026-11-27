"""Find a joint set of declared producers. A physical run may supply several different views."""
from collections import defaultdict
from dataclasses import dataclass,field
from itertools import count
import heapq


@dataclass
class Producer:
    name: str
    product: str
    schema: str
    inputs: dict = field(default_factory=dict)  # port -> named data product
    kind: str = "worker"
    operation: str = ""
    request: dict = field(default_factory=dict)
    options: dict = field(default_factory=dict)
    source: str | None = None
    consumer: dict = field(default_factory=dict)
    pointer: str = ""
    retained_bytes: int | None = None
    view_key: str = ""
    version: str | None = None
    source_calls: int = 0


def order(selected, held):
    ready=set(held)
    pending=dict(selected)
    result=[]
    while pending:
        added=[k for k,p in pending.items() if ready.issuperset(p.inputs.values())]
        if not added:
            return None
        for name in sorted(added):
            result.append(pending.pop(name))
        ready.update(added)
    return result


def cost(selected):
    runs=set()
    views={}
    calculations=0
    for recipe in selected.values():
        if recipe.source is None:
            calculations+=1
        else:
            runs.add(recipe.source)
            views[recipe.source,recipe.view_key]=recipe.retained_bytes
    return {"source_calls":len(runs)+sum(r.source_calls for r in selected.values()),"unpriced_views":sum(x is None for x in views.values()),
            "retained_bytes":sum(x for x in views.values() if x is not None),
            "steps":len(runs)+calculations}


def search(recipes,held,targets,max_states,priorities,limits):
    metrics={"source_calls","retained_bytes","steps"}
    if (not priorities or len(set(priorities))!=len(priorities) or not set(priorities)<=metrics
            or set(limits)-metrics or any(type(v) is not int or v<0 for v in limits.values())
            or type(max_states) is not int or max_states<1):
        raise ValueError("choose distinct cost objectives, nonnegative limits, and a positive search budget")
    producers=defaultdict(list)
    for r in recipes:
        producers[r.product].append(r)
    def key(c):
        k=[]
        for p in priorities:
            if p=="retained_bytes":
                k.append(c["unpriced_views"])
            k.append(c[p])
        return tuple(k)
    # Forward AND-closure screens out cycles without a starting value and marks missing sides of a join.
    reachable=set(held)
    while True:
        fresh={r.product for r in recipes if reachable.issuperset(r.inputs.values())}-reachable
        if not fresh:
            break
        reachable.update(fresh)
    missing=[t for t in targets if t not in reachable]
    requested=set(targets)-set(missing)
    todo=sorted(requested-set(held))
    queue=[(key(cost({})),0,{},todo)]
    serial=count(1)
    popped=0
    admitted=1
    omitted=0
    omitted_floor=None
    rejected_budget=0
    best=None
    while queue and popped<max_states:
        _,_,chosen,pending=heapq.heappop(queue)
        popped+=1
        if not pending:
            if order(chosen,held) is not None:
                best=chosen
                break
            continue
        product,*rest=pending
        for r in sorted(producers[product],key=lambda a:a.name):
            if not reachable.issuperset(r.inputs.values()):
                continue
            deps={v for v in r.inputs.values() if v not in held and v not in chosen and v!=product}
            updated={**chosen,product:r}
            c=cost(updated)
            if (any(c[m]>v for m,v in limits.items()) or
                    ("retained_bytes" in limits and c["unpriced_views"])):
                rejected_budget+=1
                continue
            priority=key(c)
            if admitted>=max_states:
                omitted+=1
                omitted_floor=priority if omitted_floor is None else min(omitted_floor,priority)
                continue
            heapq.heappush(queue,(priority,next(serial),updated,sorted(set(rest)|deps)))
            admitted+=1
    # Monotone nonnegative union costs make the first feasible completed state optimal within these declarations.
    gaps={}
    frontier=list(missing)
    while frontier:
        fact=frontier.pop()
        if fact in gaps:
            continue
        sides={p.name:sorted(set(p.inputs.values())-reachable) for p in producers[fact]}
        gaps[fact]={"producers":sides}
        frontier.extend(x for v in sides.values() for x in v if x not in gaps)
    status=("partial" if missing else "ready") if best is not None else ("search_budget" if queue or omitted else "cost_budget")
    if not requested:
        status="needs_input"
    return best,{"status":status,"missing_targets":missing,"gaps":gaps,"states_visited":popped,
                 "unexpanded_states":len(queue),"states_admitted":admitted,"omitted_successors":omitted,
                 "cost_pruned":rejected_budget,"objectives":list(priorities),
                 "cost_limits":limits,"declared_cost":cost(best) if best is not None else None,
                 "optimal_for_declared_order":best is not None and bool(requested) and
                        (omitted_floor is None or key(cost(best))<=omitted_floor),
                 "cost_scope":"named forward sources plus declared model calls, unique retained views and distinct downstream steps; bytes are submitted numerical payload costs, unpriced views sort after priced alternatives"}
