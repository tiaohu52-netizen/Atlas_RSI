"""Reachability certificate for a finite decoder whose cached state is reused across weight choices."""
from collections import deque
from fractions import Fraction


def _score(row):
    if not isinstance(row, list) or not row or any(type(v) not in (str,int) for v in row):
        raise ValueError("provide a nonempty rational readout vector as integers or exact strings")
    return tuple(Fraction(v) for v in row)


def certify(req):
    """Exhaust all reachable mixed states paired with the full-prefix pure states for the same word."""
    variants = req["variants"]
    tokens = req["tokens"]
    comparison = req.get("comparison", "scores")
    if comparison not in ("scores","softmax_distribution"):
        raise ValueError("select exact scores or softmax distribution equality")
    if not isinstance(variants,dict) or not variants or not isinstance(tokens,list) or not tokens:
        raise ValueError("supply finite weight variants and a token alphabet")
    if any(not isinstance(v,str) or not v for v in tokens) or len(tokens)!=len(set(tokens)):
        raise ValueError("supply distinct token names")
    names = list(variants)
    states = set(variants[names[0]]["transition"])
    starts=tuple(variants[name].get("initial_state", req.get("initial_state")) for name in names)
    if any(not isinstance(s,str) for s in states) or any(s not in states for s in starts):
        raise ValueError("each initial state must name a member of the shared cache representation")
    transitions=[]
    scores=[]
    width=None
    for name in names:
        model=variants[name]
        step=model["transition"]
        if set(step)!=states or set(model["readout"])!=states:
            raise ValueError("all variants must interpret the same cache representation")
        for branch in step.values():
            if set(branch)!=set(tokens) or not set(branch.values())<=states:
                raise ValueError("each state must have a defined transition for every token")
        readout={s:_score(row) for s,row in model["readout"].items()}
        for row in readout.values():
            if width is None:width=len(row)
            if len(row)!=width:raise ValueError("readout dimensions differ")
        transitions.append(step)
        scores.append(readout)
    maximum=req.get("max_product_states")
    if maximum is not None and (type(maximum) is not int or maximum<1):
        raise ValueError("max_product_states must be a positive integer")
    # On the first token the selected version can initialize its own empty cache.
    initial=(starts[0] if len(set(starts))==1 else None,)+starts
    queue=deque([initial])
    parent={initial:None}
    first_gap=None
    checks=0
    def witness(state, label):
        trace=[label]
        while parent[state] is not None:
            state, action=parent[state]
            trace.append(action)
        return list(reversed(trace))
    def receipt(status, **extra):
        return dict(status=status, product_states=len(parent), checked_transitions=checks,
                    equality=comparison,
                    alphabet_size=len(tokens), weights=names, first_different_cache=first_gap, **extra)
    truncated=False
    while queue:
        current=queue.popleft()
        for token in tokens:
            pure=tuple(step[state][token] for step,state in zip(transitions,current[1:]))
            for i,mode in enumerate(names):
                prior=starts[i] if current[0] is None else current[0]
                mixed=transitions[i][prior][token]
                checks+=1
                label=dict(token=token,weight=mode)
                if mixed!=pure[i] and first_gap is None:
                    first_gap=dict(trace=witness(current,label),reused=mixed,recomputed=pure[i])
                left, right = scores[i][mixed], scores[i][pure[i]]
                equal = (left==right if comparison=="scores" else
                         all(a-b==left[0]-right[0] for a,b in zip(left,right)))
                if not equal:
                    return receipt("counterexample", trace=witness(current,label),
                                   reused_score=[str(v) for v in scores[i][mixed]],
                                   recomputed_score=[str(v) for v in scores[i][pure[i]]],
                                   shortest_guaranteed=not truncated)
                nxt=(mixed,)+pure
                if nxt not in parent:
                    if maximum is not None and len(parent)>=maximum:
                        truncated=True
                    else:
                        parent[nxt]=(current,label)
                        queue.append(nxt)
    return receipt("undetermined" if truncated else "equivalent",
                   exhausted=not truncated, state_budget=maximum)
