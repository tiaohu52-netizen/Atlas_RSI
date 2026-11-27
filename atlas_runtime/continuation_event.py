"""Exact partial-tree bounds on a declared finite-state event under two continuation laws."""
from fractions import Fraction
from heapq import heappop, heappush, nlargest

from .continuation_locality import _integer_weights, _ratio


class Event:
    def __init__(self, spec):
        edges = spec["transitions"]
        if not isinstance(edges,dict) or not edges or any(not isinstance(s,str) or not s for s in edges):
            raise ValueError("supply an event transition table keyed by named states")
        self.names = tuple(edges)
        index = {name:i for i,name in enumerate(edges)}
        if (not isinstance(spec["accepting"],(list,tuple,set)) or spec["initial"] not in index
                or not set(spec["accepting"]) <= index.keys()):
            raise ValueError("unknown initial or accepting state")
        self.initial = index[spec["initial"]]
        self.end = tuple(2 if s in spec["accepting"] else 1 for s in edges)
        self.maps, self.defaults = [], []
        for state in edges:
            steps = edges[state]
            default = steps.get("default")
            if default is not None and default not in index:
                raise ValueError("unknown default transition destination")
            mapping = {}
            for rule in steps.get("rules", []):
                if rule["to"] not in index:
                    raise ValueError("unknown transition destination")
                for token in rule["tokens"]:
                    if type(token) != int or token < 0 or token in mapping:
                        raise ValueError("event transitions must have disjoint nonnegative integer labels per state")
                    mapping[token] = index[rule["to"]]
            self.maps.append(mapping)
            self.defaults.append(None if default is None else index[default])

    def compile(self, size, stops, horizon):
        if type(size) != int or size < 1 or any(i>=size for i in stops):
            raise ValueError("positive alphabet size and in-alphabet stop labels required")
        groups = []
        for mapping, default in zip(self.maps,self.defaults,strict=True):
            if any(i>=size for i in mapping) or (default is None and len(mapping)!=size):
                raise ValueError("event rules must form a complete transition function over the observed alphabet")
            destinations = {(state,i in stops) for i,state in mapping.items()}
            explicit_stops = len(stops.intersection(mapping))
            if explicit_stops < len(stops):
                destinations.add((default,True))
            if len(mapping)-explicit_stops < size-len(stops):
                destinations.add((default,False))
            groups.append(destinations)
        # Only the logical possibility masks are shared across histories. On a DFA they
        # may be periodic in the remaining length even when no state is absorbing.
        self.masks = [self.end]
        seen = {self.end:0}
        self.period_start = self.period = 0
        for length in range(1,horizon+1):
            prev = self.masks[-1]
            row = []
            for choices in groups:
                mask = 0
                for state,stop in choices:
                    mask |= (self.end if stop else prev)[state]
                row.append(mask)
            values = tuple(row)
            if values in seen:
                self.period_start = seen[values]
                self.period = length-self.period_start
                break
            seen[values] = length
            self.masks.append(values)

    def mask(self, state, remaining):
        if remaining >= len(self.masks):
            remaining = self.period_start+(remaining-self.period_start)%self.period
        return self.masks[remaining][state]


def _weights(weights, size, active):
    if weights is None and not active:
        return None, 1
    if weights is None or len(weights)!=size:
        raise ValueError("each reachable law must supply a full row on the same ordered alphabet")
    return _integer_weights(weights)


def _interval(accepted, rejected):
    return dict(lower=_ratio(accepted,-1), upper=_ratio(1-rejected,1),
                accepted_mass=_ratio(accepted), rejected_mass=_ratio(rejected),
                unresolved_mass=_ratio(1-accepted-rejected))


def evaluate(read_pair, req, *, _legacy_priority=False, _gain_floor=Fraction(1,2)):
    horizon,budget=req["horizon"],req["node_budget"]
    if type(horizon) != int or horizon<0 or type(budget) != int or budget<0:
        raise ValueError("horizon and node budget must be nonnegative integers")
    stop_labels=tuple(req.get("stop_ids",()))
    if any(type(i) != int or i<0 for i in stop_labels):
        raise ValueError("stop labels must be nonnegative integers")
    stops=set(stop_labels)
    event=Event(req["event"])
    size=req.get("alphabet_size")
    root=None
    if size is None and horizon and budget:
        root=read_pair(())
        size=len(root[0])
    trace=[]
    accepted=[Fraction(0),Fraction(0)]
    rejected=accepted.copy()
    reasons={}
    def settle(mask,p,q,reason):
        store=accepted if mask==2 else rejected
        store[0]+=p
        store[1]+=q
        if p or q:
            key=reason+("_accepted" if mask==2 else "_rejected")
            masses=reasons.setdefault(key,[Fraction(0),Fraction(0)])
            masses[0]+=p
            masses[1]+=q

    if size is not None:
        event.compile(size,stops,horizon)
    elif horizon and all(d is not None for d in event.defaults):
        # Without an observed vocabulary, one extra unlisted, non-stopping symbol covers
        # every default transition possible in any compatible larger alphabet.
        maximum=max([max(stops,default=-1),*(max(m,default=-1) for m in event.maps)])
        event.compile(maximum+2,stops,horizon)
    if not horizon:
        root_mask=event.end[event.initial]
    elif hasattr(event,"masks"):
        root_mask=event.mask(event.initial,horizon)
    else:
        root_mask=3
    if root_mask!=3:
        settle(root_mask,Fraction(1),Fraction(1),"early" if horizon else "horizon")
    nodes=[None]
    def materialize(node):
        path=[]
        while node:
            parent,token=nodes[node]
            path.append(token)
            node=parent
        path.reverse()
        return tuple(path)
    serial=0
    live=0
    alive=set()
    frontier=[]
    worst=[]
    shares={}
    def share(state,remaining):
        if remaining>=len(event.masks):
            remaining=event.period_start+(remaining-event.period_start)%event.period
        key=(state,remaining)
        if key not in shares:
            mapping=event.maps[state]
            default=event.defaults[state]
            row=event.masks[remaining]
            count=0
            for i in range(size):
                target=mapping.get(i,default)
                count+=(event.end[target] if i in stops else row[target])!=3
            shares[key]=Fraction(count,size)
        return shares[key]
    def offer(gain,node,state,p,q):
        nonlocal serial,live
        serial+=1
        live+=1
        alive.add(serial)
        heappush(frontier,(-gain,serial,node,state,p,q))
        heappush(worst,(gain,-serial))
    if root_mask==3 and size is not None:
        gain=Fraction(2) if _legacy_priority else 2*(share(event.initial,horizon-1)+_gain_floor)
        offer(gain,0,event.initial,Fraction(1),Fraction(1))
    if root is not None and root_mask!=3:
        _weights(root[0],size,True)
        _weights(root[1],size,True)
        trace.append(dict(suffix=[],state=event.names[event.initial],role="alphabet_observation"))
    while live and len(trace)<budget:
        while True:
            _,sid,node,state,p,q=heappop(frontier)
            if sid in alive:
                alive.discard(sid)
                live-=1
                break
        path=materialize(node)
        raw=root if root is not None and not path else read_pair(path)
        a,sa=_weights(raw[0],size,bool(p))
        b,sb=_weights(raw[1],size,bool(q))
        if a is None: a=[0]*size
        if b is None: b=[0]*size
        remaining=horizon-len(path)-1
        slots=budget-len(trace)-1
        coeff_a = p.numerator*q.denominator*sb
        coeff_b = q.numerator*p.denominator*sa
        residues={}
        def unknown():
            for i,(ap,bq) in enumerate(zip(a,b,strict=True)):
                if not ap and not bq:
                    continue
                target=event.maps[state].get(i,event.defaults[state])
                mask=event.end[target] if i in stops else event.mask(target,remaining)
                if mask==3:
                    priority=ap*coeff_a+bq*coeff_b
                    if priority:
                        yield priority,-i,target
                else:
                    cause="stop" if i in stops else "horizon" if not remaining else "early"
                    settled=residues.setdefault((mask,cause),[0,0])
                    settled[0]+=ap
                    settled[1]+=bq
        if slots:
            for _,neg_token,dest in nlargest(slots,unknown()):
                i=-neg_token
                cp,cq=p*Fraction(a[i],sa),q*Fraction(b[i],sb)
                nodes.append((node,i))
                gain=cp+cq if _legacy_priority else (cp+cq)*(share(dest,remaining-1)+_gain_floor)
                offer(gain,len(nodes)-1,dest,cp,cq)
        else:
            for _ in unknown():
                pass
        for (mask,reason),(ap,bq) in residues.items():
            settle(mask,p*Fraction(ap,sa),q*Fraction(bq,sb),reason)
        while live>slots:
            _,neg_serial=heappop(worst)
            sid=-neg_serial
            if sid in alive:
                alive.discard(sid)
                live-=1
        trace.append(dict(suffix=list(path),state=event.names[state],parent_path_mass=_ratio(p),
                          edited_path_mass=_ratio(q),parent=_interval(accepted[0],rejected[0]),
                          edited=_interval(accepted[1],rejected[1])))
    lower=accepted[1]+rejected[0]-1
    upper=1-rejected[1]-accepted[0]
    return dict(event=req["event"],horizon=horizon,node_budget=budget,alphabet_size=size,
                alphabet_status="observed" if trace else "declared" if size is not None else "unobserved",
                queried_prefixes=len(trace),stop_ids=sorted(stops),trace=trace,
                parent=_interval(accepted[0],rejected[0]),edited=_interval(accepted[1],rejected[1]),
                determined_mass_by_reason={k:dict(parent=_ratio(p),edited=_ratio(q)) for k,(p,q) in reasons.items()},
                edited_minus_parent=dict(lower=_ratio(lower,-1),upper=_ratio(upper,1)),
                scope="DFA consumes each emitted symbol including the stop; acceptance at stop or horizon; exact normalized supplied weights")

