"""Adapt an observed intervention surface to the recursive finite-pool study."""
import random

from .recursive import recursive_study


def run(surface, request, options, budget, target):
    settings = options["recursion"]
    axes = tuple(surface.axes)
    if not isinstance(settings, dict) or not axes:
        raise ValueError("recursive exploration needs a settings object and observable intervention axes")
    continuous = set(surface.continuous) if callable(surface.observe_levels) else set()
    audit = settings.get("audit_points", ())
    points = settings.get("points")
    seed = options.get("seed", 0)
    def levels(point):
        values = dict(zip(axes, point, strict=True))
        if any(not 0<=v<=1 or (v not in (0,1) and a not in continuous) for a,v in values.items()):
            raise ValueError("intervention is outside the physical surface")
        return values
    def physical_key(point):
        values = levels(point)
        return surface.input_key(values) if callable(surface.input_key) else tuple(point)
    if points is None:
        count = settings.get("candidate_limit", max(2,4*budget))
        if type(count) is not int or count<1:
            raise ValueError("candidate_limit must be positive")
        n=len(axes)
        rng=random.Random(seed)
        if not continuous and (1<<n)<=count:
            points=[tuple(float(bool(mask & (1<<i))) for i in range(n)) for mask in range(1<<n)]
        else:
            points=[(0.,)*n,(1.,)*n][:count]
            points.extend(tuple(rng.random() if a in continuous else float(rng.getrandbits(1)) for a in axes)
                          for _ in range(count-len(points)))
        held={physical_key(p) for p in audit}
        points=[p for p in points if physical_key(p) not in held]
    def observe(point):
        values=levels(point)
        if continuous:
            return surface.observe_levels(values)
        return surface.observe([a for a,v in values.items() if v==1])
    return recursive_study(observe,points,trials=budget,axes=axes,audit_points=audit,
                           input_key=physical_key,readout=surface.readout,directory=request.get("specimen_dir"),
                           source=dict(target=target, model=request["model"], reference=surface.reference),
                           tolerance=options.get("tolerance",0.0),seed=seed,depth=settings.get("depth",2),
                           virtual_trials=settings.get("virtual_trials",3), lipschitz=settings.get("lipschitz"),
                           check_repeat=settings.get("check_repeat",True),prior=settings.get("prior"))
