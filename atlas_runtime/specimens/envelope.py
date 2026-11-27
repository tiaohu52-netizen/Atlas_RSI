"""McShane and Whitney extremal extensions in the coordinate sup norm."""
import math
from numbers import Real
from collections.abc import Mapping

from .active import Surface


FORMAT = "atlas-lipschitz-specimen-v1"


def vector(value):
    if isinstance(value, Real) or getattr(value, "ndim", None) == 0:
        value = (value,)
    items = tuple(map(float, value))
    if not items or not all(map(math.isfinite, items)):
        raise ValueError("a nonempty finite numerical vector is required")
    return items


def distance(x, y):
    return max(abs(a-b) for a,b in zip(x, y, strict=True))


def slope(x, y, other_x, other_y):
    """Conservative binary64 upper estimate of the witnessed slope."""
    delta = distance(y, other_y)
    if not delta:
        return 0.
    # Exact distances avoid a zero lower denominator at the subnormal boundary.
    from fractions import Fraction
    def largest(v, w, rounded):
        # Rounding preserves order. Only differences tied for the rounded maximum can win.
        return max(abs(Fraction(a)-Fraction(b)) for a,b in zip(v,w,strict=True) if abs(a-b)==rounded)
    dx = largest(x,other_x,distance(x,other_x))
    dy = largest(y,other_y,delta)
    exact = dy / dx
    rounded = float(exact)
    return math.nextafter(rounded, math.inf) if rounded < exact else rounded


def interval(samples, constant, point):
    """Outward rounded coordinate endpoints from a finite table, given a common slope bound."""
    if point in samples:
        return samples[point], samples[point]
    lower, upper = None, None
    for x, y in samples.items():
        if lower is None:
            lower, upper = [-math.inf]*len(y), [math.inf]*len(y)
        radius = 0. if not constant else math.nextafter(
            constant * math.nextafter(distance(x,point), math.inf), math.inf)
        for j, center in enumerate(y):
            if radius:
                lo = math.nextafter(center-radius, -math.inf)
                hi = math.nextafter(center+radius, math.inf)
            else:
                lo = hi = center
            lower[j] = max(lower[j], lo)
            upper[j] = min(upper[j], hi)
    if lower is None or not all(math.isfinite(a) and math.isfinite(b) and a <= b
                                for a,b in zip(lower,upper)):
        raise ArithmeticError("empty or unrepresentable Lipschitz envelope at the requested point")
    return tuple(lower), tuple(upper)


def midpoint(lo, hi):
    return tuple(a if a==b else .5*a + .5*b for a,b in zip(lo,hi,strict=True))


def declaration(samples, constant, axes, domain, readout, role="midpoint"):
    return dict(format=FORMAT, axes=list(axes), domain=[list(b) for b in domain],
                lipschitz=constant, role=role, readout=readout,
                samples=[dict(point=list(x), value=list(y)) for x,y in samples.items()])


class EnvelopeModel:
    """Executable child. Numeric sequences address physical coordinates, named switches use domain endpoints."""
    def __init__(self, doc):
        self.axes = tuple(doc["axes"])
        if (doc["format"] != FORMAT or not self.axes or len(set(self.axes)) != len(self.axes) or
                any(not isinstance(a,str) or not a for a in self.axes)):
            raise ValueError("invalid numerical specimen coordinates")
        self.domain = tuple(tuple(map(float,b)) for b in doc["domain"])
        if len(self.domain) != len(self.axes) or any(len(b)!=2 or not all(map(math.isfinite,b))
                or b[1]<b[0] for b in self.domain):
            raise ValueError("invalid coordinate intervals")
        self.constant = float(doc["lipschitz"])
        self.role = doc["role"]
        if self.role not in ("midpoint","upper","lower") or not math.isfinite(self.constant) or self.constant<0:
            raise ValueError("invalid envelope parameters")
        self.samples = {}
        width = None
        for row in doc["samples"]:
            x,y = self._coordinates(row["point"]),vector(row["value"])
            if x in self.samples or (width is not None and len(y)!=width):
                raise ValueError("duplicate or inconsistent specimen observation")
            if any(slope(x,y,z,v)>self.constant for z,v in self.samples.items()):
                raise ValueError("declared slope contradicts stored observations")
            width=len(y)
            self.samples[x]=y
        if not self.samples:
            raise ValueError("specimen has no anchors")
        self.readout = doc["readout"]
        self.scalar_parameters = sum(len(x)+len(y) for x,y in self.samples.items())+1

    def _coordinates(self, x):
        x = vector(x)
        if len(x)!=len(self.axes) or any(not lo<=v<=hi for v,(lo,hi) in zip(x,self.domain)):
            raise ValueError("input outside the recorded coordinate box")
        return x

    def forward(self, point):
        if isinstance(point, Mapping):
            if point.keys() != set(self.axes):
                raise ValueError("supply one value per physical coordinate")
            point = tuple(point[a] for a in self.axes)
        elif not len(point) or isinstance(point[0],str):
            if set(point)-set(self.axes) or len(point)!=len(set(point)):
                raise ValueError("unknown or duplicate switch")
            point = tuple(bounds[a in point] for a,bounds in zip(self.axes,self.domain))
        bounds = interval(self.samples,self.constant,self._coordinates(point))
        return midpoint(*bounds) if self.role=="midpoint" else bounds[self.role=="upper"]

    def atlas_experiment_surface(self, options):
        from .readouts import saved_projection
        readout, columns = saved_projection(self.readout,options,len(next(iter(self.samples.values()))))
        if options.get("token_targets") is not None:
            raise ValueError("saved envelope outputs have fixed coordinate meanings")
        calls=0
        def read(point):
            nonlocal calls
            calls+=1
            y=self.forward(point)
            return y if columns is None else tuple(y[i] for i in columns)
        def levels(values):
            return read(tuple((1-values.get(a,0.))*lo+values.get(a,0.)*hi
                              for a,(lo,hi) in zip(self.axes,self.domain)))
        return Surface(self.axes,read,{"source":"fitted Lipschitz specimen"},readout,lambda:calls,
                       self.axes,levels)
