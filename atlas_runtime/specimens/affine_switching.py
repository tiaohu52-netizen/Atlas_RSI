"""Two exact state representations of selectable affine maps of a fixed input."""
from fractions import Fraction

from ..linear_equivalence import number, wire
from ..linear_equivalence import _reduce


def affine_representations(maps, initial):
    """An action selects an absolute parameter arm. Each named output has coefficients [W..., b]."""
    names = list(maps)
    if initial not in maps or not maps[initial]:
        raise ValueError("select an initial arm with named affine outputs")
    outputs = list(maps[initial])
    width = len(maps[initial][outputs[0]])  # includes the homogeneous coordinate
    if width < 1 or any(m.keys() != maps[initial].keys() or any(len(v)!=width for v in m.values())
                        for m in maps.values()):
        raise ValueError("align affine input widths and output names across arms")
    arms = [{k:list(map(number, m[k])) for k in outputs} for m in maps.values()]
    n, out = len(names), len(outputs)
    active = names.index(initial)
    a = dict(initial={},transitions={},readout={})
    b = dict(initial={},transitions={},readout={})
    # The origin and the ordinary input unit vectors affinely span every real input.
    for index in range(width):
        u = [0] * width
        u[-1] = 1
        u[index] = 1
        seed = "origin" if index == width-1 else f"unit-{index}"
        a["initial"][seed] = [value if j == active else 0 for j in range(n) for value in u]
        predictions = [[wire(sum((co*x for co,x in zip(m[k],u)),Fraction(0))) for k in outputs]
                       for m in arms]
        b["initial"][seed] = [y for row in predictions for y in row] + predictions[active]
    for target,name in enumerate(names):
        # A moves the input to the active bank. B retains all predictions and copies the selected bank.
        a["transitions"][name] = {"entries":[[j*width+i,target*width+i,1] for j in range(n) for i in range(width)]}
        b["transitions"][name] = {"entries":[[i,i,1] for i in range(n*out)] +
                                            [[target*out+i,n*out+i,1] for i in range(out)]}
    for i,k in enumerate(outputs):
        a["readout"][k] = [wire(v) for m in arms for v in m[k]]
        b["readout"][k] = [0]*(n*out) + [int(j==i) for j in range(out)]
    return a,b


def apply_affine(coefficients, inputs):
    x = list(map(number, inputs)) + [Fraction(1)]
    if any(len(row)!=len(x) for row in coefficients.values()):
        raise ValueError("observed input width and extracted coefficients differ")
    return {k:sum((number(w)*v for w,v in zip(row,x)),Fraction(0)) for k,row in coefficients.items()}


def unobserved_affine_form(inputs):
    """Find a nonzero affine form zero on all observed inputs, or show that they affinely span the domain."""
    pivots = {}
    width = len(inputs[0]) + 1
    for example in inputs:
        if len(example)+1 != width:
            raise ValueError("observed affine inputs must have the same dimension")
        row = {i:v for i,x in enumerate([*example,1]) if (v:=number(x))}
        residual = _reduce(row,pivots)
        if residual:
            pivot = min(residual)
            pivots[pivot] = {i:v/residual[pivot] for i,v in residual.items()}
    free = next((i for i in range(width) if i not in pivots),None)
    if free is None:
        return dict(affine_rank=len(pivots),coefficients=None)
    vector = {free:Fraction(1)}
    for i in sorted(pivots,reverse=True):
        vector[i] = -sum((v*vector.get(j,0) for j,v in pivots[i].items() if j!=i),Fraction(0))
    values = [wire(vector.get(i,Fraction(0))) for i in range(width)]
    assert all(apply_affine({"null":values},example)["null"]==0 for example in inputs)
    return dict(affine_rank=len(pivots),coefficients=values)
