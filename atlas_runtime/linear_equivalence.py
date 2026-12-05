"""Exact output equivalence of two finite-dimensional rational linear representations."""
from collections import deque
from fractions import Fraction


from atlas_runtime.contract.generated import schema_id


AFFINE_REPRESENTATION = schema_id("affine_representation")
LINEAR_EQUIVALENCE = schema_id("linear_equivalence")


def number(value):
    """A float denotes its stored binary value. A string can specify an exact rational."""
    if type(value) not in (str, int, float):
        raise ValueError("supply integers, finite binary64 values, or exact rational strings")
    return Fraction(value)


def wire(value):
    return value.numerator if value.denominator == 1 else str(value)


def _vector(values, size):
    if not isinstance(values, list) or len(values) != size:
        raise ValueError(f"expected a vector of dimension {size}")
    return {i: val for i, x in enumerate(values) if (val := number(x))}


def _matrix(definition, size):
    if isinstance(definition, list):
        if len(definition) != size:
            raise ValueError("each transition needs one row per state dimension")
        return [_vector(row, size) for row in definition]
    rows = [{} for _ in range(size)]
    seen = set()
    for i, j, value in definition["entries"]:
        if (type(i) is not int or type(j) is not int or not 0 <= i < size
                or not 0 <= j < size or (i,j) in seen):
            raise ValueError("invalid or repeated sparse transition coordinate")
        seen.add((i,j))
        if coefficient := number(value):
            rows[i][j] = coefficient
    return rows


class LinearRepresentation:
    """Row states evolve by right multiplication. Outputs are named linear forms."""
    def __init__(self, spec):
        initial = spec["initial"]
        if not initial or not spec["readout"]:
            raise ValueError("declare an initial state family and observable outputs")
        self.size = len(next(iter(initial.values())))
        if self.size == 0:
            raise ValueError("declare a positive state dimension")
        self.initial = {k: _vector(v, self.size) for k,v in initial.items()}
        self.actions = {k: _matrix(m, self.size) for k,m in spec["transitions"].items()}
        self.readout = {k: _vector(v, self.size) for k,v in spec["readout"].items()}

    def step(self, state, action):
        rows = self.actions[action]
        out = {}
        for i, source in state.items():
            for j, scale in rows[i].items():
                out[j] = out.get(j, 0) + source * scale
        return {j:value for j,value in out.items() if value}

    def output(self, state):
        return {key: sum((c * state[i] for i,c in col.items() if i in state), Fraction(0))
                for key,col in self.readout.items()}

    def at(self, start, word):
        state = self.initial[start]
        for action in word:
            state = self.step(state, action)
        return state


def _reduce(row, pivots):
    residual = row.copy()
    while residual:
        pivot = min(residual)
        if pivot not in pivots:
            break
        factor = residual[pivot]
        for i,v in pivots[pivot].items():
            value = residual.get(i, 0) - factor * v
            if value:
                residual[i] = value
            else:
                residual.pop(i, None)
    return residual


def _joint(a, b, offset):
    return {**a, **{offset+i:value for i,value in b.items()}}


def compare(left, right, *, probes=(), max_basis=None):
    """Compare two definitions or loaded representations and return a replayable witness."""
    a = left if isinstance(left, LinearRepresentation) else LinearRepresentation(left)
    b = right if isinstance(right, LinearRepresentation) else LinearRepresentation(right)
    if a.actions.keys() != b.actions.keys() or a.readout.keys() != b.readout.keys() or a.initial.keys() != b.initial.keys():
        raise ValueError("align named actions, outputs and initial states before comparing")
    if max_basis is not None and (type(max_basis) is not int or max_basis < 0):
        raise ValueError("max_basis must be a nonnegative integer")
    def observe(x, y):
        u,v = a.output(x),b.output(y)
        return dict(left={k:wire(val) for k,val in u.items()},right={k:wire(val) for k,val in v.items()},equal=u==v)
    measured = []
    for p in probes:
        start, word = p["start"], p["word"]
        measured.append(dict(start=start, word=word, **observe(a.at(start,word), b.at(start,word))))
    pivots, basis, queue = {}, [], deque()
    transitions = examined = 0

    def finish(status, witness=None):
        return dict(status=status, basis_words=basis, reachable_rank=len(basis), examined_pairs=examined,
                    applied_action_pairs=transitions, state_dimensions=[a.size,b.size],
                    actions=list(a.actions), output_names=list(a.readout), probes=measured, witness=witness)
    for probe in measured:
        if not probe["equal"]:
            return finish("different", probe)

    def visit(start,word,x,y):
        nonlocal examined
        examined += 1
        values = observe(x,y)
        if not values["equal"]:
            return finish("different",dict(start=start, word=word, **values))
        residual = _reduce(_joint(x,y,a.size),pivots)
        if residual:
            if max_basis is not None and len(pivots) >= max_basis:
                result = finish("undetermined")
                result["reason"] = "the reachable rank exceeds max_basis"
                return result
            pivot = min(residual)
            coeff = residual[pivot]
            pivots[pivot] = {i:v/coeff for i,v in residual.items()}
            basis.append(dict(start=start,word=word))
            queue.append((start,word,x,y))
    for start in a.initial:
        result = visit(start, [], a.initial[start], b.initial[start])
        if result is not None:
            return result
    while queue:
        start,word,x,y = queue.popleft()
        for action in a.actions:
            transitions += 1
            result = visit(start,word+[action],a.step(x,action),b.step(y,action))
            if result is not None:
                return result
    return finish("equivalent")
