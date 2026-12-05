"""精确 DAG / 双数影子 / 捕获上下文：连续标本的值层。"""

from fractions import Fraction
import torch
from mpmath import mp, mpf, exp as mp_exp, erf as mp_erf, sqrt as mp_sqrt

class Dag:
    """Hash-consed straight-line DAG with exact rational leaves and transcendental nodes."""

    def __init__(self):
        self.nodes = []       # (op, args...) in construction order; args are node ids
        self.consed = {}      # structural key -> node id
        self.rationals = {}   # Fraction -> node id

    def _emit(self, key):
        if key in self.consed:
            return self.consed[key]
        node_id = len(self.nodes)
        self.nodes.append(key)
        self.consed[key] = node_id
        return node_id

    def constant(self, value):
        if not isinstance(value, Fraction):
            value = Fraction(value)
        if value in self.rationals:
            return self.rationals[value]
        node_id = self._emit(("const", value.numerator, value.denominator))
        self.rationals[value] = node_id
        return node_id

    def symbol(self, name):
        return self._emit(("symbol", name))

    def pi(self):
        """The exact transcendental constant: exactness of representation, not rationality."""
        return self._emit(("const_pi",))

    def add(self, a, b):
        if a == b:
            return self.mul(self.constant(2), a)
        return self._emit(("add", a, b))

    def neg(self, a):
        return self._emit(("neg", a))

    def sub(self, a, b):
        return self.add(a, self.neg(b))

    def mul(self, a, b):
        return self._emit(("mul", a, b))

    def div(self, a, b):
        return self._emit(("div", a, b))

    def exp(self, a):
        return self._emit(("exp", a))

    def erf(self, a):
        return self._emit(("erf", a))

    def sqrt(self, a):
        return self._emit(("sqrt", a))

    def evaluate(self, node_id, bindings=None, dps=None, cache=None):
        """Memoized mpf evaluation. bindings: symbol name -> exact rational (Fraction or mpf)."""
        if cache is None:
            cache = {}
        if node_id in cache:
            return cache[node_id]
        node = self.nodes[node_id]
        op = node[0]
        if op == "const":
            value = mpf(node[1]) / mpf(node[2])
        elif op == "const_pi":
            value = mp.pi
        elif op == "symbol":
            raw = (bindings or {}).get(node[1])
            if raw is None:
                raise ValueError(f"unbound symbol {node[1]!r} in exact evaluation")
            value = mpf(raw.numerator) / mpf(raw.denominator) if isinstance(raw, Fraction) else mpf(raw)
        elif op in ("add", "mul", "div"):
            left = self.evaluate(node[1], bindings, dps, cache)
            right = self.evaluate(node[2], bindings, dps, cache)
            value = left + right if op == "add" else left * right if op == "mul" else left / right
        elif op == "neg":
            value = -self.evaluate(node[1], bindings, dps, cache)
        elif op == "exp":
            value = mp_exp(self.evaluate(node[1], bindings, dps, cache))
        elif op == "erf":
            value = mp_erf(self.evaluate(node[1], bindings, dps, cache))
        elif op == "sqrt":
            value = mp_sqrt(self.evaluate(node[1], bindings, dps, cache))
        else:
            raise ValueError(f"unknown dag op {op!r}")
        cache[node_id] = value
        return value

    def symbols_of(self, node_id, cache=None):
        if cache is None:
            cache = {}
        if node_id in cache:
            return cache[node_id]
        node = self.nodes[node_id]
        if node[0] == "symbol":
            found = {node[1]}
        elif node[0] == "const":
            found = set()
        else:
            found = set()
            for arg in node[1:]:
                found |= self.symbols_of(arg, cache)
        cache[node_id] = found
        return found

class Dual:
    """A paired quantity: mpf shadow for branch decisions, DAG node for exact content."""

    __slots__ = ("value", "node", "dag")

    def __init__(self, value, node, dag):
        if isinstance(value, Fraction):
            value = mpf(value.numerator) / mpf(value.denominator)
        self.value = mpf(value)
        self.node = node
        self.dag = dag

    def constant(self, value):
        return Dual(value, self.dag.constant(value), self.dag)

    def symbolic(self, name, numeric_value):
        return Dual(numeric_value, self.dag.symbol(name), self.dag)

    def _promote(self, other):
        if isinstance(other, Dual):
            return other
        return self.constant(other)

    def __add__(self, other):
        other = self._promote(other)
        return Dual(self.value + other.value, self.dag.add(self.node, other.node), self.dag)

    __radd__ = __add__

    def __mul__(self, other):
        other = self._promote(other)
        return Dual(self.value * other.value, self.dag.mul(self.node, other.node), self.dag)

    __rmul__ = __mul__

    def __neg__(self):
        return Dual(-self.value, self.dag.neg(self.node), self.dag)

    def __sub__(self, other):
        return self + (-self._promote(other))

    def __rsub__(self, other):
        return (-self) + self._promote(other)

    def __truediv__(self, other):
        other = self._promote(other)
        return Dual(self.value / other.value, self.dag.div(self.node, other.node), self.dag)

def exact_fraction(float_value):
    return Fraction(*float_value.as_integer_ratio())

class Capture:
    """Dual execution context: one DAG, exact-rational weight constants, branch shadows."""

    def __init__(self, artifact_path=None):
        self.artifact_path = artifact_path
        self.dag = Dag()
        self.zero = Dual(0, self.dag.constant(0), self.dag)
        self.one = Dual(1, self.dag.constant(1), self.dag)
        self.router_trace = None  # when a list, every router logit vector is appended during capture
        self.branch_log = None
        self.branch_conditions = None
        self.module_spec = None
        self.symbol_names = []
        self.outputs = None
        self.weights = self._load(artifact_path) if artifact_path is not None else {}

    def record_branch(self, margin, inclusive=True, kind="branch"):
        if self.branch_log is not None:
            self.branch_log.append({
                "margin": margin.node if isinstance(margin, Dual) else margin,
                "inclusive": bool(inclusive),
                "kind": kind,
            })

    def constant(self, value):
        return self.zero.constant(value)

    def symbolic(self, name, numeric_value):
        return self.zero.symbolic(name, numeric_value)

    def _load(self, artifact_path):
        module = torch.jit.load(str(artifact_path)).eval()
        weights = {}
        for name, tensor in module.state_dict().items():
            convert = lambda v: Dual(v, self.dag.constant(exact_fraction(v)), self.dag)
            if tensor.dim() == 2:
                weights[name] = [[convert(v) for v in row] for row in tensor.double().tolist()]
            else:
                weights[name] = [convert(v) for v in tensor.double().tolist()]
        return weights

    def exp(self, d):
        return Dual(mp_exp(d.value), self.dag.exp(d.node), self.dag)

    def erf(self, d):
        return Dual(mp_erf(d.value), self.dag.erf(d.node), self.dag)

    def sqrt(self, d):
        return Dual(mp_sqrt(d.value), self.dag.sqrt(d.node), self.dag)

def dag_constant_value(dag, node_id):
    """The exact rational value of a DAG node, or None when the node is not constant.

    Dag.evaluate returns mpf: a high-precision *approximation* of the computation.
    This function answers a different and stricter question -- is this quantity exactly a
    rational, and if so which one? The distinction is what makes "exactly zero" a
    decidable property of the computation instead of a float that happens to print 0.0.

    The reduction is algebraic, not numeric: a product with a zero factor is the zero
    constant regardless of the other factor, so mul(zero, symbol) is exactly zero and
    not "a small number". Node kinds that are not rational (const_pi, exp, sqrt, erf)
    and nodes that still depend on a free symbol yield None -- unknown, never a guess.
    Unknown is deliberately not zero.
    """
    memo = {}

    def constant_of(index):
        if index in memo:
            return memo[index]
        node = dag.nodes[index]
        op = node[0]
        value = None
        if op == 'const':
            value = Fraction(node[1], node[2])
        elif op == 'add':
            left = constant_of(node[1])
            right = constant_of(node[2])
            if left is not None and right is not None:
                value = left + right
        elif op == 'neg':
            inner = constant_of(node[1])
            if inner is not None:
                value = -inner
        elif op == 'mul':
            left = constant_of(node[1])
            right = constant_of(node[2])
            if left == 0 or right == 0:
                value = Fraction(0)
            elif left is not None and right is not None:
                value = left * right
        elif op == 'div':
            left = constant_of(node[1])
            right = constant_of(node[2])
            if left == 0:
                value = Fraction(0)
            elif left is not None and right is not None and right != 0:
                value = left / right
        memo[index] = value
        return value

    return constant_of(node_id)
