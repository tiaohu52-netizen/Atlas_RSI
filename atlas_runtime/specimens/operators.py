"""Exact admission and transport of declarative operators on finite fictional surfaces."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import json
import math
from pathlib import Path

from ..cooperative_lineage import digest
from .active import FORMAT

OUTPUT_FORMAT = "atlas-specimen-operator-study-v1"

#: DEFINITION (not a fold): the degree of the zero polynomial is zero.  The
#: zero polynomial has no monomial at all, and the maximum over an empty set
#: of monomial lengths is *defined* to be zero here -- it is the degree of the
#: zero object, not an absent measurement.
DEGREE_OF_ZERO_POLYNOMIAL = 0
_DEFAULT_LIMITS = {
    "max_points": 4096,
    "max_width": 256,
    "max_domain_edges": 4096,
    "max_probes": 1024,
    "max_terms": 4096,
    "max_degree": 32,
    "max_steps": 256,
    "max_coefficient_bits": 65536,
    "max_operations": 1_000_000,
}


class BudgetExceeded(ValueError):
    def __init__(self, limit, actual, allowed):
        self.details = {"limit": limit, "actual": actual, "allowed": allowed}
        super().__init__(f"{limit} exceeded: {actual} > {allowed}")


@dataclass
class Surface:
    axes: tuple
    width: int
    coefficients: dict
    declaration: dict

    @property
    def points(self):
        return 1 << len(self.axes)

    def mask(self, active):
        if not isinstance(active, list) or any(not isinstance(a, str) for a in active):
            raise ValueError("a specimen mask must be a list of axis names")
        if len(set(active)) != len(active) or not set(active) <= set(self.axes):
            raise ValueError("specimen masks need distinct declared axes")
        return sum(1 << self.axes.index(a) for a in active)

    def describe(self, mask, output=None):
        row = {"mask": [a for i, a in enumerate(self.axes) if mask & (1 << i)]}
        if output is not None:
            row["output"] = output
        return row

    def table(self, limits):
        cost = self.points * len(self.coefficients) * self.width
        _spend(limits, cost)
        rows = []
        for mask in range(self.points):
            values = [Fraction(0) for _ in range(self.width)]
            for term, coefficient in self.coefficients.items():
                if term & mask == term:
                    values = [_check_bits(a + b, limits) for a, b in zip(values, coefficient)]
            rows.append(tuple(values))
        return tuple(rows)


def _spend(limits, amount):
    used = limits["operations_used"] + amount
    if used > limits["max_operations"]:
        raise BudgetExceeded("max_operations", used, limits["max_operations"])
    limits["operations_used"] = used


def _check_bits(value, limits):
    bits = max(abs(value.numerator).bit_length(), value.denominator.bit_length())
    if bits > limits["max_coefficient_bits"]:
        raise BudgetExceeded("max_coefficient_bits", bits, limits["max_coefficient_bits"])
    return value


def _fraction(value, limits):
    max_bits = limits["max_coefficient_bits"]
    if isinstance(value, bool):
        raise ValueError("boolean values are not exact numeric coefficients")
    if isinstance(value, int):
        bits = value.bit_length()
        if bits > max_bits:
            raise BudgetExceeded("max_coefficient_bits", bits, max_bits)
        return Fraction(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("specimen coefficients must be finite")
        result = Fraction.from_float(value)
    elif isinstance(value, str):
        if len(value) > 4 * max_bits:
            raise BudgetExceeded("max_coefficient_bits", 4 * len(value), max_bits)
        lowered = value.lower()
        if "e" in lowered:
            exponent = lowered.rsplit("e", 1)[1]
            significant = exponent.lstrip("+-").lstrip("0") or "0"
            if len(significant) > len(str(max_bits)):
                raise BudgetExceeded("max_coefficient_bits", max_bits + 1, max_bits)
            if abs(int(significant)) > max_bits:
                raise BudgetExceeded("max_coefficient_bits", max_bits + 1, max_bits)
        try:
            result = Fraction(value)
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError("invalid rational coefficient") from exc
    else:
        raise ValueError("specimen coefficients must be numbers or rational strings")
    return _check_bits(result, limits)


def _surface(specification, limits):
    if isinstance(specification, (str, Path)):
        specification = json.loads(Path(specification).read_text(encoding="utf-8"))
    if not isinstance(specification, dict) or specification.get("format") != FORMAT:
        raise ValueError("operator studies require an atlas-multilinear-specimen-v1 declaration")
    axes = specification.get("axes")
    if not isinstance(axes, list) or any(not isinstance(a, str) or not a for a in axes):
        raise ValueError("specimen axes must be named strings")
    if len(set(axes)) != len(axes):
        raise ValueError("specimen axes must be distinct")
    if len(axes) >= limits["max_points"].bit_length():
        raise BudgetExceeded("max_points", 1 << len(axes), limits["max_points"])
    terms = specification.get("terms")
    if not isinstance(terms, list) or not terms:
        raise ValueError("a finite specimen needs measured terms")
    if len(terms) > limits["max_terms"]:
        raise BudgetExceeded("max_terms", len(terms), limits["max_terms"])
    surface = Surface(tuple(axes), 0, {}, specification)
    width = None
    for term in terms:
        if not isinstance(term, dict) or set(term) != {"axes", "coefficient"}:
            raise ValueError("invalid multilinear specimen term")
        mask = surface.mask(term["axes"])
        raw = term["coefficient"]
        if not isinstance(raw, list) or not raw:
            raise ValueError("specimen coefficients must be nonempty vectors")
        if len(raw) > limits["max_width"]:
            raise BudgetExceeded("max_width", len(raw), limits["max_width"])
        coefficient = tuple(_fraction(v, limits) for v in raw)
        if width is not None and len(coefficient) != width:
            raise ValueError("specimen readout width changed between terms")
        if mask in surface.coefficients:
            raise ValueError("duplicate multilinear specimen term")
        width = len(coefficient)
        surface.coefficients[mask] = coefficient
    if 0 not in surface.coefficients:
        raise ValueError("a finite specimen needs its measured reference term")
    surface.width = width
    return surface


def _domain(surface, declaration, limits):
    if not isinstance(declaration, list):
        raise ValueError("domain must list measured input masks and readouts")
    probes = []
    for entry in declaration:
        if isinstance(entry, list):
            mask, outputs = surface.mask(entry), list(range(surface.width))
        elif isinstance(entry, dict) and set(entry) == {"mask", "outputs"}:
            mask = surface.mask(entry["mask"])
            outputs = entry["outputs"]
            if (not isinstance(outputs, list) or not outputs or
                    any(type(output) is not int or not 0 <= output < surface.width for output in outputs) or
                    len(set(outputs)) != len(outputs)):
                raise ValueError("domain outputs must be distinct valid readout indices")
        else:
            raise ValueError("domain entries are masks or mask/outputs records")
        if len(probes) + len(outputs) > limits["max_domain_edges"]:
            raise BudgetExceeded("max_domain_edges", len(probes) + len(outputs), limits["max_domain_edges"])
        probes.extend((mask, output) for output in outputs)
    if len(set(probes)) != len(probes):
        raise ValueError("domain measurement edges must be distinct")
    if not probes:
        raise ValueError("domain must declare at least one measurement edge")
    return tuple(sorted(probes))


def _constant(value):
    return {(): value} if value else {}


def _add(left, right, sign, limits):
    _spend(limits, len(right))
    out = dict(left)
    for monomial, coefficient in right.items():
        value = _check_bits(out.get(monomial, Fraction(0)) + sign * coefficient, limits)
        if value:
            out[monomial] = value
        else:
            out.pop(monomial, None)
        if len(out) > limits["max_terms"]:
            raise BudgetExceeded("max_terms", len(out), limits["max_terms"])
    return out


def _multiply(left, right, limits):
    cost = len(left) * len(right)
    _spend(limits, cost)
    out = {}
    for a, ca in left.items():
        for b, cb in right.items():
            monomial = tuple(sorted(a + b))
            value = _check_bits(out.get(monomial, Fraction(0)) + ca * cb, limits)
            if value:
                out[monomial] = value
            else:
                out.pop(monomial, None)
            if len(out) > limits["max_terms"]:
                raise BudgetExceeded("max_terms", len(out), limits["max_terms"])
    return out


def _expression(expr, surface, limits, depth=0):
    _spend(limits, 1)
    if depth > 64:
        raise ValueError("operator expression nesting is too deep")
    if not isinstance(expr, dict) or len(expr) != 1:
        raise ValueError("each operator expression node needs exactly one declarative form")
    kind, value = next(iter(expr.items()))
    if kind == "const":
        return _constant(_fraction(value, limits))
    if kind == "probe":
        if not isinstance(value, dict) or set(value) != {"mask", "output"}:
            raise ValueError("probe requires exactly mask and output")
        mask = surface.mask(value["mask"])
        output = value["output"]
        if type(output) is not int or not 0 <= output < surface.width:
            raise ValueError("probe output is outside the specimen readout")
        return {((mask, output),): Fraction(1)}
    if kind not in ("add", "sub", "mul") or not isinstance(value, list) or not value:
        raise ValueError("operator expressions support const, probe, add, sub and mul")
    args = [_expression(item, surface, limits, depth + 1) for item in value]
    if kind == "add":
        result = {}
        for arg in args:
            result = _add(result, arg, 1, limits)
        return result
    if kind == "mul":
        result = _constant(Fraction(1))
        for arg in args:
            result = _multiply(result, arg, limits)
        return result
    result = args[0]
    for arg in args[1:]:
        result = _add(result, arg, -1, limits)
    return result


def _check_poly(poly, limits):
    if len(poly) > limits["max_terms"]:
        raise BudgetExceeded("max_terms", len(poly), limits["max_terms"])
    # DEFINITION (not a fold): see DEGREE_OF_ZERO_POLYNOMIAL.
    degree = max((len(monomial) for monomial in poly), default=DEGREE_OF_ZERO_POLYNOMIAL)
    if degree > limits["max_degree"]:
        raise BudgetExceeded("max_degree", degree, limits["max_degree"])


def _evaluate(poly, table, mask, limits):
    total = Fraction(0)
    for monomial, coefficient in poly.items():
        value = coefficient
        for probe_mask, output in monomial:
            value = _check_bits(value * table[mask ^ probe_mask][output], limits)
        total = _check_bits(total + value, limits)
    return total


def _restrict(poly, evaluation_mask, domain_values, limits):
    reduced = {}
    used_inputs = {}
    all_used = set()
    for monomial, coefficient in poly.items():
        remaining = []
        used = set()
        for variable in monomial:
            absolute = (evaluation_mask ^ variable[0], variable[1])
            if absolute not in domain_values:
                remaining.append(variable)
                continue
            value = domain_values[absolute]
            used.add(absolute)
            all_used.add(absolute)
            coefficient = _check_bits(coefficient * value, limits)
            if not coefficient:
                break
        if not coefficient:
            continue
        key = tuple(remaining)
        value = reduced.get(key, Fraction(0)) + coefficient
        if value:
            reduced[key] = value
            used_inputs.setdefault(key, set()).update(used)
        else:
            reduced.pop(key, None)
            used_inputs.pop(key, None)
    required = set(all_used)
    for monomial in reduced:
        required.update((evaluation_mask ^ mask, output) for mask, output in monomial)
    return reduced, required, used_inputs


def _analyze(poly, surface, evaluation_mask, domain_values, limits):
    reduced, required, used_inputs = _restrict(poly, evaluation_mask, domain_values, limits)
    for monomial in sorted(reduced):
        if not monomial:
            continue
        relative_mask, output = monomial[0]
        absolute_mask = evaluation_mask ^ relative_mask
        return required, {
            "evaluated_at": surface.describe(evaluation_mask),
            "relative_probe": surface.describe(relative_mask, output),
            "outside_probe": surface.describe(absolute_mask, output),
            "coefficient": str(reduced[monomial]),
            "monomial": [{"probe": surface.describe(mask, index)} for mask, index in monomial],
            "substituted_inputs": [
                {"probe": surface.describe(mask, index), "value": str(domain_values[(mask, index)])}
                for mask, index in sorted(used_inputs[monomial])
            ],
        }
    return required, None


def _rows(surface, table):
    return [{"mask": surface.describe(mask)["mask"], "values": [str(v) for v in row]}
            for mask, row in enumerate(table)]


def _limits(overrides):
    limits = dict(_DEFAULT_LIMITS)
    for name, value in overrides.items():
        if name not in limits or type(value) is not int or value < 0:
            raise ValueError(f"invalid operator study budget {name!r}")
        limits[name] = value
    limits["operations_used"] = 0
    return limits


def study(source, surrogate, domain, operators, steps, **overrides):
    """Decide exact transport on a declared finite domain and execute a safe sequence."""
    limits = _limits(overrides)
    try:
        source_surface, surrogate_surface = _surface(source, limits), _surface(surrogate, limits)
        if source_surface.axes != surrogate_surface.axes or source_surface.width != surrogate_surface.width:
            raise ValueError("source and surrogate need identical axes and readout width")
        domain_probes = _domain(source_surface, domain, limits)
        if not isinstance(operators, dict) or not operators or not isinstance(steps, list) or not steps:
            raise ValueError("operator studies need named operators and a nonempty step sequence")
        sequence = []
        for step in steps:
            if isinstance(step, str):
                name, repeat = step, 1
            elif isinstance(step, dict) and set(step) <= {"operator", "repeat"}:
                name, repeat = step.get("operator"), step.get("repeat", 1)
            else:
                raise ValueError("steps are operator names or operator/repeat records")
            if not isinstance(name, str) or name not in operators:
                raise ValueError(f"unknown operator {name!r}")
            if type(repeat) is not int or repeat < 1:
                raise ValueError("operator repeat must be a positive integer")
            sequence.append((name, repeat))
        if sum(repeat for _, repeat in sequence) > limits["max_steps"]:
            raise BudgetExceeded("max_steps", sum(repeat for _, repeat in sequence), limits["max_steps"])
        for name, expressions in operators.items():
            if not isinstance(name, str) or not name or not isinstance(expressions, list):
                raise ValueError("operators need nonempty names and expression lists")
            if len(expressions) != source_surface.width:
                raise ValueError("each operator must produce the current readout width")
        source_table, surrogate_table = source_surface.table(limits), surrogate_surface.table(limits)
        mismatch = next(((mask, output, source_table[mask][output], surrogate_table[mask][output])
                         for mask, output in domain_probes
                         if source_table[mask][output] != surrogate_table[mask][output]), None)
        base = {
            "schema": OUTPUT_FORMAT,
            "semantics": "exact rational corner functions; probe masks toggle axes relative to the evaluated corner",
            "numeric_semantics": "float coefficients and constants denote their exact binary rational values",
            "source_sha256": digest(source_surface.declaration),
            "surrogate_sha256": digest(surrogate_surface.declaration),
            "operators_sha256": digest(operators),
            "sequence": [{"operator": name, "repeat": repeat} for name, repeat in sequence],
            "limits": {name: value for name, value in limits.items() if name != "operations_used"},
            "axes": list(source_surface.axes),
            "readout_width": source_surface.width,
            "domain": {"masks": [source_surface.describe(mask)["mask"]
                                 for mask in sorted({mask for mask, _ in domain_probes})],
                       "readouts": [source_surface.describe(mask, output) for mask, output in domain_probes],
                       "equivalent": mismatch is None},
            "steps": [],
            "result": None,
        }
        if mismatch is not None:
            mask, output, left, right = mismatch
            base["status"] = "different"
            base["domain"]["witness"] = {
                **source_surface.describe(mask, output), "source": str(left), "surrogate": str(right),
            }
            return base
        compiled = {}
        domain_set = set(domain_probes)
        target_masks = sorted({mask for mask, _ in domain_probes})
        for name, repeat in sequence:
            for iteration in range(1, repeat + 1):
                if name not in compiled:
                    polynomials = [_expression(expr, source_surface, limits) for expr in operators[name]]
                    for poly in polynomials:
                        _check_poly(poly, limits)
                    compiled[name] = polynomials
                polynomials = compiled[name]
                domain_values = {probe: source_table[probe[0]][probe[1]] for probe in domain_probes}
                analysis_cost = len(target_masks) * sum(
                    len(monomial) + 1 for poly in polynomials for monomial in poly
                )
                _spend(limits, analysis_cost)
                required = set()
                witness = None
                for output, poly in enumerate(polynomials):
                    for evaluation_mask in target_masks:
                        inputs, item = _analyze(poly, source_surface, evaluation_mask, domain_values, limits)
                        required.update(inputs)
                        if item is not None and witness is None:
                            item["output"] = output
                            witness = item
                required = sorted(required)
                if len(required) > limits["max_probes"]:
                    raise BudgetExceeded("max_probes", len(required), limits["max_probes"])
                missing = [probe for probe in required if probe not in domain_set]
                record = {
                    "operator": name,
                    "iteration": iteration,
                    "required_inputs": [source_surface.describe(mask, output) for mask, output in required],
                    "missing_edges": [source_surface.describe(mask, output) for mask, output in missing],
                }
                base["steps"].append(record)
                if witness is not None:
                    record["witness"] = witness
                    base["status"] = "not_admissible"
                    return base
                evaluation_cost = 2 * source_surface.points * sum(
                    len(monomial) + 1 for poly in polynomials for monomial in poly
                )
                _spend(limits, evaluation_cost)
                next_source = tuple(tuple(_evaluate(poly, source_table, mask, limits) for poly in polynomials)
                                    for mask in range(source_surface.points))
                next_surrogate = tuple(tuple(_evaluate(poly, surrogate_table, mask, limits) for poly in polynomials)
                                       for mask in range(surrogate_surface.points))
                if any(next_source[mask][output] != next_surrogate[mask][output]
                       for mask, output in domain_probes):
                    raise ArithmeticError("safe operator transport disagrees with its exact certificate")
                source_table, surrogate_table = next_source, next_surrogate
        _spend(limits, 3 * source_surface.points * source_surface.width)
        equal_on_domain = all(source_table[mask][output] == surrogate_table[mask][output]
                              for mask, output in domain_probes)
        base["status"] = "transportable"
        base["result"] = {
            "equal": equal_on_domain,
            "full_table_equal": source_table == surrogate_table,
            "source": {"rows": _rows(source_surface, source_table)},
            "surrogate": {"rows": _rows(surrogate_surface, surrogate_table)},
        }
        return base
    except BudgetExceeded as exc:
        return {"schema": OUTPUT_FORMAT, "status": "budget_exceeded", "budget": exc.details,
                "steps": [], "result": None}
