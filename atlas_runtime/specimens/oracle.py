"""Exact minimal measurement languages for declarative questions on finite fictional surfaces.

A question is a sequence of declarative operators (the same polynomial AST as `specimens/operators.py`)
plus a target: which corner/output cells of the final surface the researcher cares about. This module
propagates exact symbolic polynomials through the whole sequence — every surface cell stays a polynomial
over the original measurement edges — so the answer is exact rather than a stepwise approximation:

  * the minimal measurement language is the union of supports of the target polynomials. Because corner
    values of a multilinear surface are independent degrees of freedom (the mobius transform is a
    bijection), every variable in a fully reduced support is individually necessary, so the minimal
    language is unique, not just minimal up to substitution;
  * a measurement plan is decisive exactly when it covers that support;
  * when it does not, a counterexample pair exhibits two complete models that agree on the whole plan
    yet differ on the conclusion: perturbing one uncovered support edge by epsilon moves the conclusion
    by coefficient * epsilon, exactly.

A consequence worth stating: because unmeasured edges are free reals within the equivalence class, any
sign or ordering predicate that depends on an unmeasured edge can be flipped by that edge's free value.
Predicate-level decisiveness therefore coincides with value-level decisiveness here — there is no
cheaper language for "is the effect positive" than for "what is the effect".

No model forward is executed anywhere: the surface declaration is the only input.
"""

from __future__ import annotations

from fractions import Fraction

from .operators import BudgetExceeded, _DEFAULT_LIMITS, _check_bits, _fraction, _surface, _limits, _spend

OUTPUT_FORMAT = "atlas-specimen-oracle-study-v1"


def _const(value):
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
    _spend(limits, len(left) * len(right))
    out = {}
    for a, ca in left.items():
        for b, cb in right.items():
            monomial = tuple(sorted(a + b))
            if len(monomial) > limits["max_degree"]:
                raise BudgetExceeded("max_degree", len(monomial), limits["max_degree"])
            value = _check_bits(out.get(monomial, Fraction(0)) + ca * cb, limits)
            if value:
                out[monomial] = value
            else:
                out.pop(monomial, None)
            if len(out) > limits["max_terms"]:
                raise BudgetExceeded("max_terms", len(out), limits["max_terms"])
    return out


def _expression(expr, surface, limits, depth=0):
    """Compile a declarative expression into a polynomial template over surface cells.

    Probe variables in templates are (relative_mask, output) pairs, exactly as in the operator
    laboratory; they are resolved against the current symbolic surface at instantiation.
    """
    _spend(limits, 1)
    if depth > 64:
        raise ValueError("operator expression nesting is too deep")
    if not isinstance(expr, dict) or len(expr) != 1:
        raise ValueError("each operator expression node needs exactly one declarative form")
    kind, value = next(iter(expr.items()))
    if kind == "const":
        return _const(_fraction(value, limits))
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
        result = _const(Fraction(1))
        for arg in args:
            result = _multiply(result, arg, limits)
        return result
    result = args[0]
    for arg in args[1:]:
        result = _add(result, arg, -1, limits)
    return result


def _instantiate(template, evaluation_mask, cells, limits):
    """One cell of the next surface: substitute every probe by the polynomial of the probed cell."""
    result = {}
    for monomial, coefficient in template.items():
        term = _const(coefficient)
        for relative_mask, output in monomial:
            term = _multiply(term, cells[evaluation_mask ^ relative_mask][output], limits)
        result = _add(result, term, 1, limits)
    return result


def _support(poly):
    edges = set()
    for monomial in poly:
        edges.update(monomial)
    return edges


def _sequence(steps, operators, limits):
    if not isinstance(operators, dict) or not operators or not isinstance(steps, list) or not steps:
        raise ValueError("oracle studies need named operators and a nonempty step sequence")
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
    return sequence


def _targets(surface, declaration):
    if declaration is None:
        return [(mask, output) for mask in range(surface.points) for output in range(surface.width)]
    wanted = []
    for entry in declaration:
        if isinstance(entry, list):
            mask, outputs = surface.mask(entry), list(range(surface.width))
        elif isinstance(entry, dict) and set(entry) == {"mask", "outputs"}:
            mask, outputs = surface.mask(entry["mask"]), entry["outputs"]
            if (not isinstance(outputs, list) or not outputs or
                    any(type(o) is not int or not 0 <= o < surface.width for o in outputs)):
                raise ValueError("target outputs must be valid readout indices")
        else:
            raise ValueError("targets are masks or mask/outputs records")
        wanted.extend((mask, output) for output in outputs)
    return sorted(set(wanted))


def _plan(surface, declaration):
    if declaration is None:
        return set()
    edges = set()
    for entry in declaration:
        if isinstance(entry, list):
            mask, outputs = surface.mask(entry), list(range(surface.width))
        elif isinstance(entry, dict) and set(entry) == {"mask", "outputs"}:
            mask, outputs = surface.mask(entry["mask"]), entry["outputs"]
        else:
            raise ValueError("plan entries are masks or mask/outputs records")
        edges.update((mask, output) for output in outputs)
    return edges


def initial_table(surface):
    """The measured corner table of the surface, exact rationals."""
    rows = []
    for mask in range(surface.points):
        values = [Fraction(0)] * surface.width
        for term, coefficient in surface.coefficients.items():
            if term & mask == term:
                values = [a + b for a, b in zip(values, coefficient)]
        rows.append(tuple(values))
    return rows


def evaluate_cells(cells, table):
    """Numeric collapse: substitute a corner table into the final surface polynomials."""
    evaluated = []
    for row in cells:
        values = []
        for poly in row:
            total = Fraction(0)
            for monomial, coefficient in poly.items():
                value = coefficient
                for edge in monomial:
                    value *= table[edge[0]][edge[1]]
                total += value
            values.append(total)
        evaluated.append(values)
    return evaluated


def propagate(surface, compiled, sequence, limits):
    """Exact symbolic propagation: the final surface as polynomials over original edges."""
    cells = [[{((mask, output),): Fraction(1)} for output in range(surface.width)]
             for mask in range(surface.points)]
    trace = []
    for name, repeat in sequence:
        templates = compiled[name]
        for iteration in range(1, repeat + 1):
            _spend(limits, surface.points * sum(len(m) + 1 for poly in templates for m in poly))
            cells = [[_instantiate(templates[output], mask, cells, limits)
                      for output in range(surface.width)]
                     for mask in range(surface.points)]
            counts = [len(cell) for row in cells for cell in row]
            if not counts:
                raise ValueError(
                    "no surface cells to measure: the largest term count is unknown, not zero"
                )
            biggest = max(counts)
            trace.append(dict(operator=name, iteration=iteration, max_terms_per_cell=biggest))
            if biggest > limits["max_terms"]:
                raise BudgetExceeded("max_terms", biggest, limits["max_terms"])
    return cells, trace


def study(source, operators, steps, targets=None, plan=None, witness=True, **overrides):
    """The exact oracle: minimal language, decisiveness of a plan, and a counterexample pair."""
    limits = _limits(overrides)
    try:
        surface = _surface(source, limits)
        sequence = _sequence(steps, operators, limits)
        compiled = {}
        for name, expressions in operators.items():
            if not isinstance(name, str) or not name or not isinstance(expressions, list):
                raise ValueError("operators need nonempty names and expression lists")
            if len(expressions) != surface.width:
                raise ValueError("each operator must produce the current readout width")
            compiled[name] = [_expression(expr, surface, limits) for expr in expressions]
        cells, trace = propagate(surface, compiled, sequence, limits)
        wanted = _targets(surface, targets)
        support = {}
        contexts = {}
        for mask, output in wanted:
            for edge in _support(cells[mask][output]):
                support.setdefault(edge, []).append((mask, output))
            for monomial, coefficient in cells[mask][output].items():
                for edge in monomial:
                    key = (edge, mask, output)
                    rest = list(monomial)
                    rest.remove(edge)
                    contexts.setdefault(key, []).append(
                        {"monomial_size": len(monomial), "coefficient": str(coefficient),
                         "partners": len(monomial) - 1,
                         "partner_edges": [dict(surface.describe(p[0], p[1]) if len(p) == 2
                                                else surface.describe(p[0])) for p in rest]})
        planned = _plan(surface, plan)
        missing = sorted(edge for edge in support if edge not in planned)
        report = {
            "schema": OUTPUT_FORMAT,
            "status": "ready",
            "semantics": "exact symbolic propagation over original edges; support of fully reduced "
                         "polynomials is the unique minimal language because corner values are independent",
            "axes": list(surface.axes),
            "readout_width": surface.width,
            "trace": trace,
            "targets": [{"mask": surface.describe(mask)["mask"], "output": output} for mask, output in wanted],
            "minimal_language": [
                {"edge": surface.describe(mask, output),
                 "needed_by": [{"mask": surface.describe(m)["mask"], "output": o} for m, o in consumers],
                 "explanation": [
                     {"target": {"mask": surface.describe(m)["mask"], "output": o}, "terms": terms}
                     for (e, m, o), terms in sorted(contexts.items()) if e == (mask, output)]}
                for (mask, output), consumers in sorted(support.items())],
            "language_size": len(support),
        }
        if plan is not None:
            report["plan"] = {
                "edges": len(planned),
                "decisive": not missing,
                "missing_edges": [surface.describe(mask, output) for mask, output in missing],
            }
        if witness and support:
            edge = missing[0] if missing else sorted(support)[0]
            table = initial_table(surface)
            epsilon = Fraction(1)
            perturbed = [list(row) for row in table]
            perturbed[edge[0]][edge[1]] += epsilon
            perturbed = [tuple(row) for row in perturbed]
            base_eval = evaluate_cells(cells, table)
            alt_eval = evaluate_cells(cells, perturbed)
            differences = []
            for mask, output in wanted:
                gap = alt_eval[mask][output] - base_eval[mask][output]
                if gap:
                    differences.append({"mask": surface.describe(mask)["mask"], "output": output,
                                        "source": str(base_eval[mask][output]),
                                        "perturbed": str(alt_eval[mask][output]),
                                        "difference": str(gap)})
            report["counterexample"] = {
                "edge": surface.describe(*edge),
                "epsilon": str(epsilon),
                "construction": "one complete model is the measured table; the other agrees on every edge "
                                "except the perturbed one, so any plan without that edge cannot separate them",
                "conclusion_differences": differences,
                "decisive_gap": bool(differences),
                "reading": (
                    "model A is the measured surface; model B is identical everywhere except edge "
                    "%s/output%s, where it differs by %s. Any measurement plan that does not include that "
                    "edge reads the two models as the same model, yet their conclusions differ: %s. "
                    "The gap is exactly coefficient times epsilon, so no cleverness in the analysis can "
                    "rescue the missing measurement."
                    % (surface.describe(*edge)["mask"], surface.describe(*edge)["output"], epsilon,
                       "; ".join("at mask %s output %s: %s vs %s" % (d["mask"], d["output"], d["source"], d["perturbed"])
                                 for d in differences[:3]) or "none")) ,
            }
        return report
    except BudgetExceeded as exc:
        return {"schema": OUTPUT_FORMAT, "status": "budget_exceeded", "budget": exc.details}
    except ValueError as exc:
        return {"schema": OUTPUT_FORMAT, "status": "invalid", "error": str(exc)}
