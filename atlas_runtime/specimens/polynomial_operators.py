"""Exact operator transport on continuous parameterized polynomial specimens."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path

from ..cooperative_lineage import digest
from .polynomial import BudgetExceeded, Ideal, Ring

OUTPUT_FORMAT = "atlas-specimen-polynomial-operator-study-v1"
MODEL_FORMAT = "atlas-parametric-polynomial-specimen-v1"
_DEFAULT_LIMITS = {
    "max_variables": 32,
    "max_width": 64,
    "max_points": 4096,
    "max_constraints": 64,
    "max_terms": 4096,
    "max_degree": 32,
    "max_steps": 256,
    "max_samples": 4096,
    "max_coefficient_bits": 65536,
    "max_operations": 1_000_000,
    "max_groebner_basis": 128,
    "max_groebner_pairs": 10_000,
}


@dataclass
class Model:
    inputs: tuple
    parameters: tuple
    width: int
    terms: tuple
    declaration: dict

    @property
    def variables(self):
        return self.inputs + self.parameters

    def polynomials(self, ring):
        return tuple(self._embed(terms, ring) for terms in self.terms)

    def _embed(self, terms, ring):
        out = {}
        for input_powers, parameter_poly in terms.items():
            for parameter_powers, coefficient in parameter_poly.items():
                monomial = input_powers + parameter_powers
                out[monomial] = out.get(monomial, Fraction(0)) + coefficient
        return ring.clean(out)


def _limits(overrides):
    limits = dict(_DEFAULT_LIMITS)
    for name, value in overrides.items():
        if name not in limits or type(value) is not int or value < 0:
            raise ValueError(f"invalid polynomial operator budget {name!r}")
        limits[name] = value
    return limits


def _names(value, label):
    if not isinstance(value, list) or any(not isinstance(name, str) or not name for name in value):
        raise ValueError(f"{label} must be named strings")
    if len(set(value)) != len(value):
        raise ValueError(f"{label} must be distinct")
    return tuple(value)


def _powers(value, size, label):
    if not isinstance(value, list) or len(value) != size or any(type(power) is not int or power < 0 for power in value):
        raise ValueError(f"{label} needs {size} nonnegative integer powers")
    return tuple(value)


def _load(specification):
    if isinstance(specification, (str, Path)):
        specification = json.loads(Path(specification).read_text(encoding="utf-8"))
    if not isinstance(specification, dict) or specification.get("format") != MODEL_FORMAT:
        raise ValueError("polynomial studies require an atlas-parametric-polynomial-specimen-v1 declaration")
    return specification


def _parameter_poly(declaration, ring, parameter_count):
    if not isinstance(declaration, dict) or set(declaration) != {"terms"} or not isinstance(declaration["terms"], list):
        raise ValueError("a coefficient needs a parameter term list")
    if len(declaration["terms"]) > ring.limits["max_terms"]:
        raise BudgetExceeded("max_terms", len(declaration["terms"]), ring.limits["max_terms"])
    out = {}
    for term in declaration["terms"]:
        if not isinstance(term, dict) or set(term) != {"powers", "value"}:
            raise ValueError("invalid parameter coefficient term")
        powers = _powers(term["powers"], parameter_count, "parameter powers")
        if powers in out:
            raise ValueError("duplicate parameter coefficient term")
        value = ring.number(term["value"])
        if value:
            out[powers] = value
    ring.check_poly({powers + (0,) * len(ring.variables): value for powers, value in out.items()})
    return out


def _canonical_terms(raw_terms, ring, ideal, input_count):
    ring.spend(len(raw_terms))
    canonical = {}
    for input_powers, parameter_poly in raw_terms.items():
        reduced = ideal.normal(ring.monomial(input_powers + (0,) * (len(ring.variables) - input_count)))
        for normal_input, factor in reduced.items():
            target = canonical.setdefault(normal_input[:input_count], {})
            for parameter_powers, coefficient in parameter_poly.items():
                value = ring.check(target.get(parameter_powers, Fraction(0)) + factor * coefficient)
                if value:
                    target[parameter_powers] = value
                else:
                    target.pop(parameter_powers, None)
            if not target:
                canonical.pop(normal_input[:input_count], None)
    for parameter_poly in canonical.values():
        ring.check_poly(parameter_poly)
    return canonical


def _model(specification, ring, ideal):
    specification = _load(specification)
    inputs = _names(specification.get("inputs"), "inputs")
    parameters = _names(specification.get("parameters"), "parameters")
    if set(inputs) & set(parameters):
        raise ValueError("inputs and parameters must be distinct")
    outputs = specification.get("outputs")
    if not isinstance(outputs, list) or not outputs or len(outputs) > ring.limits["max_width"]:
        raise BudgetExceeded("max_width", len(outputs) if isinstance(outputs, list) else 0, ring.limits["max_width"])
    raw_outputs = []
    names = set()
    for output in outputs:
        if not isinstance(output, dict) or set(output) != {"name", "terms"} or not isinstance(output["terms"], list):
            raise ValueError("each polynomial output needs a name and term list")
        if len(output["terms"]) > ring.limits["max_terms"]:
            raise BudgetExceeded("max_terms", len(output["terms"]), ring.limits["max_terms"])
        if not isinstance(output["name"], str) or not output["name"] or output["name"] in names:
            raise ValueError("polynomial output names must be nonempty and distinct")
        names.add(output["name"])
        terms = {}
        for term in output["terms"]:
            if not isinstance(term, dict) or set(term) != {"powers", "coefficient"}:
                raise ValueError("invalid polynomial model term")
            powers = _powers(term["powers"], len(inputs), "input powers")
            if powers in terms:
                raise ValueError("duplicate polynomial input powers")
            terms[powers] = _parameter_poly(term["coefficient"], ring, len(parameters))
        raw_outputs.append(terms)
    canonical = tuple(_canonical_terms(terms, ring, ideal, len(inputs)) for terms in raw_outputs)
    return Model(inputs, parameters, len(outputs), canonical, specification)


def _expression(node, ring, probes=None, selected_coefficient=None, coefficient_mode=False, depth=0):
    ring.spend(1)
    if depth > 64:
        raise ValueError("operator expression nesting is too deep")
    if not isinstance(node, dict) or len(node) != 1:
        raise ValueError("each operator expression needs exactly one declarative form")
    kind, value = next(iter(node.items()))
    if kind == "const":
        return ring.constant(value), []
    if kind == "var":
        return ring.variable(value), []
    if kind == "probe":
        if coefficient_mode or probes is None or type(value) is not int or not 0 <= value < len(probes):
            raise ValueError("probe must select a current model output")
        return dict(probes[value]), []
    if kind == "coefficient":
        if selected_coefficient is None or not isinstance(value, dict) or set(value) != {"output", "powers"}:
            raise ValueError("coefficient must select an output and canonical input powers")
        coefficient = selected_coefficient(value)
        offset = len(ring.variables) - len(next(iter(coefficient), ()))
        return {(0,) * offset + monomial: item for monomial, item in coefficient.items()}, []
    if kind in ("add", "sub", "mul"):
        if not isinstance(value, list) or not value:
            raise ValueError("polynomial expressions support const, var, probe, add, sub, mul and pow")
        args = [_expression(item, ring, probes, selected_coefficient, coefficient_mode, depth + 1) for item in value]
        polynomials = [item[0] for item in args]
        requirements = [requirement for item in args for requirement in item[1]]
        if kind == "add":
            result = {}
            for polynomial in polynomials:
                result = ring.add(result, polynomial)
            return result, requirements
        if kind == "mul":
            result = ring.constant(1)
            for polynomial in polynomials:
                result = ring.multiply(result, polynomial)
            return result, requirements
        result = polynomials[0]
        for polynomial in polynomials[1:]:
            result = ring.add(result, polynomial, -1)
        return result, requirements
    if kind == "pow":
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError("pow needs an expression and a nonnegative integer exponent")
        polynomial, requirements = _expression(value[0], ring, probes, selected_coefficient, coefficient_mode, depth + 1)
        return ring.power(polynomial, value[1]), requirements
    if coefficient_mode or kind not in ("derivative", "translate", "average") or not isinstance(value, dict):
        raise ValueError(f"unknown expression form {kind!r}")
    if kind in ("derivative", "translate"):
        allowed = {"of", "variable", "by"} if kind == "translate" else {"of", "variable"}
        if set(value) != allowed:
            raise ValueError(f"{kind} needs exactly {sorted(allowed)}")
        polynomial, requirements = _expression(value["of"], ring, probes, depth=depth + 1)
        variable = value["variable"]
        ring.variable(variable)
        if kind == "derivative":
            transformed = ring.derivative(polynomial, variable)
            requirement = {"operation": kind, "variable": variable}
        else:
            amount = ring.number(value["by"])
            transformed = ring.translate(polynomial, variable, amount)
            requirement = {"operation": kind, "variable": variable, "by": str(amount)}
        return transformed, requirements + [requirement]
    if set(value) not in ({"of", "samples"}, {"of", "variables", "bounds"}):
        raise ValueError("average needs a finite sample measure or uniform variable bounds")
    polynomial, requirements = _expression(value["of"], ring, probes, depth=depth + 1)
    if "samples" in value:
        samples = _average_samples(value["samples"], ring)
        if not samples:
            raise ValueError("finite average needs at least one sample")
        variables = tuple(sorted(samples[0][0]))
        transformed = ring.finite_average(polynomial, samples)
        requirement = {"operation": kind, "variables": list(variables), "measure": "finite",
                       "samples": value["samples"]}
    else:
        variables = _names(value["variables"], "average variables")
        if not variables or len(set(variables)) != len(variables):
            raise ValueError("uniform average needs distinct variables")
        bounds = _uniform_bounds(value["bounds"], variables, ring)
        transformed = ring.uniform_average(polynomial, bounds)
        requirement = {"operation": kind, "variables": list(variables), "measure": "uniform",
                       "bounds": value["bounds"]}
    return transformed, requirements + [requirement]


def _point_values(value, ring, expected=None):
    if not isinstance(value, dict) or not value:
        raise ValueError("point values must be a nonempty object")
    if expected is not None and set(value) != set(expected):
        raise ValueError("point values do not match the declared variables")
    if any(name not in ring.variables for name in value):
        raise ValueError("point contains an unknown variable")
    return {name: ring.number(coordinate) for name, coordinate in value.items()}


def _average_samples(declaration, ring):
    if not isinstance(declaration, list) or len(declaration) > ring.limits["max_samples"]:
        raise BudgetExceeded("max_samples", len(declaration) if isinstance(declaration, list) else 0,
                             ring.limits["max_samples"])
    samples = []
    variables = None
    for sample in declaration:
        if not isinstance(sample, dict) or set(sample) not in ({"values"}, {"values", "weight"}):
            raise ValueError("average samples need values and an optional weight")
        point = _point_values(sample["values"], ring)
        if variables is None:
            variables = tuple(sorted(point))
        elif set(point) != set(variables):
            raise ValueError("finite average samples must use the same variables")
        samples.append((point, ring.number(sample.get("weight", 1))))
    return samples


def _uniform_bounds(declaration, variables, ring):
    if not isinstance(declaration, list) or len(declaration) != len(variables):
        raise ValueError("uniform bounds must match the averaged variables")
    bounds = []
    seen = set()
    for item in declaration:
        if not isinstance(item, dict) or set(item) != {"variable", "lower", "upper"}:
            raise ValueError("invalid uniform average bound")
        name = item["variable"]
        if name not in variables or name in seen:
            raise ValueError("uniform bounds must cover each selected variable once")
        seen.add(name)
        lower, upper = ring.number(item["lower"]), ring.number(item["upper"])
        if lower >= upper:
            raise ValueError("uniform average bounds must be increasing")
        bounds.append((name, lower, upper))
    return bounds


def _requirement_transform(requirement, ring):
    operation = requirement["operation"]
    if operation == "derivative":
        variable = requirement["variable"]
        return lambda poly: ring.derivative(poly, variable)
    if operation == "translate":
        variable, amount = requirement["variable"], requirement["by"]
        return lambda poly: ring.translate(poly, variable, amount)
    samples = _average_samples(requirement["samples"], ring) if requirement["measure"] == "finite" else None
    variables = requirement["variables"]
    bounds = _uniform_bounds(requirement["bounds"], variables, ring) if samples is None else None
    if samples is not None:
        return lambda poly: ring.finite_average(poly, samples)
    return lambda poly: ring.uniform_average(poly, bounds)


def _requirement_manifest(requirement):
    manifest = dict(requirement)
    if requirement["operation"] == "average":
        if requirement["measure"] == "finite":
            manifest["samples"] = requirement["samples"]
        else:
            manifest["bounds"] = requirement["bounds"]
    return manifest


def _select_coefficient(model, selector):
    if not isinstance(selector, dict) or set(selector) != {"output", "powers"}:
        raise ValueError("coefficient selectors need output and powers")
    output = selector["output"]
    if type(output) is not int or not 0 <= output < model.width:
        raise ValueError("coefficient output is outside the model")
    powers = _powers(selector["powers"], len(model.inputs), "coefficient input powers")
    return model.terms[output].get(powers, {})


def _coefficient_map(model, specification, ring, ideal):
    if not isinstance(specification, dict) or set(specification) != {"kind", "maps"} or not isinstance(specification["maps"], list):
        raise ValueError("coefficient_map needs a map list")
    if len(specification["maps"]) > ring.limits["max_terms"]:
        raise BudgetExceeded("max_terms", len(specification["maps"]), ring.limits["max_terms"])
    raw = [dict(terms) for terms in model.terms]
    seen = set()
    for mapping in specification["maps"]:
        if not isinstance(mapping, dict) or set(mapping) != {"output", "powers", "expression"}:
            raise ValueError("invalid coefficient map entry")
        output, powers = mapping["output"], _powers(mapping["powers"], len(model.inputs), "coefficient input powers")
        if type(output) is not int or not 0 <= output < model.width or (output, powers) in seen:
            raise ValueError("coefficient maps must uniquely select valid output terms")
        seen.add((output, powers))
        polynomial, requirements = _expression(
            mapping["expression"], ring, selected_coefficient=lambda selector: _select_coefficient(model, selector),
            coefficient_mode=True,
        )
        if requirements:
            raise ValueError("coefficient maps cannot contain pointwise transforms")
        if any(any(monomial[:len(model.inputs)]) for monomial in polynomial):
            raise ValueError("coefficient maps may not depend on input coordinates")
        raw[output][powers] = {monomial[len(model.inputs):]: value for monomial, value in polynomial.items()}
    canonical = tuple(_canonical_terms(terms, ring, ideal, len(model.inputs)) for terms in raw)
    return Model(model.inputs, model.parameters, model.width, canonical, model.declaration), len(seen)


def _gradient_step(model, specification, ring, ideal):
    if not isinstance(specification, dict) or set(specification) != {"kind", "learning_rate", "samples"}:
        raise ValueError("gradient_step needs learning_rate and samples")
    rate = ring.number(specification["learning_rate"])
    if not isinstance(specification["samples"], list) or not specification["samples"]:
        raise ValueError("gradient_step needs measured samples")
    if len(specification["samples"]) > ring.limits["max_samples"]:
        raise BudgetExceeded("max_samples", len(specification["samples"]), ring.limits["max_samples"])
    parsed = []
    for sample in specification["samples"]:
        if not isinstance(sample, dict) or set(sample) not in ({"inputs", "targets"}, {"inputs", "targets", "weight"}):
            raise ValueError("training samples need inputs, targets and an optional weight")
        inputs = _point_values(sample["inputs"], ring, model.inputs)
        targets = sample["targets"]
        if not isinstance(targets, list) or len(targets) != model.width:
            raise ValueError("training targets must match the readout width")
        parsed.append((inputs, [ring.number(value) for value in targets], ring.number(sample.get("weight", 1))))
    for inputs, _, _ in parsed:
        point = {**inputs, **dict.fromkeys(model.parameters, Fraction(0))}
        for index, constraint in enumerate(ideal.constraints):
            if ring.evaluate(constraint, point):
                return None, {
                    "kind": "sample_outside_domain", "sample": {name: str(value) for name, value in inputs.items()},
                    "constraint_index": index,
                }
    raw = [dict(terms) for terms in model.terms]
    loss_terms = 0
    changed = 0
    for output, terms in enumerate(raw):
        loss = {}
        gradients = {powers: {} for powers in terms}
        for inputs, targets, weight in parsed:
            prediction = {}
            factors = {}
            for powers, coefficient in terms.items():
                factor = Fraction(1)
                for name, exponent in zip(model.inputs, powers):
                    factor = ring.check(factor * inputs[name] ** exponent)
                factors[powers] = factor
                embedded = {
                    powers + parameter_powers: value
                    for parameter_powers, value in coefficient.items()
                }
                prediction = ring.add(prediction, ring.scale(embedded, factor))
            residual = ring.add(prediction, ring.constant(targets[output]), -1)
            loss = ring.add(loss, ring.scale(ring.multiply(residual, residual), weight))
            for powers, factor in factors.items():
                gradients[powers] = ring.add(
                    gradients[powers], ring.scale(residual, ring.check(2 * weight * factor)),
                )
        loss_terms += len(loss)
        for powers, coefficient in list(terms.items()):
            parameter_gradient = {}
            for monomial, value in gradients[powers].items():
                key = monomial[len(model.inputs):]
                combined = ring.check(parameter_gradient.get(key, Fraction(0)) + value)
                if combined:
                    parameter_gradient[key] = combined
                else:
                    parameter_gradient.pop(key, None)
            updated = ring.add(coefficient, ring.scale(parameter_gradient, rate), -1)
            if updated != coefficient:
                changed += 1
            terms[powers] = updated
    canonical = tuple(_canonical_terms(terms, ring, ideal, len(model.inputs)) for terms in raw)
    return Model(model.inputs, model.parameters, model.width, canonical, model.declaration), (changed, loss_terms)


def _sequence(operators, steps, ring):
    if not isinstance(operators, dict) or not operators or not isinstance(steps, list) or not steps:
        raise ValueError("polynomial studies need named operators and a nonempty sequence")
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
    if sum(repeat for _, repeat in sequence) > ring.limits["max_steps"]:
        raise BudgetExceeded("max_steps", sum(repeat for _, repeat in sequence), ring.limits["max_steps"])
    for name, specification in operators.items():
        if not isinstance(name, str) or not name:
            raise ValueError("operator names must be nonempty strings")
        if isinstance(specification, list):
            continue
        if not isinstance(specification, dict) or specification.get("kind") not in ("coefficient_map", "gradient_step"):
            raise ValueError("unknown polynomial operator kind")
    return sequence


def _domain(declaration, model, ring):
    if declaration is None:
        declaration = model.declaration.get("domain", {"constraints": []})
    if not isinstance(declaration, dict) or set(declaration) - {"constraints", "points"}:
        raise ValueError("domain needs constraints and optional witness points")
    constraints = declaration.get("constraints", [])
    if not isinstance(constraints, list):
        raise ValueError("domain constraints must be a list")
    if len(constraints) > ring.limits["max_constraints"]:
        raise BudgetExceeded("max_constraints", len(constraints), ring.limits["max_constraints"])
    parsed = []
    for constraint in constraints:
        polynomial, requirements = _expression(constraint, ring)
        if requirements:
            raise ValueError("domain constraints cannot contain operator transforms")
        if any(any(monomial[len(model.inputs):]) for monomial in polynomial):
            raise ValueError("domain constraints may not fix parameter coordinates")
        parsed.append(polynomial)
    ideal = Ideal(ring, parsed)
    if ideal.inconsistent:
        raise ValueError("constraint ideal is inconsistent")
    points = declaration.get("points", [])
    if not isinstance(points, list) or len(points) > ring.limits["max_points"]:
        raise BudgetExceeded("max_points", len(points) if isinstance(points, list) else 0, ring.limits["max_points"])
    parsed_points = []
    for point in points:
        parsed_point = _point_values(point, ring, model.variables)
        for constraint in ideal.constraints:
            if ring.evaluate(constraint, parsed_point):
                raise ValueError("domain witness point violates a constraint")
        parsed_points.append(parsed_point)
    return ideal, parsed_points


def _model_report(model, ring):
    return {
        "inputs": list(model.inputs),
        "parameters": list(model.parameters),
        "outputs": [
            {
                "name": model.declaration["outputs"][index]["name"],
                "terms": [
                    {"powers": list(powers), "coefficient": ring.text(coefficient, len(model.inputs))}
                    for powers, coefficient in sorted(terms.items()) if coefficient
                ],
            }
            for index, terms in enumerate(model.terms)
        ],
    }


def _evaluations(models, points, ring):
    polynomials = [model.polynomials(ring) for model in models]
    rows = []
    for point in points:
        rows.append({
            "point": {name: str(value) for name, value in point.items()},
            "values": [str(ring.evaluate(poly, point)) for poly in polynomials[0]],
            "surrogate_values": [str(ring.evaluate(poly, point)) for poly in polynomials[1]],
        })
    return rows


def _difference_witness(source, surrogate, ideal, points, ring):
    source_polynomials, surrogate_polynomials = source.polynomials(ring), surrogate.polynomials(ring)
    for output, (left, right) in enumerate(zip(source_polynomials, surrogate_polynomials)):
        difference = ideal.normal(ring.add(left, right, -1))
        if not difference:
            continue
        for point in points:
            value = ring.evaluate(difference, point)
            if value:
                return output, difference, {"point": {name: str(v) for name, v in point.items()},
                                            "output": output,
                                            "source": str(ring.evaluate(left, point)),
                                            "surrogate": str(ring.evaluate(right, point))}
        return output, difference, None
    return None


def _apply_specification(model, specification, ring, ideal):
    if isinstance(specification, list):
        if len(specification) != model.width:
            raise ValueError("pointwise operators must produce the current readout width")
        probes = model.polynomials(ring)
        transformed = []
        requirements = []
        for expression in specification:
            polynomial, needed = _expression(expression, ring, probes)
            transformed.append(polynomial)
            requirements.extend(needed)
        for requirement in requirements:
            failure = ideal.preserves(_requirement_transform(requirement, ring))
            if failure is not None:
                index, remainder = failure
                return model, {"admissibility": "ideal_invariant",
                               "required_transforms": [_requirement_manifest(item) for item in requirements]}, {
                    "kind": "ideal_not_preserved", "operation": requirement["operation"],
                    "variable": requirement.get("variable"), "constraint_index": index,
                    "constraint": ring.text(ideal.constraints[index]),
                    "transformed_constraint": ring.text(remainder),
                }
        raw = []
        for polynomial in transformed:
            terms = {}
            for monomial, coefficient in polynomial.items():
                input_powers = monomial[:len(model.inputs)]
                parameter_powers = monomial[len(model.inputs):]
                terms.setdefault(input_powers, {})[parameter_powers] = coefficient
            raw.append(terms)
        updated = Model(model.inputs, model.parameters, model.width,
                        tuple(_canonical_terms(terms, ring, ideal, len(model.inputs)) for terms in raw),
                        model.declaration)
        return updated, {"admissibility": "ideal_invariant",
                         "required_transforms": [_requirement_manifest(item) for item in requirements]}, None
    if specification["kind"] == "coefficient_map":
        updated, changed = _coefficient_map(model, specification, ring, ideal)
        return updated, {"admissibility": "canonical_coefficients", "edited_coefficients": changed}, None
    updated, outcome = _gradient_step(model, specification, ring, ideal)
    if isinstance(outcome, dict):
        return model, {"admissibility": "domain_samples"}, outcome
    changed, loss_terms = outcome
    return updated, {
        "admissibility": "domain_samples", "edited_coefficients": changed,
        "gradient_parameters": list(model.parameters), "loss_terms": loss_terms,
        "sample_count": len(specification["samples"]),
    }, None


def study_polynomial(source, surrogate, domain, operators, steps, **overrides):
    limits = _limits(overrides)
    try:
        source_declaration, surrogate_declaration = _load(source), _load(surrogate)
        inputs = _names(source_declaration.get("inputs"), "inputs")
        parameters = _names(source_declaration.get("parameters"), "parameters")
        surrogate_inputs = _names(surrogate_declaration.get("inputs"), "surrogate inputs")
        surrogate_parameters = _names(surrogate_declaration.get("parameters"), "surrogate parameters")
        if set(inputs) & set(parameters) or set(surrogate_inputs) & set(surrogate_parameters):
            raise ValueError("inputs and parameters must be distinct")
        if (inputs, parameters) != (surrogate_inputs, surrogate_parameters):
            raise ValueError("source and surrogate need identical inputs and parameters")
        ring = Ring(inputs + parameters, limits)
        preliminary = Model(inputs, parameters, 0, (), source_declaration)
        ideal, points = _domain(domain, preliminary, ring)
        source_model, surrogate_model = _model(source_declaration, ring, ideal), _model(surrogate_declaration, ring, ideal)
        if source_model.variables != surrogate_model.variables or source_model.width != surrogate_model.width:
            raise ValueError("source and surrogate need identical inputs, parameters and readout width")
        sequence = _sequence(operators, steps, ring)
        source_polynomials, surrogate_polynomials = source_model.polynomials(ring), surrogate_model.polynomials(ring)
        differences = [ideal.normal(ring.add(left, right, -1))
                       for left, right in zip(source_polynomials, surrogate_polynomials)]
        mismatch = _difference_witness(source_model, surrogate_model, ideal, points, ring)
        base = {
            "schema": OUTPUT_FORMAT,
            "semantics": "exact rational polynomial functions on a declared algebraic input domain with free parameters",
            "numeric_semantics": "JSON floats denote their exact binary rational values",
            "source_sha256": digest(source_declaration),
            "surrogate_sha256": digest(surrogate_declaration),
            "operators_sha256": digest(operators),
            "sequence": [{"operator": name, "repeat": repeat} for name, repeat in sequence],
            "limits": {name: value for name, value in limits.items() if name != "operations_used"},
            "inputs": list(source_model.inputs),
            "parameters": list(source_model.parameters),
            "readout_width": source_model.width,
            "domain": {
                "constraint_count": len(ideal.constraints),
                "groebner_basis_size": len(ideal.basis),
                "equivalent": mismatch is None,
                "normal_form": ring.text(next((item for item in differences if item), {})),
            },
            "steps": [],
            "result": None,
        }
        if mismatch is not None:
            output, difference, witness = mismatch
            base["status"] = "different"
            base["domain"]["output"] = output
            base["domain"]["difference"] = ring.text(difference)
            base["domain"]["witness"] = witness
            return base
        current, surrogate_current = source_model, surrogate_model
        for name, repeat in sequence:
            for iteration in range(1, repeat + 1):
                specification = operators[name]
                record = {"operator": name, "iteration": iteration}
                base["steps"].append(record)
                current, metadata, witness = _apply_specification(current, specification, ring, ideal)
                record.update(metadata)
                if witness is not None:
                    record["witness"] = witness
                    base["status"] = "not_admissible"
                    return base
                surrogate_current, _, surrogate_witness = _apply_specification(
                    surrogate_current, specification, ring, ideal,
                )
                if surrogate_witness is not None or current.terms != surrogate_current.terms:
                    raise ArithmeticError("transported polynomial operator disagrees with its exact certificate")
        source_polynomials, surrogate_polynomials = current.polynomials(ring), surrogate_current.polynomials(ring)
        final_differences = [ideal.normal(ring.add(left, right, -1))
                             for left, right in zip(source_polynomials, surrogate_polynomials)]
        if any(final_differences):
            raise ArithmeticError("transported polynomial operator disagrees with its exact certificate")
        ring.spend(3 * len(points) * current.width)
        base["status"] = "transportable"
        base["result"] = {
            "equal": True,
            "canonical_polynomial_equal": not any(final_differences),
            "source": _model_report(current, ring),
            "surrogate": _model_report(surrogate_current, ring),
            "evaluations": _evaluations((current, surrogate_current), points, ring),
        }
        return base
    except BudgetExceeded as exc:
        return {"schema": OUTPUT_FORMAT, "status": "budget_exceeded", "budget": exc.details,
                "steps": [], "result": None}
