"""Bridge between finite multilinear corner specimens and parametric polynomial specimens.

A multilinear corner specimen is already a parametric polynomial family: its coefficients are exact
rational parameters. This module makes that explicit, in both directions:

  * `to_parametric` emits an `atlas-parametric-polynomial-specimen-v1` declaration whose inputs are the
    axes and whose parameters are the declared multilinear coefficients, one per (term, output). The
    family is exactly the equivalence class of surfaces sharing the specimen's support; the measured
    values from `measured_values` pin the instance. Because every parameter appears with degree one in
    one input monomial, the structure is multilinear by construction, and exact symbolic gradient
    training (`specimen_polynomial_operator`) preserves that structure: gradient factors are numbers
    at the declared sample points, so updates rescale coefficient polynomials without ever leaving the
    support.
  * `to_multilinear` materializes a parametric specimen back into corner form by substituting parameter
    values into the coefficient polynomials — exact rational arithmetic, no forward pass anywhere.

The composition this enables: measure corners once, train or edit the fictional model exactly and
symbolically, materialize, and hand the result to the finite operator laboratory or the missing-edge
oracle — the whole pipeline runs without a single model forward.

On the Boolean cube x_i^2 = x_i, but the ideal need not be declared for exactness here: the family is
multilinear in the inputs by construction, and samples in exact training sit on corners, so no higher
input power ever arises.
"""

from __future__ import annotations

from fractions import Fraction

from .oracle import initial_table
from .operators import _surface, _limits

PARAMETRIC_FORMAT = "atlas-parametric-polynomial-specimen-v1"
MULTILINEAR_FORMAT = "atlas-multilinear-specimen-v1"


def parameter_name(term_bits, output):
    return "c_%x_%d" % (term_bits, output)


def _specimen_parts(specimen):
    surface = _surface(specimen, _limits({}))
    terms = {}
    for entry in specimen["terms"]:
        bits = 0
        for axis in entry["axes"]:
            bits |= 1 << surface.axes.index(axis)
        terms[bits] = entry["coefficient"]
    return surface, terms


def to_parametric(specimen):
    """Exact conversion: every declared multilinear coefficient becomes one parameter."""
    surface, terms = _specimen_parts(specimen)
    parameters = sorted(parameter_name(bits, output) for bits in terms for output in range(surface.width))
    outputs = []
    for output in range(surface.width):
        output_terms = []
        for bits in sorted(terms):
            powers = [1 if bits >> axis & 1 else 0 for axis in range(len(surface.axes))]
            one_hot = [1 if name == parameter_name(bits, output) else 0 for name in parameters]
            output_terms.append({"powers": powers,
                                 "coefficient": {"terms": [{"powers": one_hot, "value": "1"}]}})
        outputs.append({"name": "out%d" % output, "terms": output_terms})
    return {"format": PARAMETRIC_FORMAT, "inputs": list(surface.axes), "parameters": parameters,
            "outputs": outputs, "domain": {"constraints": []}}


def measured_values(specimen):
    """The measured coefficient values, exact rationals keyed by parameter name."""
    surface, terms = _specimen_parts(specimen)
    values = {}
    for bits, coefficients in terms.items():
        for output in range(surface.width):
            values[parameter_name(bits, output)] = Fraction(coefficients[output])
    return values


def coefficient_value(coefficient, values, parameters):
    """Substitute parameter values into one coefficient polynomial — exact rationals."""
    total = Fraction(0)
    for term in coefficient["terms"]:
        value = Fraction(term["value"])
        for name, exponent in zip(parameters, term["powers"]):
            if exponent:
                value *= values[name] ** exponent
        total += value
    return total


def to_multilinear(declaration, values):
    """Materialize a parametric specimen into corner form at the given parameter values.

    Only coefficient polynomials that are linear-or-constant in the parameters with degree-one
    input monomials materialize exactly onto multilinear support; anything else raises, because
    corner form cannot represent it — the bridge fails closed rather than truncating.
    """
    axes = list(declaration["inputs"])
    parameters = list(declaration["parameters"])
    width = len(declaration["outputs"])
    collected = {}
    for output, out in enumerate(declaration["outputs"]):
        for term in out["terms"]:
            powers = term["powers"]
            if any(power > 1 for power in powers):
                raise ValueError("input powers above one leave the multilinear class")
            bits = sum(1 << axis for axis, power in enumerate(powers) if power)
            value = coefficient_value(term["coefficient"], values, parameters)
            collected.setdefault(bits, [Fraction(0)] * width)
            collected[bits][output] += value
    terms = []
    for bits in sorted(collected):
        coefficients = collected[bits]
        if any(coefficients):
            terms.append({"axes": sorted(axes[axis] for axis in range(len(axes)) if bits >> axis & 1),
                          "coefficient": [str(value) for value in coefficients]})
    return {"format": MULTILINEAR_FORMAT, "axes": axes, "terms": terms,
            "readout": {"leaves": []}, "reference": {"active": []}}


def corner_table(specimen):
    """Convenience: exact rational corner table of a multilinear specimen."""
    surface = _surface(specimen, _limits({}))
    return initial_table(surface)


def training_certificate(specimen, train, steps=1):
    """The exact affine certificate of symbolic training on a bridged specimen.

    Because bridge coefficients are linear in the parameters and the squared-loss gradient keeps them
    linear, every gradient step is an affine transformation of the original coefficient vector:
    c' = M c + b. The certificate is that matrix and offset, per input monomial and output, with exact
    rationals — it is the complete answer to "how does this training change the model", readable both
    as numbers and as algebra: column j of row i says how strongly measurement coefficient j enters
    the updated coefficient i, and the offset b says what the training targets inject.
    """
    from .polynomial_operators import _load, Ring, Ideal, _model, _gradient_step, _limits
    declaration = to_parametric(specimen)
    inputs, parameters = tuple(declaration["inputs"]), tuple(declaration["parameters"])
    ring = Ring(inputs + parameters, _limits({"max_operations": 100_000_000}))
    model = _model(declaration, ring, Ideal(ring, []))
    for _ in range(steps):
        model, _ = _gradient_step(model, train, ring, Ideal(ring, []))
    rows = []
    n = len(parameters)
    for output, terms in enumerate(model.terms):
        for powers, coefficient in sorted(terms.items()):
            matrix = [[Fraction(0)] * n for _ in range(n)]
            offset = {}
            # each coefficient polynomial is affine: constant plus one monomial per parameter
            affine_rows = {}
            for monomial, value in coefficient.items():
                nonzero = [index for index, exponent in enumerate(monomial) if exponent]
                if len(nonzero) == 0:
                    offset[powers] = value
                elif len(nonzero) == 1 and monomial[nonzero[0]] == 1:
                    affine_rows.setdefault(powers, {})[nonzero[0]] = value
                else:
                    raise ValueError("coefficient left the affine class — certificate cannot linearize")
            rows.append({
                "output": output,
                "input_powers": list(powers),
                "offset": str(offset.get(powers, Fraction(0))),
                "matrix_row": [str(affine_rows.get(powers, {}).get(j, Fraction(0))) for j in range(n)],
                "reading": "updated coefficient = offset + sum(matrix_row[j] * parameter[j]); "
                           "nonzero entries name exactly which measured coefficients enter this update",
            })
    return {
        "format": "atlas-specimen-training-certificate-v1",
        "parameters": list(parameters),
        "semantics": "exact affine certificate: every update is linear in the measured coefficients "
                     "because bridge coefficients are parameter-linear and squared-loss gradients preserve that",
        "steps": steps,
        "rows": rows,
    }
