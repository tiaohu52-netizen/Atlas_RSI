"""Exact sparse rational polynomials and constraint ideals for fictional models."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import product
import math


#: DEFINITION (not a fold): the degree of the zero polynomial is zero.  The
#: zero polynomial has no monomial at all, and the maximum over an empty set
#: of monomial degrees is *defined* to be zero here -- it is the degree of the
#: zero object, not an absent measurement.
DEGREE_OF_ZERO_POLYNOMIAL = 0


class BudgetExceeded(ValueError):
    def __init__(self, limit, actual, allowed):
        self.details = {"limit": limit, "actual": actual, "allowed": allowed}
        super().__init__(f"{limit} exceeded: {actual} > {allowed}")


def _add_monomials(left, right):
    return tuple(a + b for a, b in zip(left, right))


def _divides(left, right):
    return all(a <= b for a, b in zip(left, right))


def _lcm(left, right):
    return tuple(max(a, b) for a, b in zip(left, right))


def _relatively_prime(left, right):
    return all(min(a, b) == 0 for a, b in zip(left, right))


@dataclass
class Ring:
    variables: tuple
    limits: dict

    def __post_init__(self):
        self.limits["operations_used"] = 0
        if len(self.variables) > self.limits["max_variables"]:
            raise BudgetExceeded("max_variables", len(self.variables), self.limits["max_variables"])
        self.spend(1)

    def spend(self, amount):
        used = self.limits["operations_used"] + amount
        if used > self.limits["max_operations"]:
            raise BudgetExceeded("max_operations", used, self.limits["max_operations"])
        self.limits["operations_used"] = used

    def check(self, value):
        bits = max(abs(value.numerator).bit_length(), value.denominator.bit_length())
        if bits > self.limits["max_coefficient_bits"]:
            raise BudgetExceeded("max_coefficient_bits", bits, self.limits["max_coefficient_bits"])
        return value

    def number(self, value):
        bits_limit = self.limits["max_coefficient_bits"]
        if isinstance(value, Fraction):
            return self.check(value)
        if isinstance(value, bool):
            raise ValueError("polynomial coefficients must be exact numbers, not booleans")
        if isinstance(value, int):
            if value.bit_length() > bits_limit:
                raise BudgetExceeded("max_coefficient_bits", value.bit_length(), bits_limit)
            return Fraction(value)
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError("polynomial coefficients must be finite")
            result = Fraction.from_float(value)
        elif isinstance(value, str):
            if len(value) > 4 * bits_limit:
                raise BudgetExceeded("max_coefficient_bits", 4 * len(value), bits_limit)
            lowered = value.lower()
            if "e" in lowered:
                exponent = lowered.rsplit("e", 1)[1].lstrip("+-").lstrip("0") or "0"
                if len(exponent) > len(str(bits_limit)) or abs(int(exponent)) > bits_limit:
                    raise BudgetExceeded("max_coefficient_bits", bits_limit + 1, bits_limit)
            try:
                result = Fraction(value)
            except (ValueError, ZeroDivisionError) as exc:
                raise ValueError("invalid rational polynomial coefficient") from exc
        else:
            raise ValueError("polynomial coefficients must be numbers or rational strings")
        return self.check(result)

    def clean(self, poly):
        self.spend(len(poly))
        out = {monomial: value for monomial, value in poly.items() if value}
        self.check_poly(out)
        return out

    def check_poly(self, poly):
        if len(poly) > self.limits["max_terms"]:
            raise BudgetExceeded("max_terms", len(poly), self.limits["max_terms"])
        # DEFINITION (not a fold): see DEGREE_OF_ZERO_POLYNOMIAL.
        degree = max((sum(monomial) for monomial in poly), default=DEGREE_OF_ZERO_POLYNOMIAL)
        if degree > self.limits["max_degree"]:
            raise BudgetExceeded("max_degree", degree, self.limits["max_degree"])

    def constant(self, value):
        value = self.number(value)
        return {self.zero: value} if value else {}

    @property
    def zero(self):
        return (0,) * len(self.variables)

    def variable(self, name):
        if name not in self.variables:
            raise ValueError(f"unknown polynomial variable {name!r}")
        powers = [0] * len(self.variables)
        powers[self.variables.index(name)] = 1
        return {tuple(powers): Fraction(1)}

    def monomial(self, powers, value=1):
        if len(powers) != len(self.variables) or any(type(p) is not int or p < 0 for p in powers):
            raise ValueError("invalid polynomial monomial powers")
        value = self.number(value)
        return {tuple(powers): value} if value else {}

    def add(self, left, right, sign=1):
        self.spend(len(right))
        out = dict(left)
        for monomial, coefficient in right.items():
            value = self.check(out.get(monomial, Fraction(0)) + sign * coefficient)
            if value:
                out[monomial] = value
            else:
                out.pop(monomial, None)
        self.check_poly(out)
        return out

    def scale(self, poly, value):
        value = self.number(value)
        self.spend(len(poly))
        return self.clean({monomial: self.check(coefficient * value) for monomial, coefficient in poly.items()})

    def multiply(self, left, right):
        self.spend(len(left) * len(right))
        out = {}
        for a, ca in left.items():
            for b, cb in right.items():
                monomial = _add_monomials(a, b)
                value = self.check(out.get(monomial, Fraction(0)) + ca * cb)
                if value:
                    out[monomial] = value
                else:
                    out.pop(monomial, None)
                self.check_poly(out)
        return out

    def power(self, poly, exponent):
        if type(exponent) is not int or exponent < 0:
            raise ValueError("polynomial powers must be nonnegative integers")
        result = self.constant(1)
        factor = poly
        while exponent:
            if exponent & 1:
                result = self.multiply(result, factor)
            exponent >>= 1
            if exponent:
                factor = self.multiply(factor, factor)
        return result

    def derivative(self, poly, variable):
        index = self.variables.index(variable)
        self.spend(len(poly))
        out = {}
        for monomial, coefficient in poly.items():
            if not monomial[index]:
                continue
            child = list(monomial)
            factor = child[index]
            child[index] -= 1
            out[tuple(child)] = self.check(coefficient * factor)
        return self.clean(out)

    def translate(self, poly, variable, amount):
        index = self.variables.index(variable)
        amount = self.number(amount)
        self.spend(sum(sum(monomial) + 1 for monomial in poly))
        out = {}
        for monomial, coefficient in poly.items():
            degree = monomial[index]
            for kept in range(degree + 1):
                child = list(monomial)
                child[index] = kept
                factor = self.check(coefficient * math.comb(degree, kept) * amount ** (degree - kept))
                value = self.check(out.get(tuple(child), Fraction(0)) + factor)
                if value:
                    out[tuple(child)] = value
                else:
                    out.pop(tuple(child), None)
        return self.clean(out)

    def finite_average(self, poly, samples):
        self.spend(len(poly) * len(samples))
        total = sum((weight for _, weight in samples), Fraction(0))
        if not total:
            raise ValueError("finite average weights must have a nonzero sum")
        out = {}
        for monomial, coefficient in poly.items():
            value = Fraction(0)
            for point, weight in samples:
                factor = self.check(coefficient * weight)
                for name, coordinate in point.items():
                    power = self.check(coordinate ** monomial[self.variables.index(name)])
                    factor = self.check(factor * power)
                value = self.check(value + factor)
            value = self.check(value / total)
            child = list(monomial)
            for name in samples[0][0]:
                child[self.variables.index(name)] = 0
            if value:
                out[tuple(child)] = self.check(out.get(tuple(child), Fraction(0)) + value)
        return self.clean(out)

    def uniform_average(self, poly, bounds):
        self.spend(len(poly) * len(bounds))
        out = {}
        for monomial, coefficient in poly.items():
            value = coefficient
            child = list(monomial)
            for name, lower, upper in bounds:
                index = self.variables.index(name)
                degree = monomial[index]
                upper_power = self.check(upper ** (degree + 1))
                lower_power = self.check(lower ** (degree + 1))
                numerator = self.check(upper_power - lower_power)
                width = self.check(upper - lower)
                denominator = self.check((degree + 1) * width)
                moment = self.check(numerator / denominator)
                value = self.check(value * moment)
                child[index] = 0
            if value:
                out[tuple(child)] = self.check(out.get(tuple(child), Fraction(0)) + value)
        return self.clean(out)

    def evaluate(self, poly, point):
        self.spend(len(poly))
        total = Fraction(0)
        for monomial, coefficient in poly.items():
            value = coefficient
            for name, exponent in zip(self.variables, monomial):
                value = self.check(value * point[name] ** exponent)
            total = self.check(total + value)
        return total

    def text(self, poly, offset=0):
        if not poly:
            return "0"
        pieces = []
        for monomial in sorted(poly, reverse=True):
            coefficient = poly[monomial]
            factors = []
            for name, exponent in zip(self.variables[offset:], monomial):
                if exponent:
                    factors.append(name if exponent == 1 else f"{name}^{exponent}")
            body = "*".join(factors)
            if not factors and coefficient == 1:
                pieces.append(("", "1"))
                continue
            sign = "-" if coefficient < 0 else ""
            magnitude = abs(coefficient)
            prefix = "" if magnitude == 1 and factors else str(magnitude)
            pieces.append((sign, prefix + ("*" if prefix and factors else "") + body))
        text = pieces[0][0] + pieces[0][1]
        for sign, body in pieces[1:]:
            text += " - " if sign else " + "
            text += body
        return text


class Ideal:
    def __init__(self, ring, constraints):
        self.ring = ring
        if len(constraints) > ring.limits["max_constraints"]:
            raise BudgetExceeded("max_constraints", len(constraints), ring.limits["max_constraints"])
        self.constraints = [ring.clean(item) for item in constraints]
        self.basis = []
        self.pairs_used = 0
        self.inconsistent = False
        self._leads = []
        self._lead_index = {}
        for constraint in self.constraints:
            if constraint:
                normalized = self._normalize(constraint)
                if normalized == {ring.zero: Fraction(1)}:
                    self.inconsistent = True
                    return
                if len(self.basis) >= ring.limits["max_groebner_basis"]:
                    raise BudgetExceeded("max_groebner_basis", len(self.basis) + 1,
                                         ring.limits["max_groebner_basis"])
                self.basis.append(normalized)
                lead = max(normalized)
                self._leads.append(lead)
                self._lead_index.setdefault(lead, len(self.basis) - 1)
        self._compute_basis()

    def _normalize(self, poly):
        leading = max(poly)
        return self.ring.scale(poly, Fraction(1) / poly[leading])

    def _leading(self, poly):
        monomial = max(poly)
        return monomial, poly[monomial]

    def _divisor_index(self, monomial):
        leads = self._lead_index
        if not leads:
            return None
        space = 1
        for power in monomial:
            space *= power + 1
        best = None
        if space < len(leads):
            for sub in product(*(range(power + 1) for power in monomial)):
                candidate = leads.get(sub)
                if candidate is not None and (best is None or candidate < best):
                    best = candidate
            return best
        for lead, candidate in leads.items():
            if (best is None or candidate < best) and _divides(lead, monomial):
                best = candidate
                if best == 0:
                    break
        return best

    def normal(self, poly):
        if self.inconsistent:
            return {}
        remainder = {}
        pending = dict(poly)
        while pending:
            self.ring.spend(1)
            monomial = max(pending)
            coefficient = pending[monomial]
            divisor_index = self._divisor_index(monomial)
            if divisor_index is None:
                remainder[monomial] = coefficient
                del pending[monomial]
                continue
            divisor = self.basis[divisor_index]
            lead, leading_coefficient = self._leading(divisor)
            factor = coefficient / leading_coefficient
            for term, value in divisor.items():
                child = _add_monomials(term, tuple(a - b for a, b in zip(monomial, lead)))
                updated = self.ring.check(pending.get(child, Fraction(0)) - factor * value)
                if updated:
                    pending[child] = updated
                else:
                    pending.pop(child, None)
        return self.ring.clean(remainder)

    def _tail_reduce(self, new_index):
        divisor = self.basis[new_index]
        lead = self._leads[new_index]
        coefficient = divisor[lead]
        for other in range(new_index):
            poly = self.basis[other]
            own_lead = self._leads[other]
            pending = {monomial: value for monomial, value in poly.items() if monomial != own_lead}
            if not pending:
                continue
            kept = {own_lead: poly[own_lead]}
            changed = False
            while pending:
                self.ring.spend(1)
                monomial = max(pending)
                value = pending[monomial]
                if not _divides(lead, monomial):
                    kept[monomial] = value
                    del pending[monomial]
                    continue
                changed = True
                factor = value / coefficient
                shift = tuple(a - b for a, b in zip(monomial, lead))
                for term, term_value in divisor.items():
                    child = _add_monomials(term, shift)
                    updated = self.ring.check(pending.get(child, Fraction(0)) - factor * term_value)
                    if updated:
                        pending[child] = updated
                    else:
                        pending.pop(child, None)
            if changed:
                self.basis[other] = self.ring.clean(kept)

    def _s_polynomial(self, left, right):
        left_lead, left_coefficient = self._leading(left)
        right_lead, right_coefficient = self._leading(right)
        common = _lcm(left_lead, right_lead)
        left_monomial = tuple(a - b for a, b in zip(common, left_lead))
        right_monomial = tuple(a - b for a, b in zip(common, right_lead))
        first = self.ring.scale({_add_monomials(term, left_monomial): value for term, value in left.items()},
                                Fraction(1) / left_coefficient)
        second = self.ring.scale({_add_monomials(term, right_monomial): value for term, value in right.items()},
                                 Fraction(1) / right_coefficient)
        return self.ring.add(first, second, -1)

    def _compute_basis(self):
        leads = self._leads
        pairs = []
        for i in range(len(self.basis)):
            for j in range(i + 1, len(self.basis)):
                common = _lcm(leads[i], leads[j])
                pairs.append((sum(common), common, i, j))
        processed = set()
        while pairs:
            entry = min(pairs)
            pairs.remove(entry)
            i, j = entry[2], entry[3]
            key = (i, j) if i < j else (j, i)
            if key in processed:
                continue
            left, right = leads[i], leads[j]
            common = entry[1]
            if _relatively_prime(left, right):
                processed.add(key)
                continue
            covered = False
            for other in range(len(self.basis)):
                if other in (i, j):
                    continue
                lead = leads[other]
                if not _divides(lead, common):
                    continue
                if _lcm(left, lead) == common or _lcm(right, lead) == common:
                    continue
                if ((other, i) if other < i else (i, other)) in processed and \
                        ((other, j) if other < j else (j, other)) in processed:
                    covered = True
                    break
            if covered:
                processed.add(key)
                continue
            self.pairs_used += 1
            if self.pairs_used > self.ring.limits["max_groebner_pairs"]:
                raise BudgetExceeded("max_groebner_pairs", self.pairs_used,
                                     self.ring.limits["max_groebner_pairs"])
            reduced = self.normal(self._s_polynomial(self.basis[i], self.basis[j]))
            processed.add(key)
            if not reduced:
                continue
            if reduced == {self.ring.zero: Fraction(1)}:
                self.inconsistent = True
                return
            if len(self.basis) >= self.ring.limits["max_groebner_basis"]:
                raise BudgetExceeded("max_groebner_basis", len(self.basis) + 1,
                                     self.ring.limits["max_groebner_basis"])
            reduced = self._normalize(reduced)
            index = len(self.basis)
            self.basis.append(reduced)
            lead = max(reduced)
            self._leads.append(lead)
            self._lead_index.setdefault(lead, index)
            self._tail_reduce(index)
            for other in range(index):
                common = _lcm(leads[other], lead)
                pairs.append((sum(common), common, other, index))

    def preserves(self, transform):
        for index, constraint in enumerate(self.constraints):
            remainder = self.normal(transform(constraint))
            if remainder:
                return index, remainder
        return None
