"""Bounds for a policy that independently chooses one feasible action per complete request.

Finite-game constraint generation proposes policies with a numerical LP. Every
reported bound is then computed with rational arithmetic. A feasible policy
gives an upper bound by its worst source mixture; any distribution over feasible
source mixtures gives a lower bound by its cheapest expected regret across actions.
"""
from fractions import Fraction

from .mixture_selection import _dot, _json_number, _number, _worst


def _probabilities(nonnegative):
    weights = [max(Fraction(0), Fraction(str(float(v)))) for v in nonnegative]
    total = sum(weights)
    return [w/total for w in weights] if total else [Fraction(int(i == 0)) for i in range(len(weights))]


def _cut(mass, losses):
    at_mass = [_dot(row, mass) for row in losses.values()]
    oracle = min(at_mass)
    return tuple(mass), [value-oracle for value in at_mass]


def _distribution(names, weights):
    return ({n:_json_number(w) for n,w in zip(names,weights) if w},
            {n:str(w) for n,w in zip(names,weights) if w})


def solve(losses, sources, lower, upper, pointwise, pure, costs, options):
    unknown = options.keys() - {"absolute_gap", "max_iterations"}
    if unknown:
        raise ValueError(f"unknown randomized solver options: {sorted(unknown)}")
    gap_goal = _number(options.get("absolute_gap", 0), "randomized absolute gap")
    limit = options.get("max_iterations")
    if gap_goal < 0 or limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError("randomized gap and iteration budget must be nonnegative")
    names = list(losses)
    policy = [Fraction(int(a == pure)) for a in names]
    best_row = losses[pure]
    upper_value, rival, adverse = _worst(best_row, losses, lower, upper, pointwise)
    cuts = dict([_cut(adverse, losses)])
    lower_value = Fraction(0)
    dual = {tuple(adverse): Fraction(1)}
    iteration = 0
    reason = None
    while upper_value - lower_value > gap_goal:
        if limit is not None and iteration >= limit:
            reason = "iteration_budget"
            break
        try:
            from scipy.optimize import linprog
        except ImportError:
            reason = "needs_backend: scipy.optimize.linprog for a tighter randomized policy"
            break
        # A single payoff rescaling keeps the LP conditioned in the units of this problem.
        scale = max((max(payoffs) for payoffs in cuts.values()), default=0) or Fraction(1)
        inequalities = [[float(v/scale) for v in payoffs] + [-1.] for payoffs in cuts.values()]
        result = linprog([0.]*len(names) + [1.], A_ub=inequalities, b_ub=[0.]*len(cuts),
                         A_eq=[[1.]*len(names) + [0.]], b_eq=[1.], bounds=(0, None), method="highs")
        iteration += 1
        if not result.success:
            reason = str(result.message)
            break
        trial = _probabilities(result.x[:-1])
        mixed = [_dot(trial, column) for column in zip(*losses.values())]
        trial_upper, competitor, chosen = _worst(mixed, losses, lower, upper, pointwise)
        if trial_upper < upper_value:
            upper_value, policy, best_row, rival, adverse = trial_upper, trial, mixed, competitor, chosen
        dual_weights = _probabilities(-result.ineqlin.marginals)
        trial_lower = min(_dot(dual_weights, column) for column in zip(*cuts.values()))
        if trial_lower > lower_value:
            lower_value = trial_lower
            dual = {mass:q for mass,q in zip(cuts,dual_weights) if q}
        if upper_value - lower_value <= gap_goal:
            break
        mass, payoffs = _cut(chosen, losses)
        if mass in cuts:
            reason = "numerical LP repeated a source mixture; the certified gap is reported"
            break
        cuts[mass] = payoffs

    probabilities, exact_probabilities = _distribution(names, policy)
    mixture, exact_mixture = _distribution(sources, adverse)
    opposing = []
    for mass, weight in dual.items():
        values, exact = _distribution(sources, mass)
        competitor = min(names, key=lambda a: _dot(losses[a], mass))
        opposing.append(dict(weight=_json_number(weight), exact_weight=str(weight),
                             mixture=values, exact_mixture=exact, competitor=competitor))
    gap = upper_value - lower_value
    status = "exact" if not gap else "within_tolerance" if gap <= gap_goal else "bounded"
    report = dict(status=status, iterations=iteration, policy=probabilities, exact_policy=exact_probabilities,
                  lower_bound=_json_number(lower_value), upper_bound=_json_number(upper_value), gap=_json_number(gap),
                  exact_bounds={"lower":str(lower_value), "upper":str(upper_value), "gap":str(gap)},
                  witness=dict(mixture=mixture, exact_mixture=exact_mixture, competitor=rival,
                               selected_loss=_json_number(_dot(best_row, adverse)),
                               competitor_loss=_json_number(_dot(losses[rival], adverse))),
                  dual=opposing)
    if reason is not None:
        report["stop_reason"] = reason
    if costs:
        report["expected_cost"] = _json_number(_dot(policy, [costs[a] for a in names]))
        report["max_realized_cost"] = _json_number(max(costs[a] for a in probabilities))
    return report
