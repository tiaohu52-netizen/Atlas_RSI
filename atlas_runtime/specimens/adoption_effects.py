"""Adoption-effect measurement design on exact specimens: equal-compute improver comparison.

Core measurement design: observe whether proposed training artifacts are adopted by later rounds
under equal compute budgets. The specimen isolates the measurement-design content:

  * Path dependence: an adoption in round t changes the object that round t+1 measures —
    cross-round comparisons confound improver quality with history.
  * Budget confounding: if improvers consume different measurement/compute budgets,
    naive comparison rewards the cheaper evaluator, not the better improver.
  * The equal-budget control: freeze total compute per improver, measure final object
    quality — differences are then attributable to the improver, exactly.

On the specimen everything is exact rational: adoption decisions, quality measurements,
and budget accounting carry zero noise, so the design principles are demonstrated
without statistical ambiguity.
"""

from fractions import Fraction


class ImprovementLoop:
    """Rounds of proposals over a one-dimensional quality landscape. The object's true
    quality is a position q in [0,1]; an improver proposes steps, an adopter accepts
    proposals whose MEASURED effect is positive. Measurement noise is controlled exactly
    by the experiment, and true quality is hidden from the loop but known to the analysis."""

    def __init__(self, q0):
        self.q = Fraction(q0)
        self.history = [{"round": 0, "q": self.q}]

    def propose_step(self, improver, round_index):
        """Deterministic proposal: improver quality determines step direction accuracy."""
        return improver["step_sizes"][round_index % len(improver["step_sizes"])]

    def run_round(self, improver, round_index, noise=Fraction(0)):
        step = self.propose_step(improver, round_index)
        measured_effect = step + noise  # adopter sees noisy effect
        adopted = measured_effect > 0
        if adopted:
            self.q = max(Fraction(0), min(Fraction(1), self.q + step))
        self.history.append({"round": round_index + 1, "q": self.q, "adopted": adopted,
                             "step": step, "measured_effect": measured_effect})
        return adopted


def equal_budget_comparison(improvers, q0, rounds, budget_per_improver):
    """The control: each improver gets exactly the same total step budget. Truncation
    at budget exhaustion is honest — excess rounds are marked, not silently run."""
    results = {}
    for name, improver in improvers.items():
        loop = ImprovementLoop(q0)
        spent = Fraction(0)
        rounds_run = 0
        for r in range(rounds):
            step = loop.propose_step(improver, r)
            cost = abs(step) if step else Fraction(1, 100)
            if spent + cost > budget_per_improver:
                break
            loop.run_round(improver, r)
            spent += cost
            rounds_run += 1
        results[name] = {"final_q": loop.q, "rounds_run": rounds_run, "budget_spent": spent,
                         "history": loop.history}
    return results


def naive_comparison_confounded(improvers, q0, rounds):
    """The confounded version: no budget control — improvers with bigger steps burn more
    compute per round, so fixed ROUND count is not fixed COMPUTE."""
    results = {}
    for name, improver in improvers.items():
        loop = ImprovementLoop(q0)
        spent = Fraction(0)
        for r in range(rounds):
            loop.run_round(improver, r)
            step = improver["step_sizes"][r % len(improver["step_sizes"])]
            spent += abs(step) if step else Fraction(1, 100)
        results[name] = {"final_q": loop.q, "compute_spent": spent}
    return results
