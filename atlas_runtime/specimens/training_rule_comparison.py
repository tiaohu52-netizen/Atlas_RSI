"""Training-rule comparison on exact specimens: old-capability loss under exact measurement.

Design requirements: nonzero old-capability baselines, independent evaluation
questions. The specimen is a two-capability linear model — capabilities live in
independent directions so forgetting is measurable exactly per-capability, and the
evaluation questions are independent of the training examples by construction.

Comparison panel (all exact rational arithmetic):
  * plain — gradient descent on new-task examples only
  * replay — new-task examples mixed with old-task rehearsal examples
  * regularized — new-task gradient plus quadratic pull toward pre-training weights

Everything is measurable exactly: pre/post per-capability loss, no estimation noise —
differences between rules are exact rational witnesses, not statistical effects.
"""

from fractions import Fraction


class TwoCapabilityModel:
    """y = w1·x1 + w2·x2. Capability A reads x1 (weight w1), capability B reads x2 (w2).
    Initial weights nonzero in BOTH directions — the nonzero-baseline requirement."""

    def __init__(self, w1, w2):
        self.w = [Fraction(w1), Fraction(w2)]

    def predict(self, x):
        return self.w[0] * Fraction(x[0]) + self.w[1] * Fraction(x[1])

    def loss(self, examples):
        total = Fraction(0)
        for x, y in examples:
            total += (self.predict(x) - Fraction(y)) ** 2
        return total / len(examples)

    def gradient_step(self, examples, lr, extra_grad=None):
        grad = [Fraction(0), Fraction(0)]
        for x, y in examples:
            err = self.predict(x) - Fraction(y)
            grad[0] += 2 * err * Fraction(x[0])
            grad[1] += 2 * err * Fraction(x[1])
        n = len(examples)
        for i in range(2):
            g = grad[i] / n + (extra_grad[i] if extra_grad else Fraction(0))
            self.w[i] -= Fraction(lr) * g


def train_plain(model, new_examples, lr, steps):
    for _ in range(steps):
        model.gradient_step(new_examples, lr)


def train_replay(model, new_examples, old_examples, lr, steps):
    mixed = list(new_examples) + list(old_examples)
    for _ in range(steps):
        model.gradient_step(mixed, lr)


def train_regularized(model, new_examples, lr, steps, lam):
    anchor = list(model.w)
    for _ in range(steps):
        pull = [2 * Fraction(lam) * (model.w[i] - anchor[i]) for i in range(2)]
        model.gradient_step(new_examples, lr, extra_grad=pull)


def compare_rules(w_init, old_examples, new_examples, eval_old, lr, steps, lam):
    """Full panel comparison. eval_old: INDEPENDENT evaluation questions for the old
    capability — disjoint from both training sets (the nonzero-baseline independence
    requirement)."""
    results = {}
    for rule in ("plain", "replay", "regularized"):
        model = TwoCapabilityModel(*w_init)
        pre_new = model.loss(new_examples)
        pre_eval = model.loss(eval_old)
        if rule == "plain":
            train_plain(model, new_examples, lr, steps)
        elif rule == "replay":
            train_replay(model, new_examples, old_examples, lr, steps)
        else:
            train_regularized(model, new_examples, lr, steps, lam)
        results[rule] = {
            "new_loss_before": pre_new, "new_loss_after": model.loss(new_examples),
            "old_eval_loss_before": pre_eval, "old_eval_loss_after": model.loss(eval_old),
            "forgetting": model.loss(eval_old) - pre_eval,
            "weights_after": list(model.w),
        }
    return results
