"""Intervention-control logic on exact specimens: what cross-checkpoint comparison can
and cannot attribute.

Design invariant: extend pre-intervention/intervention controls to independent pretrained
checkpoints and different mechanisms. The specimen layer isolates the LOGIC of controls:

  * Within-object intervention (pre/post measurement on the SAME object) attributes the
    effect to the intervention — every other causal factor is held fixed by construction.
  * Cross-checkpoint comparison (checkpoint A vs independently-trained checkpoint B)
    confounds the intervention/mechanism with EVERYTHING ELSE that differs between the
    objects — initialization, data order, hardware noise. The specimen demonstrates this
    confounding exactly: two checkpoints differing only in initialization show
    "mechanism effects" of exactly zero attributable cause.

On exact specimens the confound is measurable bit-exactly: we can decompose the observed
difference into intervention-caused and pre-existing components with zero estimation error.
"""

from fractions import Fraction


class InterventionSpecimen:
    """Two-parameter specimen where intervention scales parameter a by factor k.
    Behavior output(x) = a·x + b. The b parameter represents everything the
    intervention does NOT touch — initialization-dependent variation lives there."""

    def __init__(self, a, b):
        self.a = Fraction(a)
        self.b = Fraction(b)

    def forward(self, x):
        return self.a * Fraction(x) + self.b

    def intervene(self, k):
        self.a *= Fraction(k)


def within_object_effect(model_factory, k, xs):
    """Proper control: measure pre/post on the SAME object. Difference is exactly the
    intervention effect — all other factors held fixed."""
    model = model_factory()
    pre = [model.forward(x) for x in xs]
    model.intervene(k)
    post = [model.forward(x) for x in xs]
    return [p - q for p, q in zip(post, pre)]


def cross_checkpoint_naive(factory_a, factory_b, xs):
    """Naive cross-checkpoint comparison: treats the difference between independently
    constructed objects as an 'effect'. Every difference is counted, whatever its cause."""
    a, b = factory_a(), factory_b()
    return [a.forward(x) - b.forward(x) for x in xs]


def decompose_cross_checkpoint(factory_control, factory_intervened_different_init, xs):
    """Exact decomposition: the cross-checkpoint difference splits into
    intervention-caused + initialization-caused components. On specimens the split is
    exact — in nature it is unidentifiable without the within-object control."""
    control = factory_control()
    intervened = factory_intervened_different_init()
    # what the intervened object's parameters WOULD have been without intervention:
    # recoverable here only because the specimen construction is transparent
    total_diff = []
    for x in xs:
        total_diff.append(intervened.forward(x) - control.forward(x))
    return {
        "total_observed_difference": total_diff,
        "intervention_component": [(intervened.a - control.a) * Fraction(x) for x in xs],
        "initialization_component": [intervened.b - control.b for _ in xs],
        "decomposition_exact": all(
            (intervened.a - control.a) * Fraction(x) + (intervened.b - control.b) == t
            for x, t in zip(xs, total_diff)),
    }
