from fractions import Fraction as F

from external.executors import creative_trajectory_identification as specimen
from external.executors.trajectory_distribution import project_groups


def test_grouped_projection_uses_caller_categories_and_keeps_cell_odds():
    law = {('introduction', 'first buyer'): F(1, 8), ('introduction', 'other buyer'): F(1, 4),
           ('introduction', 'pending'): F(1, 8), ('direct', 'other route'): F(1, 2)}
    membership = {key: {'still due' if key[1] == 'pending' else 'completed'} for key in law if key[0] == 'introduction'}
    updated, info = project_groups(law, membership, {'introduction': {'completed': F(1, 2), 'still due': F(1, 2)}})
    assert info['status'] == 'projected'
    assert updated == {('introduction', 'first buyer'): F(1, 12), ('introduction', 'other buyer'): F(1, 6),
                       ('introduction', 'pending'): F(1, 4), ('direct', 'other route'): F(1, 2)}


def test_unknown_group_membership_produces_sharp_interval_and_no_point_update():
    a, b = ('choice', 'a'), ('choice', 'b')
    updated, info = project_groups({a: F(1, 3), b: F(2, 3)}, {a: {'ready'}, b: None},
                                   {'choice': {'ready': F(1, 2), 'pending': F(1, 2)}})
    assert updated is None and info['status'] == 'unidentified_group_membership'
    assert info['choices']['choice']['groups']['ready']['conditional_bounds'] == [F(1, 3), F(1)]
    assert info['choices']['choice']['groups']['pending']['conditional_bounds'] == [F(0), F(2, 3)]


def test_zero_support_witness_distinguishes_nonexistent_chat_condition():
    row = ('chosen', 'seen')
    updated, info = project_groups({row: 1}, {row: {'pending'}},
                                   {'chosen': {'done': F(1, 2), 'pending': F(1, 2)}, 'absent': {'done': 1}})
    assert updated is None and info['status'] == 'infeasible_finite_kl'
    assert info['zero_support_witnesses'] == [
        {'choice': 'chosen', 'group': 'done', 'parent_upper_mass': F(0), 'required_mass': F(1, 2)}]
    assert info['zero_mass_choices'] == ['absent']
    assert info['choices']['absent']['groups']['done']['conditional_bounds'] is None


def test_general_projection_exactly_reproduces_frozen_symbolic_projections():
    a, f = F(9, 10), F(3, 4)
    q = {c: dict(zip(specimen.CATEGORIES, (a*f, a*(1-f), 1-a), strict=True)) for c in range(2)}
    for g in range(2):
        for mechanism in specimen.mechanisms().values():
            law = specimen.latent(g, mechanism)
            expected, _ = specimen.project(law, g, {c: (a, f) for c in range(2)})
            paired = {(p[0], p): mass for p, mass in law.items()}
            membership = {(p[0], p): {specimen.category(g, p)} for p in law}
            actual, info = project_groups(paired, membership, q)
            assert info['status'] == 'projected'
            assert {p: mass for (_, p), mass in actual.items()} == expected
