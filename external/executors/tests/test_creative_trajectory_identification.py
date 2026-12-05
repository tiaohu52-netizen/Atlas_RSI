from fractions import Fraction as F
from itertools import product

from external.executors import creative_trajectory_identification as study


def test_forward_factorization_matches_independent_latent_enumeration():
    for context, mechanism in product(range(2), study.mechanisms().values()):
        assert study.forward(study.conditionals(context, mechanism)) == study.latent(context, mechanism)


def test_point_and_marginal_observations_confuse_distinct_trajectory_laws():
    report, _ = study.run()
    for results in report['contexts'].values():
        assert results['point_counterexample']['alternate_legal']['observed_point'] == 0
        assert results['point_counterexample']['wrong']['observed_point'] == 0
        assert results['point_counterexample']['alternate_legal']['accepted'] == 1
        assert results['point_counterexample']['wrong']['accepted'] == 0
        pairs = results['certificates']
        assert all(pair['legacy']['status'] == 'equivalent' for pair in pairs.values())
        assert pairs['invalid']['omit_y']['status'] == 'equivalent'
        assert pairs['unfulfilled']['omit_c']['status'] == 'equivalent'
        assert pairs['allocation']['allocation']['status'] == 'different'
        assert pairs['allocation']['event_only']['status'] == 'equivalent'
        assert results['grid']['distinct_signatures'] == {
            'legacy': 1, 'accepted': 3, 'accepted_and_fulfilled': 9,
            'accepted_body_allocation': 27, 'joint': 27,
        }


def test_free_completion_bounds_are_sharp_and_zero_condition_is_explicit():
    law = study.latent(0, study.mechanisms()['reference'])
    law_without_y = study.observe(law, ('c', 'z', 'x', 'w'))
    bounds = study.completion_bounds(law_without_y, ('c', 'z', 'x', 'w'),
                                     lambda row: study.valid(0, row))
    assert bounds == {'status': 'unidentified', 'interval': [0, 1], 'zero_condition_possible': False}
    law_without_c = study.observe(law, ('z', 'x', 'y', 'w'))
    bounds = study.completion_bounds(law_without_c, ('z', 'x', 'y', 'w'),
                                     lambda row: row[0] == row[2], lambda row: study.valid(0, row))
    assert bounds == {'status': 'unidentified', 'interval': [0, 1], 'zero_condition_possible': False}
    outside = study.completion_bounds({(0,): F(1)}, ('c',),
                                      lambda row: True, lambda row: row[0] == 1)
    assert outside == {'status': 'zero_condition_mass', 'interval': None, 'zero_condition_possible': True}
    sometimes_outside = study.completion_bounds({(): F(1)}, (),
                                                lambda row: True, lambda row: row[0] == 1)
    assert sometimes_outside == {'status': 'unidentified', 'interval': [1, 1], 'zero_condition_possible': True}


def test_kl_projection_reweights_joint_paths_without_collapsing_cell_preferences():
    law = study.latent(0, study.mechanisms()['unfulfilled'])
    quotas = {0: (F(5, 6), F(3, 4)), 1: (F(7, 8), F(5, 6))}
    updated, info = study.project(law, 0, quotas)
    assert info['status'] == 'projected'
    assert updated is not None and set(updated) == set(law)
    for chat, (accept, fulfill_given_accept) in quotas.items():
        assert sum(m for p, m in updated.items() if p[0] == chat) == F(1, 2)
        assert sum(m for p, m in updated.items() if p[0] == chat and study.valid(0, p)) == accept / 2
        assert sum(m for p, m in updated.items() if p[0] == chat and study.category(0, p) == 'valid_fulfilled') == (
            accept * fulfill_given_accept / 2
        )
        for cell in study.CATEGORIES:
            ratios = {updated[p] / m for p, m in law.items() if p[0] == chat and study.category(0, p) == cell}
            assert len(ratios) == 1
    assert info['comparison']['positive_mass_perturbations'] > 0
    assert info['comparison']['min_excess_kl_display'] > 0


def test_positive_quota_on_a_zero_parent_cell_is_infeasible_with_witness():
    law = study.latent(0, study.Mechanism(F(0), F(0), F(1, 2)))
    updated, info = study.project(law, 0, {0: (F(1), F(1, 2)), 1: (F(1), F(1, 2))})
    assert updated is None
    assert info['status'] == 'infeasible_finite_kl'
    assert info['witnesses'] == [
        {'chat': chat, 'cell': 'valid_unfulfilled', 'parent_mass': 0, 'required_mass': '1/4'}
        for chat in range(2)
    ]
