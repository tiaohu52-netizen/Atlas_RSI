from fractions import Fraction as F

import torch

from external.executors.creative_shared_evidence import longest_shared_successors, restore_mass
from external.executors.trajectory_distribution import project_groups


def test_longest_suffix_requires_same_successor_in_both_sources():
    assert longest_shared_successors([], [1, 2], [1, 2]) is None
    trace = longest_shared_successors([6, 1, 2], [1, 2, 8, 2, 4], [1, 2, 9, 2, 4])
    assert trace == {'suffix_ids': [2], 'support': [{'token_id': 4, 'h_starts': [3], 'p_starts': [3]}]}
    trace = longest_shared_successors([6, 1, 2], [1, 2, 8, 1, 2, 9], [1, 2, 9, 1, 2, 8])
    assert trace['suffix_ids'] == [1, 2]
    assert [r['token_id'] for r in trace['support']] == [8, 9]


def test_vocabulary_projection_matches_exact_grouped_projection():
    parent = {('chat', 0): F(1, 5), ('chat', 1): F(3, 10), ('chat', 2): F(1, 10), ('chat', 3): F(2, 5)}
    membership = {p: {'shared' if p[1] in (0, 2) else 'other'} for p in parent}
    updated, info = project_groups(parent, membership, {'chat': {'shared': F(1, 2), 'other': F(1, 2)}})
    assert info['status'] == 'projected'
    raw = torch.tensor([float(value) for value in parent.values()], dtype=torch.float64).log()
    reference = torch.tensor([.30, .25, .20, .25], dtype=torch.float64).log()
    assert restore_mass(raw, reference, []) is raw
    actual = restore_mass(raw, reference, [0, 2]).exp()
    torch.testing.assert_close(actual, torch.tensor([float(updated[p]) for p in parent], dtype=torch.float64))
