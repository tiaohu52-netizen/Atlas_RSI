import unittest

import torch
import torch.nn.functional as F

from external.executors.creative_operator_real import GROUPS, Observation, Probe


class OutputPartitionTests(unittest.TestCase):
    def test_sparse_partition_matches_dense_softmax_and_gradient(self):
        dense = torch.tensor([[1.0, 0.5, 0.0, 2.0, -0.25], [-1.0, 1.0, 1.5, -0.5, 0.25]],
                             dtype=torch.float64)
        selected = torch.tensor([0, 3])
        gold = torch.tensor([3, 4])
        group_ids = torch.tensor([0, 2, 2, 1, 2])
        residual = torch.tensor([1, 2, 4])
        probe = Probe.__new__(Probe)
        probe.selected_groups = [torch.where(group_ids[selected] == group)[0] for group in range(len(GROUPS))]
        partition = torch.stack([
            dense[:, residual[group_ids[residual] == group]].logsumexp(1) for group in range(len(GROUPS))
        ], dim=1)
        observation = Observation(torch.empty(2, 0), dense[:, selected], partition,
                                  dense.gather(1, gold[:, None]).flatten(), torch.tensor([1, -1]), group_ids[gold])
        delta = torch.tensor([[0.2, -0.4], [1.0, 0.3]], dtype=torch.float64, requires_grad=True)
        nll, grouped, kl = probe.read(observation, lambda _h: delta)
        edited_dense = dense.index_add(1, selected, delta)
        reference = edited_dense.log_softmax(1)
        reference_group = torch.stack([reference[:, group_ids == group].exp().sum(1)
                                       for group in range(len(GROUPS))], dim=1)
        reference_nll = -reference.gather(1, gold[:, None]).flatten()
        reference_kl = F.kl_div(reference, dense.softmax(1), reduction="none").sum(1)
        torch.testing.assert_close(nll, reference_nll)
        torch.testing.assert_close(grouped.exp(), reference_group)
        torch.testing.assert_close(kl, reference_kl)
        grad_sparse, = torch.autograd.grad((nll + kl + grouped[:, 0]).sum(), delta)
        grad_dense, = torch.autograd.grad((reference_nll + reference_kl + reference_group[:, 0].log()).sum(), delta)
        torch.testing.assert_close(grad_sparse, grad_dense)


if __name__ == "__main__":
    unittest.main()
