import unittest
from tempfile import TemporaryDirectory

import torch

from atlas_runtime.linear_equivalence import compare
from atlas_runtime.specimens.linear_model import ExactModel, read_definition
from external.executors import creative_counterfactual_operator as op


class SourceInterventionTests(unittest.TestCase):
    def test_withdrawal_reverses_plan_log_odds_if_effects_add(self):
        base = torch.tensor([[.5, .3, .2], [.2, .3, .5]], dtype=torch.float64).log()
        history = torch.tensor([[.2, 1.3, -.2], [.5, -1., .75]])
        plan = torch.tensor([[-.8, .15, .6], [.1, 1.2, -.4]])
        truth = (base + history).log_softmax(-1)
        result = op.withdraw_outline(base, base + plan + 3, base + history + plan - 5,
                                     family="odds", strength=1.0)
        torch.testing.assert_close(truth, result)

    def test_inactive_plan_and_zero_dose_do_not_change_parent(self):
        lp = torch.tensor([[.15, .05, .8]]).log()
        joint = torch.tensor([[.4, .5, .1]]).log()
        torch.testing.assert_close(op.withdraw_outline(lp, lp + 1, joint, family="bounded", strength=1.), joint)
        torch.testing.assert_close(op.withdraw_outline(lp, joint, joint, family="odds", strength=0.), joint)

    def test_bounded_change_protects_support_and_limits_log_odds(self):
        log0 = torch.tensor([[45., -50., 3.], [2., 21., 20.]]).log_softmax(-1)
        joint = torch.tensor([[1., -2., .5], [-2., 0., .7]]).log_softmax(-1)
        q = op.withdraw_outline(log0, log0.flip(-1), joint, family="bounded", strength=.5)
        torch.testing.assert_close(q.exp().sum(-1), torch.ones(2))
        shift = q - joint
        self.assertTrue(torch.isfinite(q).all())
        self.assertTrue(((shift.amax(-1) - shift.amin(-1)) <= 2.00001).all())

    def test_absent_corner_is_not_identified_by_three_observations(self):
        observed = {"00": 2, "01": 5, "11": 9}
        for hidden in (4, 8):
            table = dict(observed, **{"10": hidden})
            values = op.factorial(table)
            self.assertEqual(values["history_given_outline"] - values["history_without_outline"],
                             values["interaction"])
            self.assertEqual(values["outline_given_history"], 9 - hidden)
        self.assertEqual(op.factorial(dict(observed, **{"10": 4}))["interaction"], 2)
        self.assertEqual(op.factorial(dict(observed, **{"10": 8}))["interaction"], -2)

    def test_reload_substitutes_keep_three_cells_and_disagree_on_one_withdrawal(self):
        known = {"00": {"v": 2}, "01": {"v": 5}, "11": {"v": 9}}
        with TemporaryDirectory() as tmp:
            models = []
            for hidden in (4, 8):
                path = op.save_source_model(tmp, dict(known, **{"10": {"v": hidden}}),
                                            {"predicted_cell": "10"})
                models.append(ExactModel(read_definition({"path": path})))
            for word in ([], ["hide_history"], ["hide_history", "hide_outline"]):
                self.assertEqual(models[0].forward("joint", word), models[1].forward("joint", word))
            result = compare(*models)
            self.assertEqual(result["witness"]["word"], ["hide_outline"])
            self.assertEqual(result["witness"]["left"]["v"], 4)
            self.assertEqual(result["witness"]["right"]["v"], 8)

    def test_mismatched_support_and_invalid_dose_are_explicit(self):
        logits = torch.tensor([0., 1.])
        for invalid in (torch.zeros(3), torch.tensor([0., -torch.inf])):
            with self.assertRaises(ValueError):
                op.withdraw_outline(invalid, logits, logits, family="odds", strength=.25)
        with self.assertRaises(ValueError):
            op.withdraw_outline(logits, logits, logits, family="odds", strength=-.25)
