import copy
import unittest
from types import SimpleNamespace

import torch

from atlas_runtime.cooperative_lineage import digest
from atlas_runtime.cooperative_patch import export_patch, next_chain, restore_patch
from atlas_runtime.cooperative_regions import Replacement, resolve_rectangles
from atlas_runtime.model_identity import state_sha256
from atlas_runtime.parameter_edit import _digest


class CooperativePatchTest(unittest.TestCase):
    def setUp(self):
        model = torch.nn.Sequential(torch.nn.Linear(4, 3, bias=False))
        identity = state_sha256(model, 3)
        self.live = SimpleNamespace(
            model=model,
            base_model_digest=identity,
            weight_chain=identity,
            weight_digest_kind="torch_state_sha256",
            finished=False,
            revision=0,
            position=1,
            _past=object(),
            _cooperative_pending=object(),
        )
        self.old = model[0].weight.detach().clone()
        self.descriptor = {"id": "r", "parameter": "0.weight", "rows": [1, 3], "cols": [0, 2]}
        region = resolve_rectangles(model, [self.descriptor], 4)["r"]
        after = (region.view.detach() + 0.25).contiguous()
        edit = Replacement(region, _digest(region.view), after, _digest(after))
        self.patch = export_patch(
            self.live, digest("test-proposal"), [edit], next_chain(identity, [edit.receipt()])
        )

    def test_restore_changes_only_the_proved_bytes_and_is_not_repeatable(self):
        out = restore_patch(self.live, self.patch, 16)
        expected = self.old.clone()
        expected[1:3, :2] += 0.25
        self.assertTrue(torch.equal(self.live.model[0].weight, expected))
        self.assertEqual(out["restored_patch"], self.patch["id"])
        self.assertEqual(self.live.weight_chain, self.patch["child_chain"])
        self.assertEqual((self.live.revision, self.live.position), (1, 1))
        self.assertIsNone(self.live._past)
        with self.assertRaises(ValueError):
            restore_patch(self.live, self.patch, 16)

    def test_budget_body_and_current_storage_rejections_do_not_advance_the_model(self):
        bad = copy.deepcopy(self.patch)
        bad["blocks"][0]["data"] = (
            "A" + bad["blocks"][0]["data"][1:]
            if not bad["blocks"][0]["data"].startswith("A")
            else "B" + bad["blocks"][0]["data"][1:]
        )
        for patch, limit in ((bad, 16), (self.patch, 15)):
            with self.assertRaises(ValueError):
                restore_patch(self.live, patch, limit)
            self.assertTrue(torch.equal(self.live.model[0].weight, self.old))
        with torch.no_grad():
            self.live.model[0].weight[1, 0].add_(1)
        with self.assertRaises(ValueError):
            restore_patch(self.live, self.patch, 16)
        self.assertEqual(self.live.revision, 0)
        self.assertIsNotNone(self.live._past)
