"""A consumer can read a complete trajectory prefix between evaluations."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from atlas_runtime.traj_trace import TraceRecorder


class LiveTrajectoryTests(unittest.TestCase):
    def test_checkpoint_snapshots_and_final_receipt_share_wire_contract(self):
        measurement = {"nll": .25, "hit": 1.0, "per_chapter": [{"nll": .25, "hit": 1.0, "n_tokens": 1}],
                       "hit_bits": "1", "entropy_bits": [.5], "nll_per_position": [.25]}
        bindings = {"model_id": "specimen", "weight_hash": "base", "corpus_id": "text",
                    "stream_sha256": "stream", "probe_sha256": "probe", "vocab_size": 8,
                    "probe": {"corpus": {"train_chapters": 1, "holdout_chapters": 1},
                              "eval": {"n_tokens": 1, "per_chapter": [{"n_tokens": 1}],
                                       "baseline_nll": .25, "baseline_hit": 1.0}}}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "trace.json"
            recorder = TraceRecorder(str(path), bindings, train_chapters=1, holdout_chapters=1, vocab_size=8,
                                     method="specimen", steps=4, eval_every=2, seed=3, live=True)
            recorder.add(0, measurement, None)
            first = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(first["schema"], "atlas.traj_trace/1")
            self.assertEqual([row["step"] for row in first["steps"]], [0])
            recorder.add(2, measurement, .35)
            middle = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual([row["step"] for row in middle["steps"]], [0, 2])
            self.assertEqual(first["bindings"], middle["bindings"])
            self.assertIsNone(middle["run"]["best_step"])
            recorder.finish(2)
            final = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(final["steps"], middle["steps"])
            self.assertEqual(final["run"]["best_step"], 2)
