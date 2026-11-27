"""Independent checks on the response measure, real native formulas and child feedback."""

import os
from pathlib import Path
import unittest

import numpy as np
from atlas_runtime.cooperative_lineage import digest
from atlas_runtime.loop_audit import paired_summary
from atlas_runtime.loop_benchmark import check_cases, score
from atlas_runtime.loop_policy import calculators, features, fit_policy


class BenchmarkTest(unittest.TestCase):
    def test_final_answer_and_tool_presence(self):
        case = {"measure": "number", "answers": ["1234"]}
        self.assertTrue(score(case, "1,234.00", True))
        self.assertFalse(score(case, "Answer A, maybe 1234", True))
        self.assertFalse(score(case, "1234", False))
        case = {"measure": "tool_presence", "tools": [{"name": "lookup"}], "answers": ["call"]}
        call = "<tool_call>\n<function=lookup>\n<parameter=city>X</parameter>\n</function>\n</tool_call>"
        self.assertTrue(score(case, call, True))
        self.assertFalse(score(case, call.replace("lookup", "foreign"), True))
        self.assertFalse(score(case, call[:-4], True))
        case["answers"] = ["no_call"]
        self.assertTrue(score(case, "Please provide the city.", True))
        self.assertFalse(score(case, call, True))

    def test_eligibility_and_paired_denominator(self):
        c = {
            "id": "a",
            "split": "fit",
            "prompt": "p",
            "answers": ["8"],
            "source": "s",
            "max_tokens": 4,
            "measure": "number",
        }
        with self.assertRaises(ValueError):
            check_cases([c, {**c, "id": "b", "split": "audit"}])
        rows = []
        for correct, parent in [(True, False), (False, True), (True, False)]:
            rows.append(
                {
                    "outputs": {
                        "a": {"correct": correct, "ended": True, "seconds": 1.0},
                        "b": {"correct": parent, "ended": True, "seconds": 2.0},
                    }
                }
            )
        q = paired_summary(rows, "a", "b")
        self.assertEqual((q["new_correct"], q["new_failures"], q["reference_correct"]), (2, 1, 1))
        self.assertEqual(q["end_to_end_speed_ratio"], 2.0)
        self.assertEqual(q["exact_paired_p"], 1.0)

    @unittest.skipUnless(Path(os.getenv("ATLAS_BIN", "missing")).is_file(), "requires native Atlas")
    def test_formula_executed_and_feedback_changes_readout(self):
        formula = {
            "name": "observed_span",
            "source": "formula observed_span<u>(x: u[,]) -> u = max(eigvalsh(x)) - min(eigvalsh(x))",
            "body_digest": "fixture",
        }
        with calculators() as calc:
            x = features(calc, np.diag([-2.0, 1.0, 2.0, 4.0]), 10, [formula])
        self.assertAlmostEqual(x[-1], 6.0)
        rows = []
        for i in range(12):
            length = [4, 7, 32, 42][i % 4] + i // 4
            matrix = np.diag([1.0, -0.25, i / 30, 1.0]).tolist()
            rows.append(
                {
                    "id": str(i),
                    "group": "quantity",
                    "source": "fixture",
                    "prompt_digest": digest(i),
                    "split": "fit" if i < 8 else "validation",
                    "prompt_length": length,
                    "arms": {
                        str(n): {
                            "correct": (n == 1) == (i % 4 < 2),
                            "matrix": matrix,
                            "tokens": [1, 2],
                        }
                        for n in (1, 2)
                    },
                }
            )
        observation = {
            "schema": "atlas.loop_capture/1",
            "identity": {"fixture": True},
            "counts": [1, 2],
            "rows": rows,
            "cases_digest": digest(rows),
        }
        jump = {
            "schema": "atlas.rsi_jump/1",
            "new_programs": [formula["name"]],
            "jump_digest": "fixture",
            "discovery": {"discovered": [formula]},
        }
        result = fit_policy(observation, jump, 8, 0.65)
        self.assertEqual(result["expanded"]["formula_names"], ["observed_span"])
        accepted = [
            r for r in result["expanded"]["rounds"] if r.get("status") == "consistent_with_forecast"
        ]
        self.assertGreaterEqual(len(accepted), 2)
        self.assertEqual(accepted[1]["parent"], accepted[0]["child"])
        self.assertTrue(all(r["parent"] != r["child"] and r["feedback"] for r in accepted))
        rows[0]["split"] = "audit"
        with self.assertRaisesRegex(ValueError, "validation"):
            fit_policy(observation, jump, 8, 0.65)
