"""The fictional Foundry producer exposes its declared certificate workflow."""
from __future__ import annotations

import os
import subprocess
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SCRIPT = os.path.join(ROOT, "external", "producers", "foundry_fictional.py")


class FoundryFictionalCliTest(unittest.TestCase):
    def run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        return subprocess.run(
            [sys.executable, SCRIPT, *args],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

    def test_substitute_command_is_registered_with_declared_inputs(self):
        result = self.run_cli("substitute", "--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--pairs", result.stdout)
        self.assertIn("--twins", result.stdout)
        self.assertIn("--atlas", result.stdout)
        self.assertIn("--work", result.stdout)
        self.assertIn("--out", result.stdout)

    def test_substitute_requires_pairs_and_output_without_running_atlas(self):
        result = self.run_cli("substitute")
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("--pairs", result.stderr)
        self.assertIn("--out", result.stderr)


if __name__ == "__main__":
    unittest.main()
