import json
import os
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import pr_review
from pr_backend import compare, run_profiles


class ReviewPlanTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        root_patch = patch.object(pr_review, "ROOT", self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        self.git("init", "-q")
        (self.root / "crates").mkdir()
        (self.root / "crates" / "lib.rs").write_text("pub fn ok() {}\n", encoding="utf-8")
        (self.root / "atlas_runtime").mkdir()
        (self.root / "atlas_runtime" / "runtime.py").write_text("x = 1\n", encoding="utf-8")
        (self.root / "README.md").write_text("# Atlas\n", encoding="utf-8")
        self.git("add", ".")
        self.git("commit", "-qm", "baseline")

    def git(self, *args):
        subprocess.run(
            ["git", "-c", "user.email=test@example.invalid", "-c", "user.name=Atlas Test",
             "-c", "commit.gpgsign=false", *args],
            cwd=self.root, check=True, capture_output=True,
        )

    def test_smart_routing_for_docs_python_and_native(self):
        (self.root / "README.md").write_text("# New Atlas\n", encoding="utf-8")
        self.git("add", "README.md")
        report = pr_review.review_plan("HEAD")
        self.assertTrue(report["dirty"])
        self.assertEqual(report["changed_paths"], ["README.md"])
        self.assertEqual([check["id"] for check in report["checks"]], ["documentation", "portability_hygiene"])

        (self.root / "atlas_runtime" / "runtime.py").write_text("x = 2\n", encoding="utf-8")
        report = pr_review.review_plan("HEAD")
        ids = [check["id"] for check in report["checks"]]
        self.assertIn("python_discipline", ids)
        self.assertNotIn("native_tests", ids)

        self.git("mv", "crates/lib.rs", "crates/core.rs")
        report = pr_review.review_plan("HEAD")
        self.assertIn("native_tests", [check["id"] for check in report["checks"]])

    def test_untracked_source_and_missing_build(self):
        (self.root / "crates" / "new_mod.rs").write_text("pub fn v() {}\n", encoding="utf-8")
        report = pr_review.review_plan("HEAD")
        self.assertEqual(report["changed_paths"], ["crates/new_mod.rs"])
        with patch.object(pr_review, "review_python", return_value={"unittest_modules": 1}), patch.object(
            pr_review, "run_command", side_effect=OSError("build tool missing")
        ) as run:
            pr_review.run_review(report, Namespace(static_only=False, binutils=None, test_profile="core"), self.root)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(
            {check["id"]: check["status"] for check in report["checks"]},
            {
                "documentation": "passed",
                "portability_hygiene": "passed",
                "python_discipline": "passed",
                "native_tests": "failed",
                "generated_contract": "not_run",
                "backend_profiles": "not_run",
            },
        )

    def test_documentation_rejects_non_portable_workspace_links(self):
        (self.root / ".gitignore").write_text("work/\n", encoding="utf-8")
        (self.root / "work").mkdir()
        (self.root / "work" / "report.json").write_text("{}", encoding="utf-8")
        (self.root / "README.md").write_text("[local](work/report.json)", encoding="utf-8")
        with self.assertRaises(ValueError):
            pr_review.review_docs()

    def test_portability_hygiene_rejects_local_paths_and_forbidden_tracked_dirs(self):
        (self.root / "README.md").write_text("see D:\\Users\\dev\\secret\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            pr_review.review_portability_hygiene(["README.md"])

        (self.root / "README.md").write_text("# Clean\n", encoding="utf-8")
        (self.root / "work").mkdir()
        (self.root / "work" / "leak.txt").write_text("bad\n", encoding="utf-8")
        self.git("add", "work/leak.txt")
        with self.assertRaises(ValueError):
            pr_review.review_portability_hygiene(["README.md"])

    def test_relative_toolchain_is_resolved_from_callers_directory(self):
        expected = Path("toolchains/windows-gnu/bin").resolve()
        args = ["pr_review.py", "--static-only", "--binutils", "toolchains/windows-gnu/bin"]
        with patch.object(sys, "argv", args), patch.object(pr_review, "run_review") as run, redirect_stdout(StringIO()):
            self.assertEqual(pr_review.main(), 0)
        self.assertEqual(run.call_args.args[1].binutils, expected)

    def test_explicit_full_check_runs_all_checks_on_unchanged_checkout(self):
        args = ["pr_review.py", "--plan", "--full-check", "--test-profile", "full"]
        output = StringIO()
        with patch.object(sys, "argv", args), redirect_stdout(output):
            self.assertEqual(pr_review.main(), 0)
        report = json.loads(output.getvalue())
        self.assertEqual(report["changed_paths"], [])
        self.assertEqual(report["native_test_profile"], "full")
        self.assertEqual(
            [check["id"] for check in report["checks"]],
            ["documentation", "portability_hygiene", "python_discipline", "native_tests", "generated_contract", "backend_profiles"],
        )


class BackendProfileTests(unittest.TestCase):
    def test_exact_nested_json_distinguishes_missing_flags_and_numbers(self):
        result = compare({"state": {"available": 0}}, {"pointer": "/state", "equals": {"available": False}})
        self.assertEqual(result["status"], "failed")

    def test_external_paths_devices_and_reference_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary).resolve()
            request = directory / "experiment request.json"
            request.write_text("{}", encoding="utf-8")
            profile = directory / "caller.json"
            profile.write_text(json.dumps({
                "cwd": "experiment",
                "registry": "my registry",
                "cases": [
                    {"id": "external", "entrypoint": "backend", "backend": "user-engine",
                     "request": request.name, "expect": [{"pointer": "/value", "equals": 2, "abs_tol": 0.01}]},
                    {"id": "worker", "entrypoint": "worker", "device": "caller-device:2",
                     "request": request.name, "expect": [{"pointer": "/done/device", "equals": "caller-device:2"}]},
                    {"id": "fallback", "entrypoint": "worker", "device": "caller-device:2",
                     "request": request.name, "expect": [{"pointer": "/done/dtype", "equals": "float32"}]},
                ],
            }), encoding="utf-8")
            frames = '{"done":{"device":"caller-device:2"}}\n'
            with patch("pr_review.run_command", side_effect=['{"status":"ok","value":2.004}', frames, frames]) as run:
                result = run_profiles("atlas", [profile, directory / "missing.json"],
                                      {"ATLAS_DEVICE": "user-device:3"}, directory, run)
            backend_call, worker_call, _ = run.call_args_list
            self.assertEqual(backend_call.args[0][-4:], ["--dir", directory / "my registry", "--backend", "user-engine"])
            self.assertEqual(backend_call.args[1]["ATLAS_DEVICE"], "user-device:3")
            self.assertEqual(worker_call.args[0][-2:], ["--device", "caller-device:2"])
            self.assertEqual(worker_call.kwargs["cwd"], directory / "experiment")
            self.assertEqual([case["status"] for case in result["cases"]], ["passed", "passed", "failed", "failed"])
            self.assertEqual(result["cases"][2]["expectations"][0]["status"], "missing")
            self.assertEqual(Path(result["cases"][1]["evidence"]).read_text(encoding="utf-8"), frames)

    def test_live_portable_backend_profile_when_atlas_bin_supplied(self):
        binary = os.environ.get("ATLAS_BIN")
        if not binary or not Path(binary).is_file():
            self.skipTest("requires ATLAS_BIN for live backend profile check")
        repo_root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as temporary:
            evidence_dir = Path(temporary)
            env = dict(os.environ, ATLAS_ROOT=str(repo_root), ATLAS_WORK=str(evidence_dir),
                       ATLAS_STORE=str(evidence_dir / "store"), PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
            result = run_profiles(
                Path(binary),
                [repo_root / "fixtures" / "pr_review" / "portable.json"],
                env,
                evidence_dir,
                lambda cmd, cmd_env, capture=False, cwd=repo_root: pr_review.run_command(
                    cmd, cmd_env, capture=capture, cwd=cwd
                ),
            )
            self.assertEqual([row["status"] for row in result["cases"]], ["passed", "passed", "passed"])
