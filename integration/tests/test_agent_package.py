"""Relocatable Agent package tests; no model, GPU, or third-party Python package is required."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import venv

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "package_atlas.py"
ATLAS = Path(os.environ.get("ATLAS_BIN") or (
    ROOT / "target" / "debug" / ("atlas.exe" if os.name == "nt" else "atlas")
))


def run(command: list[str], cwd: Path, env: dict[str, str] | None = None,
        timeout: int = 90) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


class PythonWheelLayoutTest(unittest.TestCase):
    @unittest.skipIf(sys.version_info < (3, 11), "stdlib TOML parser requires Python 3.11")
    def test_developer_wheel_declares_runtime_packages_and_their_json_assets(self) -> None:
        import tomllib

        base = ROOT / "atlas_runtime"
        project = tomllib.loads((base / "pyproject.toml").read_text(encoding="utf-8"))
        setuptools = project["tool"]["setuptools"]
        expected = set()
        for init in base.rglob("__init__.py"):
            names = init.parent.relative_to(base).parts
            if not {"work", "build", "tests", "fixtures"}.intersection(names):
                expected.add(".".join(("atlas_runtime", *names)))
        self.assertEqual(set(setuptools["packages"]), expected)
        included = set()
        for package, patterns in setuptools["package-data"].items():
            directory = base.joinpath(*package.split(".")[1:])
            for pattern in patterns:
                included.update(directory.glob(pattern))
        assets = {file for file in base.rglob("*.json")
                  if not {"work", "build", "tests", ".pytest_cache"}.intersection(file.relative_to(base).parts)}
        self.assertFalse(assets - included, assets - included)


@unittest.skipUnless(os.name == "nt", "Windows redistributable")
class WindowsCrtTest(unittest.TestCase):
    def test_installing_redist_replaces_the_staged_hardlink_only(self) -> None:
        sys.path.insert(0, str(SCRIPT.parent))
        try:
            from package_python_runtime import copy_windows_crt
        finally:
            sys.path.pop(0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            redist, bundled = root / "redist", root / "bundle"
            redist.mkdir()
            bundled.mkdir()
            original = root / "original.dll"
            original.write_bytes(b"original interpreter runtime")
            os.link(original, bundled / "vcruntime140.dll")
            with self.assertRaisesRegex(ValueError, "missing"):
                copy_windows_crt(redist, bundled)
            for name in ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
                (redist / name).write_bytes(b"selected redistributable")
            (redist / "msvcp140d.dll").write_bytes(b"developer debug runtime")
            files = copy_windows_crt(redist, bundled)
            self.assertEqual(len(files), 3)
            self.assertFalse((bundled / "msvcp140d.dll").exists())
            self.assertEqual((bundled / "vcruntime140.dll").read_bytes(), b"selected redistributable")
            self.assertEqual(original.read_bytes(), b"original interpreter runtime")


@unittest.skipUnless(ATLAS.is_file(), "build atlas before testing its package")
class AgentPackageTest(unittest.TestCase):
    def test_worker_honors_selected_checkout_and_reports_invalid_override(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atlas-source-routing-") as temporary:
            root = Path(temporary)
            selected, foreign = root / "selected", root / "caller"
            for directory in [selected, foreign]:
                (directory / "python").mkdir(parents=True)
                (directory / "python" / "atlas_worker.py").write_text("", encoding="utf-8")
            env = {key: value for key, value in os.environ.items() if not key.startswith("ATLAS_")}
            env["ATLAS_ROOT"] = str(selected)
            command = [str(ATLAS), "agent", "environment", "--json"]
            output = run(command, foreign, env)
            self.assertEqual(output.returncode, 0, output.stderr)
            selected_worker = selected / "python" / "atlas_worker.py"
            self.assertEqual(Path(json.loads(output.stdout)["worker_entry"]).resolve(), selected_worker)
            missing = root / "missing-worker.py"
            env["ATLAS_WORKER"] = str(missing)
            output = run(command, foreign, env)
            runtime = json.loads(output.stdout)["runtime"]["worker"]
            self.assertFalse(runtime["available"])
            self.assertIn(str(missing), runtime["error"])
            del env["ATLAS_WORKER"]
            env["ATLAS_ROOT"] = str(root / "missing-checkout")
            output = run(command, foreign, env)
            self.assertFalse(json.loads(output.stdout)["runtime"]["worker"]["available"])

            # An unrelated runtime beside the executable cannot mask the selected source tree.
            host = root / "host"
            misleading = host / "runtime" / "python" / "atlas_worker.py"
            misleading.parent.mkdir(parents=True)
            misleading.touch()
            binary = host / ATLAS.name
            try:
                os.link(ATLAS, binary)
            except OSError:
                shutil.copy2(ATLAS, binary)
            env["ATLAS_ROOT"] = str(selected)
            command[0] = str(binary)
            output = run(command, foreign, env)
            self.assertEqual(Path(json.loads(output.stdout)["worker_entry"]), selected_worker)

            # An actual package with missing files reports its own fault, even beside a checkout.
            (host / "package.json").write_text('{"format":"atlas-agent-package"}', encoding="utf-8")
            output = run(command, foreign, env)
            runtime = json.loads(output.stdout)["runtime"]["worker"]
            self.assertFalse(runtime["available"])
            self.assertIn("__init__.py", runtime["error"])

    def test_source_interpreter_is_selected_only_from_the_active_workspace(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atlas-interpreter-routing-") as temporary:
            root = Path(temporary)
            selected, caller = root / "selected", root / "caller"
            relative = Path(".venv") / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            for directory in (selected, caller):
                candidate = directory / relative
                candidate.parent.mkdir(parents=True)
                candidate.touch()
            env = {key: value for key, value in os.environ.items() if not key.startswith("ATLAS_")}
            env["ATLAS_ROOT"] = str(selected)
            command = [str(ATLAS), "agent", "environment", "--json"]
            result = run(command, caller, env)
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads(result.stdout)
            self.assertEqual(manifest["runtime"]["python"]["source"], "workspace")
            self.assertEqual(Path(manifest["python_command"]), selected / relative)
            (selected / relative).unlink()
            result = run(command, caller, env)
            self.assertEqual(json.loads(result.stdout)["runtime"]["python"]["source"], "path")

    def test_python_commands_import_the_selected_runtime_and_keep_its_atlas_callback(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atlas-command-routing-") as temporary:
            root = Path(temporary)
            selected, caller = root / "source", root / "caller"
            module = selected / "atlas_runtime"
            module.mkdir(parents=True)
            caller.mkdir()
            (module / "__init__.py").touch()
            (selected / "scripts").mkdir()
            (selected / "discipline").mkdir()
            (selected / "discipline" / "rules.json").write_text("[]", encoding="utf-8")
            (module / "tool_entry.py").write_text(
                'import os\ndef run(name, argv):\n print(os.environ["ATLAS_BIN"])\n return 0\n',
                encoding="utf-8",
            )
            (module / "discipline.py").write_text(
                'def run():\n return {"ok": True, "origin": "selected"}\n', encoding="utf-8")
            (module / "ir_guard.py").write_text(
                'def check_document(doc):\n return {"status": "spec", "id": doc["id"]}\n',
                encoding="utf-8",
            )
            (caller / "document.json").write_text('{"id":"caller input"}', encoding="utf-8")
            env = dict(os.environ, ATLAS_ROOT=str(selected), ATLAS_PYTHON=sys.executable,
                       ATLAS_BIN="wrong-callback")
            result = run([str(ATLAS), "tool", "routing_test"], caller, env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(Path(result.stdout.strip()).resolve(), ATLAS.resolve())
            result = run([str(ATLAS), "discipline", "--json"], caller, env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["result"]["origin"], "selected")
            result = run([str(ATLAS), "ir", "check", "document.json", "--json"], caller, env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["result"]["id"], "caller input")

    def test_relocated_package_uses_packaged_worker_and_python(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atlas-package-") as temporary:
            root = Path(temporary)
            output = root / "bundle"
            built = run([
                sys.executable,
                str(SCRIPT),
                "--atlas-bin",
                str(ATLAS),
                "--headless",
                "--out",
                str(output),
                "--link",
                "--python-home",
                sys.base_prefix,
            ], root, timeout=300)  # Cross-volume installations copy the entire Python standard library.
            self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
            atlas = output / ATLAS.name
            self.assertTrue((output / "runtime" / "python" / "atlas_worker.py").is_file())
            self.assertTrue((output / "runtime" / "atlas_runtime" / "data" / "worker_protocol.json").is_file())
            self.assertTrue((output / "runtime" / "ir" / "ir_docs_by_probe.json").is_file())
            self.assertTrue((output / "runtime" / "schemas" / "atlas.component_index.schema.json").is_file())
            self.assertFalse((output / "external").exists())
            self.assertFalse((output / "runtime/patterns/fixtures").exists())
            for guide in ("README.md", "ATLAS.md", "PROTOCOL.md", "AGENTS.md",
                          "LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md",
                          "docs/AGENT_ENVIRONMENT.md", "docs/COOPERATIVE_EDITING.md", "docs/SPECIMEN_LAB.md",
                          "docs/INTERPRETABILITY.md", "docs/RESEARCH_CAPABILITIES.md", "docs/PR_REVIEW.md",
                          "examples/autonomous_models.py", "fixtures/specimen_lab/evidence/active-model-study.json",
                          "examples/compose-onnx.json", "examples/architecture_studies.py",
                          "examples/study_architecture_surfaces.py", "examples/study_mtp_probabilities.py",
                          "fixtures/specimen_lab/evidence/architecture-surfaces.json",
                          "fixtures/quickstart/card.json", "fixtures/quickstart/evidence.json",
                          "examples/cooperative_edit.py", "examples/cooperative-tinystories.json"):
                self.assertEqual((output / guide).read_bytes(), (ROOT / guide).read_bytes())
            self.assertTrue((output / "runtime" / "requirements.txt").is_file())
            self.assertTrue((output / "runtime" / "pyproject.toml").is_file())
            self.assertTrue((output / "runtime" / "README.md").is_file())
            self.assertTrue((output / "integrations" / "skills" / "atlas-research" / "SKILL.md").is_file())
            self.assertTrue((output / "integrations" / "skills" / "atlas-narrate" / "SKILL.md").is_file())
            self.assertTrue((output / "integrations" / "mcp" / "atlas.json").is_file())
            self.assertTrue((output / "scripts" / "install_agent_skills.py").is_file())
            readme = (output / "README.md").read_text(encoding="utf-8")
            for target in re.findall(r"\]\(([^)#]+)", readme):
                if target.startswith(("http://", "https://", "mailto:")):
                    continue
                self.assertTrue((output / target).exists(), f"package README link missing: {target}")
            for module in ("cooperative_edit", "cooperative_patch", "cooperative_vjp", "model_identity"):
                self.assertTrue((output / "runtime/atlas_runtime" / (module + ".py")).is_file())
            package = json.loads((output / "package.json").read_text(encoding="utf-8"))
            version = run([str(ATLAS), "--version"], root)
            self.assertEqual(version.returncode, 0, version.stderr)
            self.assertEqual(package["atlas_version"], version.stdout.strip())
            self.assertIsNone(package["desktop_entry"])
            self.assertEqual(package["model_profile"], "core")
            self.assertFalse(package["direct_python_imports"]["torch"]["bundled"])
            self.assertNotIn("external", package["direct_python_imports"])
            self.assertFalse(list(output.rglob("*.grad.bin")))
            self.assertFalse(list(output.rglob("*.pyc")))
            self.assertFalse((output / "runtime" / "atlas_runtime" / "tests").exists())
            self.assertFalse((output / "runtime" / "atlas_runtime" / "fixtures").exists())
            self.assertFalse((output / "runtime" / "atlas_runtime" / "work").exists())
            self.assertFalse((output / "runtime" / "atlas_runtime" / "pyproject.toml").exists())

            empty = root / "empty"
            empty.mkdir()
            env = {
                key: value
                for key, value in os.environ.items()
                if not key.startswith("ATLAS_") and not key.startswith("PYTHON")
            }
            env["PATH"] = ""
            environment = run([
                str(atlas),
                "agent",
                "environment",
                "--json",
                "--root",
                str(root / "tasks"),
            ], empty, env)
            self.assertEqual(environment.returncode, 0, environment.stdout + environment.stderr)
            manifest = json.loads(environment.stdout)
            self.assertEqual(manifest["runtime"]["worker"]["source"], "packaged")
            self.assertEqual(manifest["runtime"]["python"]["source"], "packaged")
            self.assertEqual(manifest["runtime"]["python"]["packaged"], True)
            if os.name == "nt":
                portable = run([str(atlas), "agent", "environment", "--json"], empty, env)
                self.assertEqual(portable.returncode, 0, portable.stderr)
                self.assertEqual(Path(json.loads(portable.stdout)["task_root"]), output / "work" / "agent")

            manifests = run([str(atlas), "backend", "list", "--json"], empty, env)
            self.assertEqual(manifests.returncode, 0, manifests.stderr)
            self.assertEqual(
                {item["manifest"]["id"] for item in json.loads(manifests.stdout)},
                {json.loads(path.read_bytes())["id"] for path in (ROOT / "backends").glob("*.json")},
            )
            # A relative input path belongs to the caller; the interpreter and
            # Worker named by the bundled transport both belong to this package.
            (empty / "corpus.txt").write_text("first\nsecond\n", encoding="utf-8")
            request = {
                "schema": "atlas.backend_request/1", "backend": "python-file",
                "quantity": "corpus.line_count", "pathway": "file", "unit": "count",
                "model": {"id": "lines"},
                "corpus": {"id": "two", "format": "text_utf8", "uri": "corpus.txt"},
            }
            measured = run([str(atlas), "backend", "run", "--request", json.dumps(request)], empty, env)
            self.assertEqual(measured.returncode, 0, measured.stdout + measured.stderr)
            result = json.loads(measured.stdout)
            self.assertEqual(result["status"], "ok", result)
            self.assertEqual(result["value"], 2)
            self.assertEqual(Path(result["provenance"]["command"][1]),
                             output / "runtime" / "python" / "atlas_worker.py")

            python = output / "runtime/python-home" / ("python.exe" if os.name == "nt" else "bin/python")
            module_check = (
                "import json,sys;sys.path[:0]=sys.argv[1:];"
                "from atlas_runtime import paths,space_declaration;"
                "import worker_op_foundry_specimen;"
                "print(json.dumps([space_declaration.role_status('attention-like')['status'],"
                "str(paths.project_root()),[str(p) for p in paths.data_roots()]]))"
            )
            checked = run([str(python), "-I", "-c", module_check, str(output / "runtime"),
                           str(output / "runtime/python")], empty, dict(env, ATLAS_ROOT=str(ROOT)))
            self.assertEqual(checked.returncode, 0, checked.stderr)
            self.assertEqual(json.loads(checked.stdout), ["pattern_declared", str(output / "runtime"),
                                                          [str(output / "runtime")]])

            guarded = run([str(atlas), "ir", "guard", "--json"], empty, env)
            self.assertEqual(guarded.returncode, 0, guarded.stdout + guarded.stderr)
            self.assertTrue(json.loads(guarded.stdout)["result"]["documents"])
            self.assertEqual(Path(json.loads(guarded.stdout)["result"]["root"]), output / "runtime" / "ir")
            (empty / "readings.json").write_text(json.dumps({
                "readings": {"x": [1.0, 2.0, 3.0, 4.0]}, "folds": ["mean"],
            }), encoding="utf-8")
            derived = run([str(atlas), "ir", "derive", "--input", "readings.json", "--json"], empty, env)
            self.assertEqual(derived.returncode, 0, derived.stdout + derived.stderr)
            self.assertEqual(json.loads(derived.stdout)["result"]["mean"]["value"], 2.5)
            for command, resource in [(["discipline"], "discipline"), (["tool", "py_standard_gate"], "scripts")]:
                refused = run([str(atlas), *command], empty, env)
                self.assertNotEqual(refused.returncode, 0)
                self.assertIn(resource, refused.stderr)
                self.assertIn("源码", refused.stderr)
            self.assertEqual(manifest["parameter_programming"]["budget_unit"], "step_attempt")

            def readout(values):
                return {
                    "kind": "inline",
                    "value": {
                        "schema": "atlas.explore_readout/1",
                        "value": {
                            "key": "package", "kind": "vector", "unit": "count",
                            "shape": [2], "values": values,
                            "caliber": {
                                "estimator": "test", "rowset": "package", "n": 1,
                                "aggregation": "mean", "scope": "package", "extra": {},
                            },
                        },
                    },
                }

            program = root / "program.json"
            program.write_text(json.dumps({
                "schema": "atlas.agent_task_request/1",
                "id": "package:program",
                "goal": "Run without the source tree",
                "budget": 2,
                "steps": [
                    {"id": "delta", "kind": "invoke", "invocation": {
                        "operation": "explore.delta",
                        "inputs": {"a": readout([1.0, 2.0]), "b": readout([3.0, 5.0])},
                    }},
                    {"id": "sign", "kind": "invoke", "invocation": {
                        "operation": "explore.sign",
                        "inputs": {"delta": {
                            "kind": "step", "step": "delta", "pointer": "",
                            "schema": "atlas.explore_delta/1",
                        }},
                    }},
                ],
            }), encoding="utf-8")
            task_root = root / "parameter-tasks"
            validated = run([
                str(atlas), "agent", "--root", str(task_root), "validate", str(program), "--json",
            ], empty, env)
            self.assertEqual(validated.returncode, 0, validated.stdout + validated.stderr)
            self.assertEqual(json.loads(validated.stdout)["valid"], True)
            created = run([
                str(atlas), "agent", "--root", str(task_root), "create", str(program), "--json",
            ], empty, env)
            self.assertEqual(created.returncode, 0, created.stdout + created.stderr)
            completed = run([
                str(atlas), "agent", "--root", str(task_root), "run", "package:program", "--json",
            ], empty, env)
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            self.assertEqual(json.loads(completed.stdout)["status"], "completed")
            result = run([
                str(atlas), "agent", "--root", str(task_root), "result", "package:program", "sign",
            ], empty, env)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(json.loads(result.stdout)["output"]["value"]["n_positions"], 2)

            ping = run([
                str(atlas),
                "worker",
                "--request",
                json.dumps({"id": "package-ping", "op": "ping", "request": {}}),
            ], empty, env)
            self.assertEqual(ping.returncode, 0, ping.stdout + ping.stderr)
            self.assertIn('"done"', ping.stdout)
            self.assertNotIn("Traceback", ping.stdout + ping.stderr)

            listed = run([str(atlas), "model", "--list"], empty, env)
            self.assertEqual(listed.returncode, 0, listed.stdout + listed.stderr)
            self.assertIn('"done"', listed.stdout)

    def test_packager_refuses_to_overwrite_an_existing_directory(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atlas-package-existing-") as temporary:
            output = Path(temporary) / "existing"
            output.mkdir()
            sentinel = output / "keep.txt"
            sentinel.write_text("keep", encoding="utf-8")
            result = run([
                sys.executable,
                str(SCRIPT),
                "--atlas-bin",
                str(ATLAS),
                "--out",
                str(output),
            ], Path(temporary))
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")

    def test_bundle_uses_the_selected_venv_site_and_survives_relocation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atlas-package-venv-") as tmp:
            root = Path(tmp)
            selected = root / "original"
            venv.EnvBuilder(with_pip=False).create(selected)
            binary = selected / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            site = Path(run([str(binary), "-I", "-c",
                             "import sysconfig;print(sysconfig.get_path('purelib'))"], root).stdout.strip())
            (site / "atlas_packaging_test_module.py").write_text("answer = 17\n", encoding="utf-8")
            nested = site / "_atlas_site_1"
            dist = nested / "atlas_example_dependencies-1.2.dist-info"
            dist.mkdir(parents=True)
            (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: atlas-example-dependencies\nVersion: 1.2\n",
                                           encoding="utf-8")
            (nested / "inherited_marker.py").write_text("answer = 5\n", encoding="utf-8")
            (site / "zz_inherited.pth").write_text(
                "import os, site, sysconfig; site.addsitedir(os.path.join(sysconfig.get_path('purelib'), '_atlas_site_1'))\n",
                encoding="utf-8")
            built = run([sys.executable, str(SCRIPT), "--atlas-bin", str(ATLAS), "--headless", "--link",
                         "--python-home", str(selected), "--with-site-packages", "--out", str(root / "stage")], root)
            self.assertEqual(built.returncode, 0, built.stderr)
            package = root / "relocated"
            (root / "stage").rename(package)
            selected.rename(root / "unused-source")
            target = package / "runtime/python-home"
            python = target / ("python.exe" if os.name == "nt" else "bin/python")
            result = run([str(python), "-I", "-B", "-c", "import sys,atlas_packaging_test_module as p,inherited_marker as q;"
                          "print(sys.base_prefix,p.answer,q.answer,sep='\\n')"], root, dict(os.environ, PATH=""))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.splitlines(), [str(target), "17", "5"])
            inventory = json.loads((package / "package.json").read_bytes())["python"]
            self.assertIn("_atlas_site_1", [Path(p).name for p in inventory["site_paths"]])
            self.assertEqual(inventory["distributions"]["atlas-example-dependencies"], "1.2")

    def test_relocated_interpreter_rejects_a_dynamic_pth_import_outside_the_package(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atlas-external-pth-") as tmp:
            root = Path(tmp)
            selected, foreign = root / "selected", root / "external-wheels"
            foreign.mkdir()
            venv.EnvBuilder(with_pip=False).create(selected)
            binary = selected / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            site = Path(run([str(binary), "-I", "-c", "import sysconfig;print(sysconfig.get_path('purelib'))"],
                            root).stdout.strip())
            (site / "external.pth").write_text(f"import sys; sys.path.append({str(foreign)!r})\n", encoding="utf-8")
            output = root / "package"
            result = run([sys.executable, str(SCRIPT), "--atlas-bin", str(ATLAS), "--headless", "--link",
                          "--python-home", str(selected), "--with-site-packages", "--out", str(output)], root)
            self.assertNotEqual(result.returncode, 0, result.stderr)
            self.assertIn("outside", result.stderr)
            self.assertFalse(output.exists())

    @unittest.skipUnless(os.name == "nt", "Windows desktop launcher")
    def test_windows_launcher_is_an_explicit_ship_target(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atlas-launcher-") as tmp:
            root = Path(tmp)
            launcher = root / "selected-desktop.exe"
            package = root / "release"
            args = [sys.executable, str(SCRIPT), "--atlas-bin", str(ATLAS), "--desktop-bin",
                    str(launcher), "--out", str(package), "--link"]
            absent = run(args, root)
            self.assertNotEqual(absent.returncode, 0)
            self.assertIn("Desktop launcher", absent.stderr)
            self.assertFalse(package.exists())
            # This is a file-selection contract; native GUI startup is checked separately.
            launcher.write_bytes(b"packager launcher fixture")
            packed = run(args, root)
            self.assertEqual(packed.returncode, 0, packed.stderr)
            manifest = json.loads((package / "package.json").read_bytes())
            self.assertEqual(manifest["entry"], "atlas.exe")
            self.assertEqual(manifest["desktop_entry"], "atlas-desktop.exe")
            self.assertEqual((package / "atlas-desktop.exe").read_bytes(), launcher.read_bytes())

    @unittest.skipUnless(os.environ.get("ATLAS_TEST_MODEL_PYTHON_HOME"),
                         "set ATLAS_TEST_MODEL_PYTHON_HOME to test a real model-ready release")
    def test_model_ready_bundle_runs_offline_forward_and_linalg(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atlas-model-release-") as tmp:
            root = Path(tmp)
            staging = root / "staging"
            selected = os.environ["ATLAS_TEST_MODEL_PYTHON_HOME"]
            built = run([sys.executable, str(SCRIPT), "--headless", "--link", "--model-ready",
                         "--atlas-bin", str(ATLAS), "--python-home", selected, "--out", str(staging)],
                        root, timeout=900)
            self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
            package = root / "relocated"
            staging.rename(package)
            assert_model_release(self, package, root)


def assert_model_release(test: unittest.TestCase, package: Path, root: Path) -> dict:
    """Exercise public native entries with only the relocated assets and user inputs."""
    manifest = json.loads((package / "package.json").read_bytes())
    test.assertEqual(manifest["model_profile"], "torch_cpu_verified")
    test.assertTrue(manifest["python"]["torch_cpu"]["from_bundle"])
    for name in ("numpy", "torch", "transformers", "safetensors"):
        test.assertTrue(manifest["direct_python_imports"][name]["bundled"])
    for name, evidence in {"scipy": "paired_statistics", "jsonschema": "json_schema_validation",
                           "peft": "peft_forward"}.items():
        if manifest["direct_python_imports"][name]["bundled"]:
            test.assertIn(evidence, manifest["python"]["verified"])
    atlas = str(package / manifest["entry"])
    home = package / "runtime/python-home"
    python = str(home / ("python.exe" if os.name == "nt" else "bin/python"))
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("ATLAS_", "PYTHON"))}
    env.update(PATH="", OMP_NUM_THREADS="1", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    empty = root / "scientific-inputs"
    empty.mkdir()
    create = """
import importlib.util, json, numpy, torch
from transformers import LlamaConfig, LlamaForCausalLM
torch.manual_seed(9)
model = LlamaForCausalLM(LlamaConfig(vocab_size=19, hidden_size=16, intermediate_size=24,
                                    num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                    max_position_embeddings=32, attention_bias=True, tie_word_embeddings=True)).eval()
model.save_pretrained("checkpoint")
def greedy(example):
    ids = torch.tensor([[1, 4]])
    with torch.inference_mode():
        for _ in range(2):
            ids = torch.cat([ids, example(ids, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)], dim=1)
    return ids[0].tolist()
expected = {"base": greedy(model)}
if importlib.util.find_spec("peft"):
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(47)
    adapted = get_peft_model(model, LoraConfig(r=2, lora_alpha=4, target_modules=["v_proj"],
                                               task_type="CAUSAL_LM")).eval()
    with torch.no_grad():
        for name, parameter in adapted.named_parameters():
            if name.endswith("lora_B.default.weight"):
                parameter.normal_(mean=0., std=.4)
    adapted.save_pretrained("portable-adapter")
    expected["peft"] = greedy(adapted)
numpy.save("matrix.npy", numpy.diag([3., 2.]))
print(json.dumps(expected))
"""
    oracle = run([python, "-I", "-B", "-c", create], empty, env, timeout=240)
    test.assertEqual(oracle.returncode, 0, oracle.stderr)
    expected = json.loads(oracle.stdout)
    observed = {}
    for key, tokens in expected.items():
        req = {"op": "generate", "model": "hf:" + str(empty / "checkpoint"),
               "input_ids": [1, 4], "max_new_tokens": 2}
        if key == "peft":
            req["adapter"] = "peft:" + str(empty / "portable-adapter")
        output = run([atlas, "worker", "--request", json.dumps(req), "--device", "cpu"], empty, env, timeout=240)
        test.assertEqual(output.returncode, 0, output.stdout + output.stderr)
        events = [json.loads(line) for line in output.stdout.splitlines()]
        observed[key] = next(item["observe"]["value"] for item in events
                             if item.get("observe", {}).get("node") == "generation.sequence")
        test.assertEqual(observed[key], tokens)
    request = {"schema": "atlas.backend_request/1", "backend": "numpy-linalg", "quantity": "matrix.svd",
               "pathway": "numpy", "unit": "matrix_scale",
               "model": {"id": "diagonal", "format": "npy_float64", "uri": "matrix.npy"}}
    result = run([atlas, "backend", "run", "--request", json.dumps(request)], empty, env, timeout=120)
    test.assertEqual(result.returncode, 0, result.stdout + result.stderr)
    measured = json.loads(result.stdout)
    test.assertEqual(measured["status"], "ok", measured)
    test.assertEqual(measured["value"], [3., 2.])

    # The controlled-model tool is explicitly invoked on a caller-owned checkpoint.
    # The package needs its implementation but never needs an external source checkout.
    experiment = json.loads((ROOT / "fixtures/foundry/hf_kv_twins/request.json").read_bytes())
    derived = empty / "derived"
    experiment.update(parent={"local_dir": str(empty / "checkpoint")}, out=str(derived))
    def specimen(request):
        response = run([atlas, "worker", "--request", json.dumps(request), "--device", "cpu"],
                       empty, env, timeout=240)
        test.assertEqual(response.returncode, 0, response.stdout + response.stderr)
        events = [json.loads(line) for line in response.stdout.splitlines()]
        return next(e["observe"]["value"] for e in events if "observe" in e)
    prepared = specimen(experiment)
    test.assertEqual(Path(prepared["prepared_dir"]), derived)
    read = specimen({"op": "foundry_specimen", "mode": "read", "prepared_dir": str(derived),
                     "state": "parent", "query": {"view": "index", "explicit_control": True}})
    test.assertTrue(read["explicit_control"]["same_bytes"])
    return {"expected_tokens": expected, "observed_tokens": observed, "singular_values": measured["value"],
            "controlled_model_byte_comparison": read["explicit_control"]["same_bytes"]}


if __name__ == "__main__":
    unittest.main()
