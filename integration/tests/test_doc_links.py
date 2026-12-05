"""Regression tests for scripts/check_doc_links.py."""
from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check_doc_links.py"
SPEC = importlib.util.spec_from_file_location("check_doc_links", SCRIPT)
CHECK_DOC_LINKS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECK_DOC_LINKS)


class DocLinkTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def write(self, name: str, text: str) -> None:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def test_reports_missing_links_and_ignores_external_ones(self):
        self.write("README.md", "\n".join([
            "# Demo",
            "[guide](docs/guide.md)",
            "[fragment](docs/guide.md#usage)",
            "[absolute](/docs/guide.md)",
            "[missing](docs/missing.md)",
            "[external](https://example.com/manual)",
            "[mail](mailto:someone@example.com)",
            "[anchor](#top)",
            "Code `[._](\\d+)` and `[fake](nowhere.md)` are not links.",
            "",
            "```text",
            "[fenced](also-nowhere.md)",
            "```",
            "",
        ]))
        self.write("docs/guide.md", "# Guide\n\n[home](../README.md)\n")
        self.write("docs/notes.md", "# Notes\n\n[gone](../does-not-exist.md)\n")
        self.write(".venv/Lib/site-packages/example/README.md", "[upstream](upstream-only.md)\n")

        report = CHECK_DOC_LINKS.check_links(self.root)

        self.assertEqual(report["markdownFiles"], 3)
        self.assertEqual(report["missing"], [
            {"from": "README.md", "target": "docs/missing.md"},
            {"from": "docs/notes.md", "target": "../does-not-exist.md"},
        ])

    def test_repository_has_no_missing_relative_links(self):
        report = CHECK_DOC_LINKS.check_links(ROOT, portable_only=True)
        self.assertEqual(report["missing"], [])
        self.assertEqual(report.get("localResources", []), [])
        required = {ROOT / "README.md", ROOT / "WORKSPACE_INDEX.md", *ROOT.joinpath("docs").glob("*.md")}
        scanned = set(CHECK_DOC_LINKS.markdown_files(ROOT))
        self.assertFalse(required - scanned, required - scanned)


if __name__ == "__main__":
    unittest.main()
