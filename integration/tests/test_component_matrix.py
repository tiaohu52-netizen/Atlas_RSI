"""component_matrix 的状态列必须标明来源。

四个状态列（callable/dispatchable/executable/observed）没有 catalog 字段可派生，
因此它们在输出里必须显式标成静态口径列，不能和命令输出混称。
其余列（availability、deterministic、read_only、端口、闸数）必须随假输入变化。
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "component_matrix.py"
STATUS_COLUMNS = ("callable", "dispatchable", "executable", "observed")
STATIC_MARK = "静态口径"


def _write_fixture(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    catalog = {
        "authority": "probe authority",
        "components": [{
            "id": "probe_component",
            "version": "1",
            "non_authorities": ["no writes"],
            "operations": [{
                "id": "probe_component.op",
                "availability": "needs_backend",
                "deterministic": False,
                "read_only": False,
                "inputs": [{"name": "in", "schema": "atlas.probe_input/1"}],
                "output": {"name": "out", "schema": "atlas.probe_output/1"},
            },
            {
                "id": "probe_component.native",
                "availability": "ready",
                "deterministic": True,
                "read_only": True,
                "inputs": [],
                "output": {"name": "out", "schema": "application/json"},
            }],
        }],
    }
    rules = {
        "layers": ["lint", "infer"],
        "rules": [{"kind": "probe_output"}],
    }
    catalog_path = tmp_path / "catalog.json"
    rules_path = tmp_path / "rules.json"
    schemas_path = tmp_path / "schemas.txt"
    schema_dir = tmp_path / "schemas"
    catalog_path.write_text(json.dumps(catalog, ensure_ascii=False), encoding="utf-8")
    rules_path.write_text(json.dumps(rules, ensure_ascii=False), encoding="utf-8")
    schemas_path.write_text("probe_output\tatlas.probe_output/1\t1\n", encoding="utf-8")
    schema_dir.mkdir()
    (schema_dir / "atlas.probe_output.schema.json").write_text("{}", encoding="utf-8")
    return catalog_path, rules_path, schemas_path, schema_dir


def _render(tmp_path: Path) -> str:
    catalog_path, rules_path, schemas_path, schema_dir = _write_fixture(tmp_path)
    out_path = tmp_path / "matrix.md"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(catalog_path), str(rules_path),
         str(schemas_path), str(out_path), "2026-01-01 00:00 CST", str(schema_dir)],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "wrote" in result.stdout
    return out_path.read_text(encoding="utf-8")


def test_status_columns_are_declared_static_not_command_output(tmp_path: Path) -> None:
    markdown = _render(tmp_path)
    for column in STATUS_COLUMNS:
        assert f"{column}（{STATIC_MARK}）" in markdown, markdown
    assert "不是命令输出" in markdown, markdown
    assert "每个格子都是命令输出" not in markdown, markdown


def test_catalog_fields_still_drive_the_matrix(tmp_path: Path) -> None:
    markdown = _render(tmp_path)
    assert "`probe_component.op`" in markdown, markdown
    assert "needs_backend" in markdown, markdown
    row = next(line for line in markdown.splitlines() if "`probe_component.op`" in line)
    cells = [cell.strip() for cell in row.strip().strip("|").split("|")]
    assert cells[1] == "needs_backend", row
    assert cells[6] == "否", row
    assert cells[7] == "否", row
    assert cells[10] == "1 条", row


def test_non_atlas_output_schema_does_not_crash_or_misread_kind(tmp_path: Path) -> None:
    markdown = _render(tmp_path)
    row = next(line for line in markdown.splitlines()
               if "`probe_component.native`" in line)
    cells = [cell.strip() for cell in row.strip().strip("|").split("|")]
    assert cells[2] == "yes", row
    assert cells[6] == "是", row
    assert cells[7] == "是", row
    assert cells[10] == "—（非 atlas schema）", row
