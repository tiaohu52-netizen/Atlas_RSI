"""check_artifact 的入口形状：顶层不是 object 的 JSON 要点名，不抛裸异常、也不静默通过。"""
from __future__ import annotations

import json

import pytest

from atlas_runtime.checks import check_artifact


@pytest.mark.parametrize("body, typename", [
    ([1, 2, 3], "list"),
    ("hello", "str"),
    (42, "int"),
])
def test_top_level_non_object_is_named(tmp_path, body, typename):
    path = tmp_path / "artifact.json"
    path.write_text(json.dumps(body), encoding="utf-8")
    errs = check_artifact(str(path))
    assert len(errs) == 1
    assert "的顶层不是 object" in errs[0]
    assert "（实际是 %s）" % typename in errs[0]


def test_declaration_dir_with_non_object_body_is_named(tmp_path):
    directory = tmp_path / "decl"
    directory.mkdir()
    (directory / "declaration.json").write_text("[1, 2]", encoding="utf-8")
    errs = check_artifact(str(directory))
    assert len(errs) == 1
    assert "的顶层不是 object" in errs[0]
    assert "（实际是 list）" in errs[0]
