"""Static direct-import inventory for the Python payload actually shipped."""
from __future__ import annotations

import ast
from pathlib import Path
import sys

from package_python_runtime import interpreter, run_python


def imports(source: Path) -> set[str]:
    tree = ast.parse(source.read_text(encoding="utf-8-sig"), filename=str(source))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            names.add(node.module.split(".")[0])
        elif isinstance(node, ast.Call) and node.args:
            func = node.func
            loader = (isinstance(func, ast.Attribute) and func.attr == "import_module"
                      or isinstance(func, ast.Name) and func.id == "__import__")
            arg = node.args[0]
            if loader and isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                if not arg.value.startswith("."):
                    names.add(arg.value.split(".")[0])
    return names


def python_imports(runtime: Path, python_home: Path | None) -> dict:
    python_dirs = [runtime / "python", runtime / "atlas_runtime"]
    local = {"atlas_runtime", "python"}
    for directory in python_dirs:
        local.update(p.stem if p.is_file() else p.name for p in directory.iterdir())
    result = {}
    for directory in python_dirs:
        for source in sorted(directory.rglob("*.py")):
            for name in sorted(imports(source) - sys.stdlib_module_names - local):
                result.setdefault(name, {"consumers": []})["consumers"].append(
                    source.relative_to(runtime).as_posix())
    if python_home is not None:
        probe = f"""
from importlib.util import find_spec
import json, sys
from pathlib import Path
root = Path(sys.prefix).resolve()
found = {{}}
for name in {sorted(result)!r}:
    spec = find_spec(name)
    if spec is not None and spec.origin is None:
        locations = list(spec.submodule_search_locations or ())
        found[name] = bool(locations) and all(Path(p).resolve().is_relative_to(root) for p in locations)
    else:
        found[name] = bool(spec and spec.origin and Path(spec.origin).resolve().is_relative_to(root))
print(json.dumps(found))
"""
        for name, present in run_python(interpreter(python_home), probe, python_home).items():
            result[name]["bundled"] = present
    else:
        for entry in result.values():
            entry["bundled"] = False
    return dict(sorted(result.items()))
