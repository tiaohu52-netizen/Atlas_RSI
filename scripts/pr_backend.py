"""Execute caller-supplied Atlas backend and Worker cases and compare observed JSON."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from pathlib import Path

from atlas_runtime.json_pointer import get, parts


def compare(document, assertion: dict) -> dict:
    pointer = assertion["pointer"]
    expected = assertion["equals"]
    try:
        actual = get(document, parts(pointer))
    except (KeyError, IndexError, TypeError):
        return {"pointer": pointer, "expected": expected, "status": "missing"}

    tolerances = {name: assertion[name] for name in ("abs_tol", "rel_tol") if name in assertion}
    if tolerances:
        passed = type(actual) in (int, float) and type(expected) in (int, float) and math.isclose(
            actual, expected, rel_tol=tolerances.get("rel_tol", 0), abs_tol=tolerances.get("abs_tol", 0),
        )
    else:
        passed = json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)
    return {"pointer": pointer, "expected": expected, "actual": actual, **tolerances,
            "status": "passed" if passed else "failed"}


def run_case(atlas, case, directory, cwd, registry, env, evidence, run_command):
    entrypoint = case["entrypoint"]
    request = (directory / case["request"]).resolve()
    case_env = env.copy()
    device = case.get("device") or env.get("ATLAS_DEVICE")
    command = [atlas, entrypoint]
    if entrypoint == "backend":
        command.extend(("run", "--request", request))
        if registry is not None:
            command.extend(("--dir", registry))
        if case.get("backend") is not None:
            command.extend(("--backend", case["backend"]))
        if device is not None:
            case_env["ATLAS_DEVICE"] = device
    elif entrypoint == "worker":
        command.extend(("--request-file", request))
        if device is not None:
            command.extend(("--device", device))
    else:
        raise ValueError(f"Unknown Atlas entrypoint {entrypoint!r}")

    request_bytes = request.read_bytes()
    try:
        raw = run_command(command, case_env, capture=True, cwd=cwd)
    except subprocess.CalledProcessError as exc:
        if evidence is not None and exc.stdout:
            evidence.write_text(exc.stdout, encoding="utf-8")
        raise
    if evidence is not None:
        evidence.write_text(raw, encoding="utf-8")
    if entrypoint == "backend":
        document = json.loads(raw)
        observation = {key: document[key] for key in ("status", "identity", "unit", "reason") if key in document}
    else:
        frames = [json.loads(line) for line in raw.splitlines() if line.strip()]
        done = next(row["done"] for row in reversed(frames) if "done" in row)
        document = {"done": done, "frames": frames}
        observation = {key: done[key] for key in ("device", "dtype", "n_forward", "n_errors") if key in done}

    comparisons = [compare(document, assertion) for assertion in case.get("expect", [])]
    passed = all(row["status"] == "passed" for row in comparisons)
    return {
        "entrypoint": entrypoint, "request": str(request), "cwd": str(cwd),
        "request_sha256": hashlib.sha256(request_bytes).hexdigest(), "requested_device": device,
        "observed": observation, "expectations": comparisons,
        "status": ("failed" if not passed else "passed" if comparisons else "observed"),
    }


def run_profiles(atlas, profiles: list[Path], env: dict, evidence_dir: Path | None, run_command) -> dict:
    rows = []
    for profile_index, path in enumerate(profiles, 1):
        directory = path.parent
        try:
            profile = json.loads(path.read_text(encoding="utf-8"))
            cases = profile["cases"]
            if not isinstance(cases, list) or not cases:
                raise ValueError("cases must contain at least one Atlas request")
            cwd = (directory / profile.get("cwd", ".")).resolve()
            registry = (directory / profile["registry"]).resolve() if "registry" in profile else None
        except (OSError, KeyError, TypeError, ValueError) as exc:
            rows.append({"profile": str(path), "status": "failed", "reason": str(exc)})
            continue
        for index, case in enumerate(cases, 1):
            if not isinstance(case, dict):
                rows.append({"profile": str(path), "id": str(index), "status": "failed",
                             "reason": "case must be an object"})
                continue
            row = {"profile": str(path), "id": case.get("id", str(index))}
            if registry is not None and case.get("entrypoint") == "backend":
                row["registry"] = str(registry)
            evidence = None
            if evidence_dir is not None:
                extension = "ndjson" if case.get("entrypoint") == "worker" else "json"
                evidence = evidence_dir / f"{profile_index}-{index}.{extension}"
            try:
                row.update(run_case(atlas, case, directory, cwd, registry, env, evidence, run_command))
            except (OSError, KeyError, TypeError, ValueError, StopIteration, subprocess.CalledProcessError) as exc:
                row.update(status="failed", reason=str(exc))
            if evidence is not None and evidence.is_file():
                row["evidence"] = str(evidence)
            rows.append(row)
    return {"cases": rows}
