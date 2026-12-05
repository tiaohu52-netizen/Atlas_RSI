"""JSON process bridge to the Rust open-computation kernel."""

from __future__ import annotations

import json
import os
import subprocess
from typing import Any

from .contract import ComputeRequest, ComputeResult


class NativeUnavailable(RuntimeError):
    """The native kernel is missing, failed to start, or violated the wire contract."""


def native_invoke(request: ComputeRequest, *, timeout: float = 120.0) -> ComputeResult:
    from atlas_runtime.paths import native_executable

    executable = os.environ.get("ATLAS_BIN") or native_executable()
    command = [executable, "open-compute", "invoke", "-", "--json"]
    try:
        completed = subprocess.run(
            command,
            input=json.dumps(request.to_dict(), ensure_ascii=False),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise NativeUnavailable(str(exc)) from exc
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        raise NativeUnavailable(f"native open-compute exited {completed.returncode}: {detail}")
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise NativeUnavailable(f"native open-compute returned invalid JSON: {exc}") from exc
    required = {
        "request_id", "provider_id", "capability", "status", "value",
        "evidence_level", "provenance", "issues",
    }
    if not isinstance(payload, dict) or not required.issubset(payload):
        raise NativeUnavailable("native open-compute result does not match ComputeResult")
    if (payload["request_id"] != request.id or payload["capability"] != request.capability):
        raise NativeUnavailable("native open-compute returned a mismatched request identity")
    provenance = dict(payload.get("provenance") or {})
    provenance.setdefault("backend", "rust")
    return ComputeResult(
        request_id=payload["request_id"],
        provider_id=payload["provider_id"],
        capability=payload["capability"],
        status=payload["status"],
        value=payload.get("value"),
        evidence_level=payload["evidence_level"],
        provenance=provenance,
        issues=tuple(dict(item) for item in payload.get("issues") or []),
    )
