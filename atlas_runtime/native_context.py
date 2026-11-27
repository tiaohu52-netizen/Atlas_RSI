"""Native Atlas runtime bridge for Python Workers and Laboratory Engines.

Allows Python Workers and specimen/continuous-equivalence laboratories to:
1. Read and write content-addressed objects directly in the active `ATLAS_STORE`
   (`objects/<hash[0:2]>/<hash>`) using bit-identical SHA-256 JSON storage.
2. Construct typed `ArtifactRef` records (`sha256:<64hex>`, level `L0`-`L3`,
   optional precision `P0`-`P4`) consumable by Rust `atlas-capability` and `atlas-check`.
3. Invoke native Rust `Catalog` operations and compiled `atlas-formula` signatures
   over a lazy persistent `atlas component invoke --stream` channel without
   repeated cold-starts.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional


def _sha256_hex(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _normalize_digest(digest: str) -> str:
    text = str(digest or "").strip()
    if text.startswith("sha256:"):
        text = text[len("sha256:") :]
    if len(text) != 64 or any(c not in "0123456789abcdef" for c in text):
        raise ValueError(f"invalid SHA-256 digest: {digest!r}")
    return text


class NativeStoreClient:
    """Content-addressed object store client matching `crates/atlas-store` layout."""

    def __init__(self, root: str | os.PathLike[str]) -> None:
        self.root = Path(root)

    def object_path(self, digest: str) -> Path:
        hex_digest = _normalize_digest(digest)
        return self.root / "objects" / hex_digest[:2] / hex_digest

    def contains(self, digest: str) -> bool:
        try:
            return self.object_path(digest).is_file()
        except ValueError:
            return False

    def put_bytes(self, raw: bytes) -> str:
        hex_digest = _sha256_hex(raw)
        path = self.root / "objects" / hex_digest[:2] / hex_digest
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".tmp-{os.getpid()}-{hex_digest[:12]}")
            tmp.write_bytes(raw)
            os.replace(tmp, path)
        return hex_digest

    def put_json(self, value: Any) -> str:
        raw = json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return self.put_bytes(raw)

    def get_json(self, digest: str) -> Any:
        hex_digest = _normalize_digest(digest)
        path = self.object_path(hex_digest)
        if not path.is_file():
            raise FileNotFoundError(f"object {hex_digest} not found in store {self.root}")
        raw = path.read_bytes()
        if _sha256_hex(raw) != hex_digest:
            raise ValueError(f"store object corruption for {hex_digest}")
        return json.loads(raw.decode("utf-8"))


class AtlasContext:
    """Shared handle giving Python Workers and Labs access to Atlas native resources."""

    def __init__(
        self,
        *,
        store_root: Optional[str] = None,
        task_root: Optional[str] = None,
        workspace: Optional[str] = None,
        atlas_bin: Optional[str] = None,
    ) -> None:
        self.store_root = store_root or os.environ.get("ATLAS_STORE") or ""
        self.task_root = task_root or os.environ.get("ATLAS_TASK_ROOT") or ""
        self.workspace = workspace or os.environ.get("ATLAS_WORKSPACE") or os.getcwd()
        self.atlas_bin = atlas_bin or os.environ.get("ATLAS_BIN") or ""
        self._store: Optional[NativeStoreClient] = (
            NativeStoreClient(self.store_root) if self.store_root else None
        )
        self._stream_proc: Optional[subprocess.Popen[str]] = None
        atexit.register(self.close)

    @property
    def store(self) -> NativeStoreClient:
        if self._store is None:
            raise RuntimeError("ATLAS_STORE is not configured in this Worker context")
        return self._store

    def put_json(self, value: Any) -> str:
        """Persist `value` in the content-addressed store and return `sha256:<hex>`."""
        return "sha256:" + self.store.put_json(value)

    def get_json(self, digest: str) -> Any:
        """Load a JSON artifact from `ATLAS_STORE` by hex or `sha256:<hex>` digest."""
        return self.store.get_json(digest)

    def artifact_ref(
        self,
        *,
        schema: str,
        kind: str,
        level: str,
        value: Any = None,
        digest: Optional[str] = None,
        precision: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build a valid `ArtifactRef` and optionally persist `value` into `ATLAS_STORE`."""
        if digest is None:
            if value is None:
                raise ValueError("artifact_ref requires either `value` or `digest`")
            if self._store is not None:
                hex_digest = self.store.put_json(value)
            else:
                raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
                hex_digest = _sha256_hex(raw)
        else:
            hex_digest = _normalize_digest(digest)
        ref: Dict[str, Any] = {
            "schema": str(schema),
            "kind": str(kind),
            "level": str(level),
            "precision": precision,
            "digest": f"sha256:{hex_digest}",
            "id": str(run_id or f"{kind}:{hex_digest[:12]}"),
        }
        return ref

    def _ensure_stream(self) -> subprocess.Popen[str]:
        if self._stream_proc is not None and self._stream_proc.poll() is None:
            return self._stream_proc
        exe = self.atlas_bin
        if not exe:
            from atlas_runtime.paths import native_executable

            exe = str(native_executable())
        cmd = [exe, "component", "invoke", "--stream"]
        if self.store_root:
            cmd.extend(["--store", self.store_root])
        self._stream_proc = subprocess.Popen(
            cmd,
            cwd=self.workspace,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        return self._stream_proc

    def invoke(
        self,
        operation: str,
        inputs: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Invoke any Rust Catalog operation over a persistent `component invoke --stream` pipe."""
        proc = self._ensure_stream()
        assert proc.stdin is not None and proc.stdout is not None
        payload = {
            "operation": operation,
            "inputs": {
                role: (
                    val
                    if isinstance(val, dict) and "kind" in val
                    else {"kind": "inline", "value": val}
                )
                for role, val in inputs.items()
            },
        }
        proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            self.close()
            raise RuntimeError(f"native component stream closed unexpectedly during {operation}")
        return json.loads(line)

    def evaluate_formula(
        self,
        formula_id: str,
        bindings: Dict[str, Any],
        *,
        unit: str = "scalar",
        arg_units: Optional[Dict[str, str]] = None,
        output_unit: Optional[str] = None,
        formula_sources: Optional[list[str]] = None,
    ) -> Dict[str, Any]:
        """Evaluate a compiled Atlas formula over persistent `compute.evaluate` (`atlas.computation/2`)."""
        from atlas_runtime.contract.generated import schema_id

        if not isinstance(bindings, dict) or not bindings:
            raise ValueError("bindings must be a non-empty dict of port -> value")
        resolved_out_unit = output_unit or unit
        unit_map = arg_units or {}
        comp_inputs = [
            {
                "id": name,
                "role": "artifact",
                "unit": str(unit_map.get(name, unit)),
                "value": val,
            }
            for name, val in bindings.items()
        ]
        args = [{"port": name, "input": name} for name in bindings]
        resolved_op = str(formula_id) if "." in str(formula_id) else f"atlas.{formula_id}"
        doc: Dict[str, Any] = {
            "schema": schema_id("computation"),
            "id": f"native-eval-{formula_id}",
            "inputs": comp_inputs,
            "nodes": [
                {
                    "id": "eval",
                    "op": resolved_op,
                    "level": "l2",
                    "args": args,
                    "outputs": [
                        {"name": "value", "identity": {"unit": resolved_out_unit, "estimator": "analytic"}}
                    ],
                }
            ],
            "outputs": [
                {
                    "id": "result",
                    "node": "eval",
                    "port": "value",
                    "quantity": "formula_value",
                    "unit": resolved_out_unit,
                    "estimator": "analytic",
                }
            ],
        }
        if formula_sources:
            doc["meta"] = {"formula_sources": list(formula_sources)}
        return self.invoke(
            "compute.evaluate",
            {
                "computation": {
                    "kind": "inline",
                    "value": {
                        "schema": schema_id("computation"),
                        "value": doc,
                    },
                }
            },
        )

    def close(self) -> None:
        proc = self._stream_proc
        self._stream_proc = None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
