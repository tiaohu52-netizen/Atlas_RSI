"""Read values carried by explicitly selected, archived Worker NDJSON frames."""

from base64 import b64decode
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path

from .contract.generated import artifact_id, schema_id
from .data_tables import table
from .json_pointer import get, parts


_FILE_TYPES = {".ndjson", ".jsonl"}
_JSON = "application/json"
_MAX_U64 = (1 << 64) - 1
_WIRE_WIDTHS = {"bool": 1, "u8": 1, "f16": 2, "bf16": 2, "f32": 4, "i32": 4, "f64": 8, "i64": 8}


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _unsigned(value):
    return type(value) is int and 0 <= value <= _MAX_U64


def _unique_fields(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate JSON field in Worker frame")
        value[key] = item
    return value


def _nonfinite(_):
    raise ValueError("nonfinite JSON value in Worker frame")


def _float(token):
    value = float(token)
    if not math.isfinite(value):
        _nonfinite(token)
    return value


def _lines(raw):
    with BytesIO(raw) as stream:
        for number, line in enumerate(stream, 1):
            if line.endswith(b"\n"):
                line = line[:-1].removesuffix(b"\r")
            yield number, line


def _value_digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                             separators=(",", ":")).encode("utf-8")).hexdigest()


def _bundle(value):
    current, legacy = schema_id("bundle"), artifact_id("bundle", 1)
    variant = value.get("schema")
    if variant not in (current, legacy) or not all(_text(value.get(key)) for key in ("key", "kind", "unit")):
        return False
    axes = value.get("axes", {} if variant == legacy else None)
    if not isinstance(axes, dict) or any(not isinstance(axis, dict) or not _text(axis.get("name"))
                                        or not isinstance(axis.get("labels"), list) for axis in axes.values()):
        return False
    caliber = value.get("caliber")
    if (not isinstance(caliber, dict) or not _unsigned(caliber.get("n")) or not all(
            isinstance(caliber.get(key), str) for key in ("estimator", "rowset", "aggregation", "scope"))):
        return False
    if variant == legacy and not isinstance(value.get("provenance"), dict):
        return False
    if any(key in value and not isinstance(value[key], dict) for key in ("meta", "provenance")):
        return False
    axis_of_dim = value.get("axis_of_dim", [])
    if not isinstance(axis_of_dim, list) or not all(isinstance(axis, str) for axis in axis_of_dim):
        return False
    encoded = value.get("value")
    if not isinstance(encoded, dict) or not _text(encoded.get("dtype")):
        return False
    shape, data = encoded.get("shape"), encoded.get("data_base64")
    if not isinstance(shape, list) or not all(_unsigned(dim) for dim in shape) or not isinstance(data, str):
        return False
    raw = b64decode(data, validate=True)
    width = _WIRE_WIDTHS.get(encoded["dtype"])
    # The dtype vocabulary is open. Unknown widths remain opaque for the downstream method.
    return len(raw) == width * math.prod(shape) if width else bool(raw) or 0 in shape


def _stream_refs(variant, contract):
    if variant.get("version") not in (None, contract["version"]):
        return False
    return all(variant.get(key) is None or isinstance(variant[key], str)
               for key in contract["stream_ref_fields"] if key != "evidence_refs") and (
        variant.get("evidence_refs") is None or isinstance(variant["evidence_refs"], list)
        and all(isinstance(ref, str) for ref in variant["evidence_refs"]))


def _product(doc, pointer, schema, variant, *, key=None, unit=None, port=None):
    payload = get(doc, parts(pointer))
    return {"pointer": pointer, "schema": schema, "frame": variant,
            "key": key if _text(key) else None, "unit": unit if _text(unit) else None,
            "port": port if _text(port) else None, "value_sha256": _value_digest(payload)}, payload


def _products(line, number):
    try:
        encoding = "utf-8-sig" if number == 1 else "utf-8"
        doc = json.loads(line.decode(encoding), object_pairs_hook=_unique_fields,
                         parse_constant=_nonfinite, parse_float=_float)
        if not isinstance(doc, dict) or len(doc) != 1:
            return
        variant, body = next(iter(doc.items()))
        if not isinstance(body, dict):
            return
        contract = table("worker_protocol")
        tags = contract["variants"]
        if variant == tags["bundle"]:
            if _bundle(body):
                yield _product(doc, "/" + variant, body["schema"], variant, key=body["key"], unit=body["unit"])
        elif variant == tags["observe"] and _stream_refs(body, contract):
            if (body.get("status") not in (None, "ok", "observed") or body.get("progress") not in (None, "done", "running")
                    or not _text(body.get("node")) or not _text(body.get("unit")) or body.get("value") is None
                    or any(body.get(key) is not None and not isinstance(body[key], str) for key in ("port", "reason"))
                    or any(body.get(key) is not None and not _unsigned(body[key])
                           for key in ("sample_count", "window_start", "window_end", "state_version"))):
                return
            value = body["value"]
            schema = value.get("schema") if isinstance(value, dict) else None
            pointer = "/" + variant + ("/value" if _text(schema) else "")
            yield _product(doc, pointer, schema if _text(schema) else _JSON, variant, key=body["node"],
                           unit=body["unit"], port=body.get("port"))
        elif variant == tags["done"] and _stream_refs(body, contract):
            output = body.get("output")
            if (not isinstance(output, dict) or not _text(output.get("schema")) or "value" not in output
                    or any(body.get(key) is not None and not _unsigned(body[key])
                           for key in ("n_rows", "n_skipped", "n_errors", "n_forward"))):
                return
            value = output["value"]
            meta = value if isinstance(value, dict) else {}
            pointer = "/" + variant + "/output/value"
            yield _product(doc, pointer, output["schema"], variant, key=meta.get("key"), unit=meta.get("unit"))
            if output["schema"] == _JSON and _text(meta.get("schema")) and meta["schema"] != _JSON:
                yield _product(doc, pointer, meta["schema"], variant, key=meta.get("key"), unit=meta.get("unit"))
    except (ValueError, RecursionError):
        # Malformed or non-Worker lines do not become scientific values.
        return


def products(path, base, raw, query):
    """Return flat archive references. The caller applies the catalog query."""
    if Path(path).suffix.lower() not in _FILE_TYPES:
        return []
    identity = sha256(raw).hexdigest()
    return [{"kind": "frame", "collection": base["collection"], "file": base["file"], "object": identity,
             "line": number, "line_sha256": sha256(line).hexdigest(), **scope}
            for number, line in _lines(raw) for scope, _ in _products(line, number)]


def read(raw, ref):
    """Revalidate a pinned frame product before returning its original payload."""
    if ref.get("kind") != "frame" or type(ref.get("line")) is not int or ref["line"] < 1:
        raise ValueError("expected a positive archived Worker frame line number")
    if not isinstance(ref.get("object"), str) or sha256(raw).hexdigest() != ref["object"].removeprefix("sha256:"):
        raise ValueError("archived Worker frame file differs from its recorded SHA-256")
    for number, line in _lines(raw):
        if number == ref["line"]:
            if sha256(line).hexdigest() != ref.get("line_sha256"):
                raise ValueError("archived Worker frame line differs from its recorded SHA-256")
            for scope, payload in _products(line, number):
                if all(ref.get(key) == value for key, value in scope.items()):
                    return payload
            raise ValueError("archived Worker frame does not match its recorded product scope")
    raise ValueError("archived Worker frame line is absent")
