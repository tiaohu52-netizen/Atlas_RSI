"""Negotiate a domain-typed result without changing the original JSON payload."""

from atlas_runtime.contract.generated import schema_id


def required_port(kind: str, *, required: bool = True) -> dict:
    """Declare a typed input port spec from a registered schema kind."""
    return {"schema": schema_id(kind), "required": required}


def typed_output(request, value, schema):
    if not isinstance(schema, str) or not schema.strip():
        raise ValueError("the producing method must name its result type")
    if "output_contract" in request and request["output_contract"] != schema:
        raise ValueError(f"unsupported output_contract for this operation: expected {schema}")
    return {"schema": schema if "output_contract" in request else "application/json", "value": value}


def specimen_done(worker, req, *, family, action, payload, status="ready", precision="P0"):
    """Emit a specimen laboratory result with optional typed envelope and Store persistence."""
    report_schema = schema_id("specimen_operator_report")
    result = dict(payload)
    if req.get("persist_to_store") and worker is not None:
        ctx = worker.atlas_context()
        result["artifact_ref"] = ctx.artifact_ref(
            schema=report_schema if "output_contract" in req else "application/json",
            kind=f"specimen_{family}",
            level="L2",
            precision=precision,
            value=result,
        )
    if "output_contract" in req:
        envelope = {
            "schema": report_schema,
            "family": family,
            "action": action,
            "status": str(result.get("status", status)),
            "precision": str((result.get("evidence") or {}).get("level", precision)),
            **result,
        }
        output = typed_output(req, envelope, report_schema)
    else:
        output = {"schema": "application/json", "value": result}
    return [{"done": {"output": output, "device": "cpu", "n_forward": 0}}]
