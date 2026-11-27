"""Use the running Atlas catalog's pure typed producers for candidate construction and selection."""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
import subprocess

from .contract.generated import schema_id
from .contract.formats import worker_protocol_format
from .cooperative_study import number


DIRECTION = schema_id("cooperative_direction")
DECISION = schema_id("cooperative_decision")
OUTPUTS = {schema_id("cooperative_direction_request"): DIRECTION, schema_id("cooperative_decision_request"): DECISION}


def direction_operations():
    """Discover current pure, single-request producers. Each invocation is guarded again."""
    from .ir_eval import ATLAS_BIN
    command = [os.environ.get("ATLAS_BIN") or ATLAS_BIN, "component", "catalog"]
    catalog = json.loads(subprocess.check_output(command, text=True, encoding="utf-8"))
    request = schema_id("cooperative_direction_request")
    return sorted(op["id"] for op in catalog["operations"]
                  if op.get("availability") == "ready" and op.get("read_only") is True
                  and op.get("deterministic") is True and op["output"]["schema"] == DIRECTION
                  and len(op["inputs"]) == 1 and op["inputs"][0]["name"] == "request"
                  and op["inputs"][0]["schema"] == request and op["inputs"][0]["required"])


@contextmanager
def components(extra_contracts=None):
    from .ir_eval import ATLAS_BIN
    # One process validates the operation and evaluates it against the very same loaded catalog.
    outputs = {**OUTPUTS, **(extra_contracts or {})}
    contracts = ",".join(f"{i}={o}" for i, o in outputs.items())
    guard = worker_protocol_format("pure_contracts")
    command = [os.environ.get("ATLAS_BIN") or ATLAS_BIN, "component", "invoke", "--stream",
               "--pure-contracts", contracts]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, encoding="utf-8") as process:
        def exchange(call):
            process.stdin.write(json.dumps(call, ensure_ascii=True, allow_nan=False) + "\n")
            process.stdin.flush()
            line = process.stdout.readline()
            if not line:
                raise RuntimeError(f"{call['operation']}: native Atlas component exited before its receipt")
            result = json.loads(line)
            if (result.get("operation") != call["operation"] or
                    (result.get("provenance") or {}).get("invocation_guard") != guard):
                raise RuntimeError("needs_backend: callback must enforce the Atlas pure producer contracts")
            return result

        def invoke(operation, req, *, with_provenance=False):
            schema = req["schema"]
            result = exchange({"operation": operation, "inputs": {"request": {
                "kind": "inline", "value": {"schema": schema, "value": req}}}})
            if result.get("status") != "ready":
                raise ValueError(f"{operation}: {result.get('issues') or result.get('status')}")
            output = result["output"]
            if output["schema"] != outputs[schema] or output["value"].get("schema") != outputs[schema]:
                raise ValueError(f"{operation}: invalid native result schema")
            if with_provenance:
                return output["value"], result["provenance"]
            return output["value"]
        try:
            # Older CLIs ignore some unrecognized flags. Check a benign missing-input response
            # before any user-selected producer or model forward can run.
            hello = exchange({"operation": "recursion.edit_decision", "inputs": {}})
            if hello.get("status") == "ready":
                raise RuntimeError("unexpected success for empty decision request")
            yield invoke
        finally:
            process.stdin.close()


def direction(invoke, operation, req, shape):
    result, provenance = invoke(operation, req, with_provenance=True)
    terms = result.get("terms")
    status = result.get("status")
    if (result.get("region") != req["region"] or result.get("shape") != list(shape)
            or not isinstance(terms, list) or len(terms) > min(*shape, req["rank"])
            or status not in ("ready", "no_direction") or (status == "ready") != bool(terms)):
        raise ValueError(f"{operation}: candidate directions must stay in the declared frame and rank")
    for term in terms:
        if not isinstance(term, dict):
            raise ValueError(f"{operation}: malformed low-rank term")
        number(term.get("coefficient"), "direction coefficient")
        for name, size in zip(("u", "v"), shape):
            vector = term.get(name)
            if not isinstance(vector, list) or len(vector) != size:
                raise ValueError(f"{operation}: invalid {name} shape")
            for value in vector:
                number(value, f"direction {name}")
    return result, provenance
