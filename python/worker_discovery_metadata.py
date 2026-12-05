"""Read optional distribution-owned Worker contracts without importing research implementations."""
import json


def declared_contract(entry):
    dist=getattr(entry,"dist",None)
    raw=dist.read_text("atlas_worker_ops.json") if dist else None
    if not raw:
        return None
    entries=json.loads(raw)
    if not isinstance(entries,dict):
        raise ValueError("atlas_worker_ops.json must map entry point names to contracts")
    contract=entries.get(entry.name)
    if contract is None:
        return None
    fields={"ports","effect","request","required","port_gap","modes","goals","context","context_optional",
            "source_calls","subject","description","when_not"}
    if not isinstance(contract,dict) or set(contract)-fields:
        raise ValueError("invalid installed Worker research declaration")
    ports=contract.get("ports",{})
    if not isinstance(ports,dict) or not isinstance(ports.get("inputs",{}),dict) or (
            "output" in ports and not isinstance(ports["output"],str)):
        raise ValueError("invalid installed Worker port types")
    if any(not isinstance(p,dict) or not isinstance(p.get("schema"),str) for p in ports.get("inputs",{}).values()):
        raise ValueError("invalid installed Worker input schema")
    for field in ("required","goals"):
        if field in contract and (not isinstance(contract[field],list) or
                not all(isinstance(value,str) and value.strip() for value in contract[field])):
            raise ValueError(f"invalid installed Worker {field}")
    if "source_calls" in contract and (type(contract["source_calls"]) is not int or contract["source_calls"] < 0):
        raise ValueError("invalid installed Worker cost")
    for field in ("context","context_optional"):
        if field in contract and (not isinstance(contract[field],dict) or
                not all(isinstance(p,str) and p.startswith("/") for p in contract[field].values())):
            raise ValueError("bind current research data by JSON pointer")
    return contract
