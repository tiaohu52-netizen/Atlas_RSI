"""Use physical weight identities and ordinary model inputs to run resident research."""
import hashlib
from collections import defaultdict
from types import SimpleNamespace

from .cooperative_lineage import digest
from .cooperative_measure import isolate_torch_rng
from .loop_graph_profile import invalidate_writes, suspend_graph
from .model_identity import _byte_chunks, state_sha256
from .parameter_edit import ParameterEditRestoreError
from .resident_research import CheckedRows, _loss, paired_shift, recursive_edit
from .weight_coordinates import WeightCoordinates


class _CountedModel:
    """Count calls at the actual adapter entry point, including exported graphs without hook support."""
    def __init__(self, loaded):
        self.module = loaded.model
        self.call = (getattr(loaded, "meta", None) or {}).get("experiment_call") or self.module
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return self.call(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.module, name)


def _volatile_buffers(model, chunk):
    persistent = model.state_dict().keys()
    observed = {}
    for name, tensor in model.named_buffers():
        if name not in persistent:
            h = hashlib.sha256()
            for part in _byte_chunks(tensor.detach(), chunk):
                h.update(part)
            observed[name] = (id(tensor), tuple(tensor.shape), tensor.dtype, h.digest())
    return observed


def _invalidate_aliases(loaded, receipts):
    engine = getattr(loaded, "graph_execution", None)
    if engine is None:
        return
    params = dict(loaded.model.named_parameters(remove_duplicate=False))
    names = defaultdict(list)
    for name, p in params.items():
        if p.numel() and not p.is_meta:
            names[(p.device, p.untyped_storage().data_ptr())].append(name)
    affected = []
    for row in receipts:
        p = params[row["parameter"]]
        affected.append(dict(row, aliases=names[(p.device, p.untyped_storage().data_ptr())]))
    invalidate_writes(engine, affected)


def run(loaded, study, device, on_event=None):
    method = study["method"]
    commit = study.get("commit", False)
    if type(commit) is not bool or (commit and method != "recursive_edit"):
        raise ValueError("only recursive_edit can commit a measured intervention")
    objective = study["objective"]
    if objective["kind"] == "token_nll":
        raise ValueError("a token NLL requires a causal research surface; supply an ordinary model objective")
    chunk = study.get("fingerprint_chunk_bytes", 1024 * 1024)
    model = loaded.model
    before = state_sha256(model, chunk)
    for name in ("expected_parent_sha256", "expected_base_digest", "expected_weight_chain"):
        if name in study and study[name] != before:
            raise ValueError("research expected a different physical parent: " + name)
    buffers = _volatile_buffers(model, chunk)
    counted = _CountedModel(loaded)
    surface = SimpleNamespace(model=counted, device=device, weight_chain=before, research_revision=lambda: before)
    after = before
    try:
        with suspend_graph(loaded):
            if method == "reference_loss":
                panel = CheckedRows(study["panel"])
                with isolate_torch_rng(model):
                    value = _loss(surface, panel, None, objective)
                result = dict(value=value, objective=objective, panel=panel.receipt, committed=False)
            elif method == "paired_shift":
                result = paired_shift(surface, study)
            elif method == "recursive_edit":
                result = recursive_edit(surface, dict(study, commit=False), on_event=on_event)
            else:
                raise ValueError("unknown weight research method: " + method)
            if state_sha256(model, chunk) != before or _volatile_buffers(model, chunk) != buffers:
                raise ParameterEditRestoreError("the research forward changed stored state outside its journal")
            if method == "recursive_edit":
                receipt = digest(result["edits"])
                result["candidate_edits_sha256"] = receipt
                if "expected_candidate_sha256" in study and study["expected_candidate_sha256"] != receipt:
                    raise ValueError("selected candidate differs from its frozen physical receipts")
                if commit and result["eligible"]:
                    with WeightCoordinates(model, result["axes"], study["tile_elements"],
                                           study.get("journal", "disk")) as journal:
                        journal.apply(result["point"])
                        if journal.receipts() != result["edits"]:
                            raise ValueError("reapplied candidate differs from its tested stored bytes")
                        after = state_sha256(model, chunk)
                        _invalidate_aliases(loaded, result["edits"])
                        journal.kept = True
                    result["committed"] = True
    except BaseException as exc:
        try:
            restored = state_sha256(model, chunk) == before and _volatile_buffers(model, chunk) == buffers
        except BaseException as identity_error:
            raise ParameterEditRestoreError("could not verify stored state after research failure") from identity_error
        if not restored:
            raise ParameterEditRestoreError("stored state differs after research failure") from exc
        raise
    result.update(method=method, parent_state_sha256=before, state_sha256=after,
                  root_forward_calls=counted.calls, resident_scope="current Worker process")
    return result
