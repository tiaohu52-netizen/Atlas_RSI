import importlib.util
import hashlib
import inspect
import sys
from copy import deepcopy
from functools import partial
from pathlib import Path
from types import MethodType, SimpleNamespace

import pytest
import torch

from atlas_runtime.cache_intervention import CacheExperiment
from atlas_runtime.cache_intervention_quant import symmetric_grid
from atlas_runtime.cache_policy_study import run
from atlas_runtime.cache_study_identity import Bindings, experiment_identity, model_identity
from atlas_runtime.cooperative_lineage import digest
from examples.cache_query_model import specimen


def _wrapper(original, gain):
    def forward(self, *args, **kwargs):
        result = original(*args, **kwargs)
        result.logits = result.logits * gain
        return result
    return forward


def test_effective_instance_forward_closure_and_bound_original_change_frozen_identity():
    model = specimen(717)
    base = model_identity(model, 4096, CacheExperiment)
    original = model.forward
    model.forward = MethodType(_wrapper(original, .5), model)
    half = model_identity(model, 4096, CacheExperiment)
    model.forward = MethodType(_wrapper(original, 2.), model)
    twice = model_identity(model, 4096, CacheExperiment)
    assert half["state"] == twice["state"] == base["state"]
    assert len({x["root_forward"]["sha256"] for x in (base, half, twice)}) == 3
    assert not half["unresolved"]
    del model.forward
    assert model_identity(model, 4096, CacheExperiment) == base


def test_same_loaded_source_and_captured_file_can_move_with_new_import_names(tmp_path):
    model = torch.nn.Identity()
    fingerprints = []
    modules = []
    try:
        for i, location in enumerate(("first", "second", "changed")):
            root = tmp_path/location
            root.mkdir()
            weights = root/"constant"
            weights.write_bytes(b"123" if i < 2 else b"321")
            path = root/"procedure.py"
            path.write_text("def build(path):\n    def act(x=1):\n        return x + len(path.read_bytes())\n    return act\n")
            name = f"local_cache_identity_test_{i}"
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            modules.append(name)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            recorder = Bindings(model, 32)
            fingerprints.append(recorder.surface(module.build(weights), "codec"))
            assert not recorder.unresolved
        assert fingerprints[0] == fingerprints[1] != fingerprints[2]
    finally:
        for name in modules:
            sys.modules.pop(name)


def test_captured_opaque_state_can_be_explicitly_attested_and_partials_bind_arguments():
    model = torch.nn.Identity()
    def opaque(value):
        def codec():
            return value
        return codec
    codec = opaque(object())
    without = Bindings(model, 16)
    incomplete = without.surface(codec, "codec")
    assert incomplete["declared"] is None and without.unresolved
    codec.atlas_execution_identity = lambda: {"backend_build": "other machine, version 1"}
    attested = Bindings(model, 16)
    result = attested.surface(codec, "codec")
    assert result["declared"] and result["declared_covers"] and not attested.unresolved
    assert attested.surface(partial(pow, 3), "linear") != attested.surface(partial(pow, 4), "linear")


_ACTIVE = {}


def _factory(model, prefix, queries, **kwargs):
    return CacheExperiment(model, prefix, queries, codec=_ACTIVE["codec"], **kwargs)


def _altered_codec(values, rule):
    return symmetric_grid(values.neg(), rule)


def test_installed_provider_name_cannot_mask_the_actual_cache_codec_and_legacy_needs_refit(monkeypatch):
    from atlas_runtime import extensions
    from atlas_runtime.tests.test_cache_policy_study import panel, recipe

    model = specimen(272)
    entry = SimpleNamespace(load=lambda: _factory)
    monkeypatch.setattr(extensions, "installed", lambda group: {"unchanged-name":entry})
    monkeypatch.setitem(_ACTIVE, "codec", symmetric_grid)
    study = dict(recipe(), provider="unchanged-name")
    fit = run(model, dict(study=study, panel=panel(list(range(16)))))
    audit = dict(study=study, panel=panel(list(reversed(range(16)))), frozen=fit["frozen"])
    monkeypatch.setitem(_ACTIVE, "codec", _altered_codec)
    with pytest.raises(ValueError, match="bound experiment operations"):
        run(model, dict(audit, replay_unverified_implementation=True))
    old = deepcopy(fit["frozen"])
    del old["payload"]["experiment_implementation"]
    old["sha256"] = digest(old["payload"])
    with pytest.raises(ValueError, match="incomplete v2"):
        run(model, dict(audit, frozen=old, replay_unverified_implementation=True))
    fields = ("state","config","model_class","torch")
    earlier = {k:fit["model"][k] for k in fields}
    types = sorted({type(m) for m in model.modules()}, key=lambda t:(t.__qualname__,t.__module__))
    def class_digest(cls):
        raw = Path(inspect.getsourcefile(cls)).read_bytes().replace(b"\r\n",b"\n")
        return hashlib.sha256(raw).hexdigest()
    earlier["modules"] = digest([[cls.__qualname__,class_digest(cls)] for cls in types])
    old["payload"]["model"] = earlier
    old["sha256"] = digest(old["payload"])
    with pytest.raises(ValueError, match="legacy freeze"):
        run(model, dict(audit, frozen=old))
    replay = run(model, dict(audit, frozen=old, replay_unverified_implementation=True, selected_only=True))
    assert replay["identity_comparison"] == "historical implementation unavailable"
    assert replay["historical_coordinate_replay"]["execution_equivalence"] == "unverified"
    assert replay["forwards"] > 0 and replay["model"] != earlier
    assert set(replay["candidates"]) == set(fit["frozen"]["payload"]["selected"].values())
    for key in fields + ("modules",):
        changed = deepcopy(old)
        changed["payload"]["model"][key] = "different"
        changed["sha256"] = digest(changed["payload"])
        with pytest.raises(ValueError, match="historical cache model evidence differs"):
            run(model, dict(audit, frozen=changed, replay_unverified_implementation=True))


def test_actual_measure_and_fork_instances_all_contribute_to_provider_record():
    model = torch.nn.Identity()
    def make(value):
        return lambda *unused: value
    a = SimpleNamespace(measure=make(1), _fork=make("a"))
    b = SimpleNamespace(measure=make(1), _fork=make("b"))
    c = SimpleNamespace(measure=make(2), _fork=make("b"))
    records = [experiment_identity(model, [({},e)], 64) for e in (a,b,c)]
    assert not any(r["unresolved"] for r in records)
    assert len({digest(r) for r in records}) == 3


def test_direct_module_helper_read_and_hook_phase_bind_to_the_record():
    class Module(torch.nn.Module):
        def score(self, x):
            return x

        def forward(self, x):
            return self.score(x)

    model = Module()
    def snapshot():
        return model_identity(model, 32, CacheExperiment)["modules"]
    base = snapshot()
    model.score = lambda x: x + 1
    assert base != snapshot()
    del model.score
    def hook(*args):
        return None
    pre = model.register_forward_pre_hook(hook)
    with_pre = snapshot()
    pre.remove()
    post = model.register_forward_hook(hook)
    assert snapshot() != with_pre
    post.remove()
    assert snapshot() == base
