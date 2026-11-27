import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

from atlas_runtime.loop_cache_witness import cache_snapshot


def test_extra_integer_grid_and_root_metadata_can_change_the_decoded_state():
    slot = SimpleNamespace(keys=torch.ones(1, 2), values=torch.zeros(1, 2),
                           packed=SimpleNamespace(codes=torch.tensor([3], dtype=torch.int8), scale=torch.tensor(.25)))
    cache = SimpleNamespace(layers=[slot], next_position=2, permutation=torch.tensor([1, 0]))
    initial = cache_snapshot(cache)
    projected = (slot.packed.codes * slot.packed.scale).item()
    slot.packed.scale.mul_(2)
    after = cache_snapshot(cache)
    assert (slot.packed.codes * slot.packed.scale).item() == 2 * projected
    assert initial["sha256"] != after["sha256"]
    cache.next_position += 1
    scalar = cache_snapshot(cache)
    assert scalar["sha256"] == after["sha256"]
    assert scalar["metadata_sha256"] != after["metadata_sha256"]
    cache.permutation.copy_(torch.tensor([0, 1]))
    assert cache_snapshot(cache)["sha256"] != scalar["sha256"]


def test_standard_legacy_bytes_keep_their_fingerprint_and_alias_topology_is_observed():
    keys = torch.tensor([[1., 2.]])
    shared = SimpleNamespace(layers=[SimpleNamespace(keys=keys, values=keys.view_as(keys))])
    separate = SimpleNamespace(layers=[SimpleNamespace(keys=keys, values=keys.clone())])
    before = cache_snapshot(shared)
    after = cache_snapshot(separate)
    control = hashlib.sha256()
    for key in ("keys", "values"):
        control.update(json.dumps((0, "SimpleNamespace", key, 0, "torch.float32", [1, 2]), separators=(",", ":")).encode())
        control.update(keys.numpy().tobytes())
    assert before["sha256"] == after["sha256"] == control.hexdigest()
    assert before["metadata_sha256"] != after["metadata_sha256"]
    assert before["unique_storage_bytes"] == keys.nbytes
    assert after["unique_storage_bytes"] == 2 * keys.nbytes


def test_opaque_state_exposes_missing_path_and_cannot_certify_equivalence():
    cache = SimpleNamespace(layers=[SimpleNamespace(keys=torch.ones(1), values=torch.ones(1))], native_handle=object())
    result = cache_snapshot(cache)
    assert ["native_handle"] in [entry["path"] for entry in result["unobserved"]]
    with pytest.raises(NotImplementedError, match="native_handle"):
        cache_snapshot(cache, require_complete=True)
    class ForeignHandle:
        pass
    cache.native_handle = ForeignHandle()
    assert cache_snapshot(cache)["unobserved"][0]["path"] == ["native_handle"]


def test_transformers_sparse_indexer_changes_selected_key_and_cache_digest():
    library = pytest.importorskip("transformers.cache_utils")
    if not hasattr(library, "DynamicIndexedLayer"):
        pytest.skip("installed Transformers does not expose a sparse attention indexer")
    layer = library.DynamicIndexedLayer()
    layer.update(torch.ones(1, 1, 2, 2), torch.ones(1, 1, 2, 2))
    layer.update_indexer(torch.eye(2).unsqueeze(0))
    cache = library.Cache(layers=[layer])
    query = torch.tensor([1., 0.])
    first = cache_snapshot(cache, require_complete=True)
    assert (layer.indexer_keys @ query).argmax().item() == 0
    layer.indexer_keys = layer.indexer_keys.flip(1)
    assert (layer.indexer_keys @ query).argmax().item() == 1
    second = cache_snapshot(cache, require_complete=True)
    assert first["sha256"] != second["sha256"]
    assert first["tensors"]["indexer_keys"] == 1 and not first["unobserved"]


def test_tensor_quantization_parameters_and_overlapping_host_storages_are_observable():
    import numpy as np
    q = torch.tensor([3], dtype=torch.int8)
    a = torch._make_per_tensor_quantized_tensor(q, scale=.5, zero_point=0)
    b = torch._make_per_tensor_quantized_tensor(q, scale=.25, zero_point=0)
    wrap = lambda t: {"layers": [{"payload": t}]}
    assert cache_snapshot(wrap(a))["sha256"] != cache_snapshot(wrap(b))["sha256"]
    data = np.arange(8, dtype=np.float32)
    cache = {"layers": [{0: torch.from_numpy(data[:5]), "extra": torch.from_numpy(data[3:])}]}
    measured = cache_snapshot(cache, require_complete=True)
    assert measured["tensors"] == {"0": 1, "extra": 1}
    assert measured["unique_storage_bytes"] == data.nbytes


def test_private_graph_never_writes_an_unbound_tensor_through_its_parent():
    from atlas_runtime.loop_graph_inputs import GraphUnsupported, PrivateCache, recurrent_slot
    from atlas_runtime.tests.test_loop_execution import Visit
    slot = SimpleNamespace(record_past=False, conv_states=[torch.ones(1)], recurrent_states=[torch.ones(1)],
                           scales={"new_group": torch.tensor([.25])})
    owner = SimpleNamespace(layers=[slot])
    view = Visit(owner, 3, 0)
    with pytest.raises(GraphUnsupported, match="scales"):
        recurrent_slot(view, check_fields=True)
    with pytest.raises(GraphUnsupported, match="scales"):
        private = PrivateCache(view)
        private.view.layers[3].scales["new_group"].mul_(2)
    assert slot.scales["new_group"].item() == .25


def test_private_graph_rejects_scalar_mutation_and_shared_state_before_writeback():
    from atlas_runtime.loop_graph_inputs import GraphUnsupported, PrivateCache
    from atlas_runtime.tests.test_loop_execution import Visit
    slot = SimpleNamespace(record_past=False, conv_states=[torch.ones(1)], recurrent_states=[torch.ones(1)], position=0)
    owner = SimpleNamespace(layers=[slot])
    view = Visit(owner, 3, 0)
    private = PrivateCache(view)
    actual = private.inputs(view)
    private.view.layers[3].position += 1
    private.buffers[0].fill_(7)
    with pytest.raises(GraphUnsupported, match="metadata"):
        private.write(actual)
    assert slot.position == 0 and slot.conv_states[0].item() == 1
    slot.recurrent_states[0] = slot.conv_states[0].view_as(slot.conv_states[0])
    with pytest.raises(GraphUnsupported, match="overlap"):
        PrivateCache(view)
